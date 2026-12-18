"""Top-level Compute Flow through both public Ray executors."""

import pytest
import ray
import yaml

from data_juicer.config.config import build_base_parser
from data_juicer.core.elasticjuicer.compute_flow import (
    ComputeFlowError,
    compute_flow_config,
)
from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
from data_juicer.core.executor.ray_executor import RayExecutor
from data_juicer.core.executor.ray_executor_partitioned import PartitionedRayExecutor
from data_juicer.core.executor.ray_gpu_resources import make_gpu_probe

from .test_partitioned_ray_compute_flow import (
    assert_rows,
    init_cli,
    recipe,
    wait_for_gpus,
)


@pytest.mark.parametrize("executor", ["ray", "ray_partitioned"])
def test_top_level_defaults_and_cli(executor):
    parser = build_base_parser()
    args = ["--auto", "--executor_type", executor]
    assert not compute_flow_config(parser.parse_args(args)).enabled
    parsed = parser.parse_args([*args, '--compute_flow={"enabled":true,"max_gpus":2}'])
    options = compute_flow_config(parsed)
    assert options.enabled and options.auto_plan and options.workers == "auto" and options.max_gpus == 2
    assert "auto_plan" not in parsed.compute_flow
    assert not compute_flow_config(
        {"executor_type": executor, "compute_flow": {"enabled": False, "max_gpus": 2}}
    ).enabled


def test_manual_cli_keeps_explicit_worker_count():
    cfg = build_base_parser().parse_args(
        [
            "--auto",
            "--executor_type",
            "ray_partitioned",
            "--elastic_juicer_adaptive_batching=true",
            '--compute_flow={"enabled":true,"auto_plan":false,"workers":2}',
        ]
    )
    options = compute_flow_config(cfg)
    assert options.enabled and not options.auto_plan
    assert options.workers == 2 and options.batch_size == "auto"


@pytest.mark.parametrize("source", ["cli", "yaml"])
def test_parser_rejects_nested_compute_flow(source, tmp_path, capsys):
    if source == "cli":
        args = ["--auto", '--partition.compute_flow={"enabled":true}']
    else:
        path = tmp_path / "invalid.yaml"
        path.write_text(
            yaml.safe_dump({"executor_type": "ray_partitioned", "partition": {"compute_flow": {"enabled": True}}})
        )
        args = ["--config", str(path)]
    with pytest.raises(SystemExit):
        build_base_parser().parse_args(args)
    assert "compute_flow" in capsys.readouterr().err


@pytest.mark.parametrize(
    "patch",
    [
        {"executor_type": "default"},
        {"open_tracer": True},
        {"op_fusion": True},
        {"compute_flow": {"enabled": True, "reuse_profile": "yes"}},
        {"compute_flow": {"enabled": True, "reuse_profile": False, "profile_cache_dir": "/unused"}},
    ],
)
def test_top_level_rejects_unsupported_settings(patch):
    cfg = {"executor_type": "ray", "compute_flow": {"enabled": True}, **patch}
    with pytest.raises(ComputeFlowError):
        compute_flow_config(cfg)


def test_profile_reuse_is_opt_out_and_independent_of_partitioning(tmp_path):
    for reuse in (True, False):
        cfg = {"executor_type": "ray", "compute_flow": {"enabled": True, "reuse_profile": reuse}}
        probe = make_gpu_probe(cfg, tmp_path, {}, compute_flow_config(cfg))
        assert probe.reuse_report is reuse
        assert probe.strict_cache and probe.resident_tuning


@pytest.fixture(scope="module")
def cluster():
    assert not ray.is_initialized()
    ray.init(
        address="local",
        num_cpus=6,
        num_gpus=2,
        object_store_memory=160 * 1024**2,
        include_dashboard=False,
        log_to_driver=False,
    )
    try:
        yield
    finally:
        ray.shutdown()


def top_recipe(tmp_path, executor, *, manual=False, failure=None, failure_file=None):
    recipe(tmp_path, checkpoint=failure_file is not None, failure=failure, failure_file=failure_file)
    path = tmp_path / "recipe.yaml"
    spec = yaml.safe_load(path.read_text())
    spec["executor_type"] = executor
    if executor == "ray":
        del spec["partition"]
        del spec["checkpoint"]
    if not manual:
        del spec["elastic_juicer_adaptive_batching"]
        spec["compute_flow"] = dict(enabled=True, max_gpus=1)
        spec["process"] = [{"lazy_compute_flow_test_mapper": next(iter(item.values()))} for item in spec["process"]]
    path.write_text(yaml.safe_dump(spec))
    return init_cli(["--config", str(path)])


@pytest.mark.parametrize("executor", ["ray", "ray_partitioned"])
def test_top_level_auto_respects_layout_and_budget(cluster, tmp_path, monkeypatch, executor):
    cfg = top_recipe(tmp_path, executor)
    original = GPUMemoryProbe.resolve_admission

    def calibrated(self, dataset, ops, **kwargs):
        # Simulate only the CUDA memory measurement on this logical-GPU node.
        for op in ops:
            op._gpu_memory_fraction = 0.15
        return original(self, dataset, ops, **kwargs)

    monkeypatch.setattr(GPUMemoryProbe, "resolve_admission", calibrated)
    monkeypatch.setattr(GPUMemoryProbe, "resolve", lambda *args: pytest.fail("small job profiled"))
    if executor == "ray":
        before = ray.data.DataContext.get_current().execution_options.preserve_order
        result = RayExecutor(cfg).run(skip_export=True)
        assert ray.data.DataContext.get_current().execution_options.preserve_order is before
        assert not hasattr(cfg, "_resolved_execution_group_plan")
    else:
        driver = PartitionedRayExecutor(cfg)
        result = driver.run()
        assert driver.num_partitions == 4
        assert cfg._resolved_execution_group_plan["logical_partitions"] == 4
    assert_rows(result)
    summary = cfg._resolved_compute_flow_summary
    assert summary["executed_intervals"] == (1 if executor == "ray" else 2)
    assert all(pool["workers"] == 1 for pool in summary["pools"])
    assert not summary["fallbacks"]
    assert cfg._resolved_resident_probe_summary["decision"] == "below_min_rows"
    wait_for_gpus()


@pytest.mark.parametrize("failure", [None, "ordinary"])
def test_ray_manual_restores_order_and_releases_pool(cluster, tmp_path, monkeypatch, failure):
    cfg = top_recipe(tmp_path, "ray", manual=True, failure=failure)

    def measured(self, dataset, ops):
        assert not self.reuse_report
        for op in ops:
            op._gpu_memory_fraction = 0.15

    monkeypatch.setattr(GPUMemoryProbe, "resolve", measured)
    execution = ray.data.DataContext.get_current().execution_options
    monkeypatch.setattr(execution, "preserve_order", False)
    driver = RayExecutor(cfg)
    if failure:
        with pytest.raises(Exception, match="injected late failure"):
            driver.run(skip_export=True)
        assert cfg._resolved_compute_flow_summary["failure"]
    else:
        assert_rows(driver.run(skip_export=True))
        assert cfg._resolved_compute_flow_summary["executed_intervals"] == 1
    assert not execution.preserve_order
    wait_for_gpus()


def test_ray_auto_plans_after_each_cpu_boundary(cluster, tmp_path, monkeypatch):
    cfg = top_recipe(tmp_path, "ray")
    cfg.compute_flow["probe_policy"] = "always"
    cfg.compute_flow["reuse_profile"] = False
    cfg.process.insert(1, {"replace_content_mapper": {"pattern": "^", "repl": "cpu-", "num_proc": 1}})
    inputs = []

    def measured(self, dataset, ops):
        assert len(ops) == 1 and not self.reuse_report
        inputs.append(dataset.data.take(1)[0]["text"])
        ops[0]._gpu_memory_fraction = 0.15

    monkeypatch.setattr(GPUMemoryProbe, "resolve", measured)
    rows = assert_rows(RayExecutor(cfg).run(skip_export=True))
    assert inputs == ["0", "cpu-0"]
    assert all(row["text"] == f"cpu-{row['id']}" for row in rows)
    assert cfg._resolved_compute_flow_summary["executed_intervals"] == 2
    wait_for_gpus()


def test_top_level_resume_only_plans_unfinished_partitions(cluster, tmp_path, monkeypatch):
    failure_file = tmp_path / "fail"
    failure_file.touch()
    cfg = top_recipe(tmp_path, "ray_partitioned", failure="transient", failure_file=str(failure_file))
    planned = []

    def calibrated(self, dataset, ops, **kwargs):
        planned.extend(row["id"] for row in dataset.data.take_all())
        for op in ops:
            op._gpu_memory_fraction = 0.15
        return []

    monkeypatch.setattr(GPUMemoryProbe, "resolve_admission", calibrated)
    driver = PartitionedRayExecutor(cfg)
    with pytest.raises(Exception, match="injected transient failure"):
        driver.run()
    assert all(driver.ckpt_manager.find_latest_checkpoint(i) is not None for i in (0, 1))
    failure_file.unlink()
    planned.clear()
    resumed = init_cli(["--config", str(tmp_path / "recipe.yaml"), "--resume", cfg.job_id])
    assert_rows(PartitionedRayExecutor(resumed).run())
    assert planned == list(range(18, 36))
    assert resumed._resolved_compute_flow_summary["executed_intervals"] == 2
    wait_for_gpus()


def test_disabled_ray_skips_resident_setup_and_probe(cluster, tmp_path, monkeypatch):
    cfg = top_recipe(tmp_path, "ray")
    cfg.compute_flow["enabled"] = False
    cfg.process = [{"replace_content_mapper": {"pattern": "^", "repl": "cpu-", "num_proc": 1}}]
    monkeypatch.setattr(GPUMemoryProbe, "__init__", lambda *args, **kwargs: pytest.fail("unexpected GPU probe"))
    result = RayExecutor(cfg).run(skip_export=True)
    assert result.data.count() == 36
    assert not hasattr(cfg, "_resolved_compute_flow_summary")
