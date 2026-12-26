"""Top-level Compute Flow through both public Ray executors."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import ray
import yaml

from data_juicer.config.config import build_base_parser
from data_juicer.core.elasticjuicer import ray_compute_flow as compute_flow_runtime
from data_juicer.core.elasticjuicer.compute_flow import (
    ComputeFlowError,
    ComputeFlowOptions,
    compute_flow_config,
)
from data_juicer.core.elasticjuicer.ray_compute_flow import (
    RayComputeFlowSession,
    _PoolUnavailable,
)
from data_juicer.core.elasticjuicer.stage_identity import assign_stage_identities
from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
from data_juicer.core.executor.ray_executor import RayExecutor
from data_juicer.core.executor.ray_executor_partitioned import PartitionedRayExecutor
from data_juicer.core.executor.ray_gpu_resources import make_gpu_probe
from data_juicer.ops import Mapper

from .test_partitioned_ray_compute_flow import (
    assert_rows,
    init_cli,
    operator,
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


def _fake_actor_ray(nodes, available_fn):
    class FakeActor:
        def __init__(self):
            self.ready = SimpleNamespace(remote=lambda initial_stage=None: {"resident_stage": initial_stage})

    class FakeRemoteClass:
        @staticmethod
        def options(**_kwargs):
            return SimpleNamespace(remote=lambda *_args, **_kw: FakeActor())

    def fake_get(refs, timeout=None):
        return [{**ref, "initial_load_seconds": 0.01} for ref in refs]

    return SimpleNamespace(
        nodes=lambda: nodes,
        available_resources=available_fn,
        remote=lambda **_kwargs: lambda _cls: FakeRemoteClass,
        get=fake_get,
        kill=lambda *_args, **_kwargs: None,
        exceptions=ray.exceptions,
    )


@pytest.mark.parametrize(
    "rps,expected_cost",
    [
        (None, None),
        (0, None),
        (-1.0, None),
        (float("nan"), None),
        (float("inf"), None),
        (float("-inf"), None),
        (True, None),
        (25.0, 1 / 25.0),
    ],
)
def test_ensure_pool_guards_invalid_rows_per_second(tmp_path, monkeypatch, rps, expected_cost):
    op = operator()
    op._ej_resident_profile = {"input_share": 1.0, "cold": 0.05, "reload": 0.01, "release": 0.01}
    op._gpu_rows_per_second = rps
    ops = [op]
    assign_stage_identities(ops)

    nodes = [{"Alive": True, "Resources": {"CPU": 8, "GPU": 1}}]
    monkeypatch.setattr(
        compute_flow_runtime,
        "ray",
        _fake_actor_ray(nodes, lambda: {"CPU": 8, "GPU": 1}),
    )
    options = ComputeFlowOptions.parse({"auto_plan": True, "workers": 1})
    session = RayComputeFlowSession(options, tmp_path)
    try:
        stages = session._ensure_pool(ops)
        assert session.flow.residency.setup_priors[stages[0]] == op._ej_resident_profile
        if expected_cost is None:
            assert stages[0] not in session.flow.cost
        else:
            assert session.flow.cost[stages[0]] == pytest.approx(expected_cost)
        raw_lines = (session.root / "events.jsonl").read_text().splitlines()

        def reject_constant(token):
            raise ValueError(f"non-standard JSON constant: {token}")

        events = [json.loads(line, parse_constant=reject_constant) for line in raw_lines]
        auto_plan_event = next(event for event in events if event["kind"] == "auto_plan")
        expected_rps = rps if expected_cost is not None else None
        assert auto_plan_event["stages"][0]["rows_per_second"] == expected_rps
    finally:
        session.finish()


@pytest.mark.parametrize(
    "actors_per_gpu,workers,available_seq,expect_timeout,expected_sleeps",
    [
        (3, 3, [{"GPU": 0.9999}], False, 0),
        (3, 2, [{"GPU": 0.6666}], False, 0),
        (3, 3, [{"GPU": 0.6666}, {"GPU": 0.9999}], False, 1),
        (3, 3, [{"GPU": 0.6666}], True, None),
        (3, 3, [{"GPU": 0.99}], True, None),
        (1, 1, [{"GPU": 0.9999}], True, None),
    ],
)
def test_release_before_replan_tolerates_ray_fractional_gpu_rounding(
    tmp_path, monkeypatch, actors_per_gpu, workers, available_seq, expect_timeout, expected_sleeps
):
    clock = [0.0]
    sleeps = []
    calls = [0]

    def available():
        idx = min(calls[0], len(available_seq) - 1)
        calls[0] += 1
        return available_seq[idx]

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    monkeypatch.setattr(compute_flow_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(
        compute_flow_runtime,
        "ray",
        SimpleNamespace(
            available_resources=available,
            kill=lambda *_args, **_kwargs: None,
            exceptions=ray.exceptions,
        ),
    )
    timeout = 0.2
    options = ComputeFlowOptions.parse(
        {"enabled": True, "actors_per_gpu": actors_per_gpu, "workers": workers, "startup_timeout_seconds": timeout}
    )
    session = RayComputeFlowSession(options, tmp_path)
    try:
        session.pools.append({"gpu_per_worker": 1.0 / actors_per_gpu})
        session.actors = {("gpu", slot): object() for slot in range(workers)}
        session.release(before_replan=True)
        if expect_timeout:
            assert clock[0] >= timeout
            assert len(sleeps) > 0
        else:
            assert clock[0] < timeout
            assert len(sleeps) == expected_sleeps
    finally:
        session.finish()


def test_plan_pool_and_ensure_pool_fractional_gpu_admission(tmp_path, monkeypatch):
    clock = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        clock[0] += seconds

    nodes = [{"Alive": True, "Resources": {"CPU": 8, "GPU": 1}}]
    monkeypatch.setattr(compute_flow_runtime, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))

    ops = [operator()]
    assign_stage_identities(ops)
    options = ComputeFlowOptions.parse(
        {"auto_plan": True, "actors_per_gpu": 3, "workers": 3, "startup_timeout_seconds": 0.2}
    )

    monkeypatch.setattr(
        compute_flow_runtime,
        "ray",
        _fake_actor_ray(nodes, lambda: {"GPU": 0.9999, "CPU": 8}),
    )
    session = RayComputeFlowSession(options, tmp_path)
    try:
        session.plan_pool(ops, rows=10)
        assert session.options.workers == 3
        assert sleeps == []
        session._ensure_pool(ops)
        assert sleeps == []
    finally:
        session.finish()

    clock[0] = 0.0
    sleeps.clear()
    monkeypatch.setattr(
        compute_flow_runtime,
        "ray",
        _fake_actor_ray(nodes, lambda: {"GPU": 0.99, "CPU": 8}),
    )
    short_plan = RayComputeFlowSession(options, tmp_path)
    try:
        with pytest.raises(ComputeFlowError, match="Insufficient free resources"):
            short_plan.plan_pool(ops, rows=10)
        assert clock[0] >= 0.2
    finally:
        short_plan.finish()

    clock[0] = 0.0
    sleeps.clear()
    monkeypatch.setattr(
        compute_flow_runtime,
        "ray",
        _fake_actor_ray(nodes, lambda: {"GPU": 0.6666, "CPU": 8}),
    )
    short_ensure = RayComputeFlowSession(options, tmp_path)
    try:
        with pytest.raises(_PoolUnavailable, match="insufficient free resources"):
            short_ensure._ensure_pool(ops)
        assert clock[0] >= 0.2
    finally:
        short_ensure.finish()


def test_session_process_and_auto_interval_forward_tracer_compatibly(tmp_path, monkeypatch):
    class StrictDataset:
        def __init__(self):
            self.data = None
            self.calls = []

        def process(self, ops):
            self.calls.append(ops)
            return self

    class RecordingDataset:
        def __init__(self):
            self.data = None
            self.calls = []

        def process(self, ops, *, tracer=None):
            self.calls.append((ops, tracer))
            return self

    sentinel = object()
    monkeypatch.setattr(compute_flow_runtime, "validate_ray_fallback", lambda *_args, **_kwargs: None)

    manual_ops = [operator()]
    manual_session = RayComputeFlowSession(ComputeFlowOptions.parse({"enabled": True, "workers": 1}), tmp_path)
    monkeypatch.setattr(manual_session, "execute", lambda *_args, **_kwargs: None)
    try:
        strict_ds = StrictDataset()
        assert manual_session.process(strict_ds, manual_ops) is strict_ds
        assert strict_ds.calls == [manual_ops]

        recording_ds = RecordingDataset()
        assert manual_session.process(recording_ds, manual_ops, tracer=sentinel) is recording_ds
        assert recording_ds.calls == [(manual_ops, sentinel)]
    finally:
        manual_session.finish()

    cpu_ops = [SimpleNamespace(accelerator="cpu")]
    auto_session = RayComputeFlowSession(ComputeFlowOptions.parse({"auto_plan": True}), tmp_path)
    try:
        strict_auto_ds = StrictDataset()
        assert auto_session.process(strict_auto_ds, cpu_ops) is strict_auto_ds
        assert strict_auto_ds.calls == [cpu_ops]

        recording_auto_ds = RecordingDataset()
        assert auto_session.process(recording_auto_ds, cpu_ops, tracer=sentinel) is recording_auto_ds
        assert recording_auto_ds.calls == [(cpu_ops, sentinel)]
    finally:
        auto_session.finish()


def test_ray_executor_forwards_tracer_to_compute_flow_session(tmp_path):
    executor = RayExecutor.__new__(RayExecutor)
    executor.work_dir = str(tmp_path)
    executor.tmp_dir = str(tmp_path / "tmp")
    executor.executor_type = "ray"
    executor.pipeline_dag = None
    executor.op_env_manager = None
    executor.tracer = MagicMock()
    executor.cfg = SimpleNamespace(
        process=[],
        strict_preflight=False,
        op_fusion=False,
        elastic_juicer_adaptive_batching=False,
    )
    dataset = MagicMock()
    dataset.data.materialize.return_value = dataset.data
    dataset.data.count.return_value = 1
    executor.datasetbuilder = MagicMock()
    executor.datasetbuilder.load_dataset.return_value = dataset
    executor.exporter = MagicMock()

    linear_op = MagicMock(spec=Mapper)
    linear_op._requires_shared_arrow_schema = False
    ops = [linear_op]
    session = MagicMock()
    session.process.return_value = dataset

    with (
        patch("data_juicer.core.executor.ray_executor.load_ops", return_value=ops),
        patch("data_juicer.core.executor.ray_executor.ray"),
        patch.object(executor, "_initialize_dag_execution"),
        patch.object(executor, "log_job_start"),
        patch.object(executor, "_detect_convergence_points", return_value=False),
    ):
        executor._run_pipeline(None, True, True, session=session)

    session.process.assert_called_once_with(dataset, ops, preflight_manual=True, tracer=executor.tracer)
