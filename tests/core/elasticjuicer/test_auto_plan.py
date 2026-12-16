from types import SimpleNamespace

import pytest

from data_juicer.core.elasticjuicer.auto_plan import resolve_pool
from data_juicer.core.elasticjuicer.compute_flow import (
    ComputeFlowError,
    PartitionComputeFlowConfig,
)


def node(cpus, gpus):
    return {"Alive": True, "Resources": {"CPU": cpus, "GPU": gpus}}


def op(rate, share=1):
    return SimpleNamespace(num_cpus=1, _ej_resident_profile={"input_share": share}, _gpu_rows_per_second=rate)


def test_resource_and_rate_aware_initial_allocation():
    base = PartitionComputeFlowConfig.parse({"auto_plan": True, "max_gpus": 6})
    assert base.switch_policy == "cost_aware"
    with pytest.raises(ComputeFlowError, match="single GPU node"):
        resolve_pool(base, [op(10)], [node(4, 1), node(4, 1)], 1)
    stages = [op(100), op(10), op(10, 0.1)]
    result = resolve_pool(base, stages, [node(32, 8)], 1, 100)
    assert (result.workers, result.stage_slots, result.max_inflight_batches) == (6, (1, 4, 1), 12)
    limited = resolve_pool(base, stages, [node(3, 8)], 1, 100)
    assert limited.workers == 2 and sum(limited.stage_slots) == 2
    assert resolve_pool(base, stages, [node(32, 8)], 1, 1).stage_slots == (1, 0, 0)
    assert resolve_pool(base, stages, [node(32, 8)], 1, 100, {"GPU": 2, "CPU": 8}).workers == 2


def test_fixed_constraints_and_infeasible_requests():
    options = PartitionComputeFlowConfig.parse(
        dict(auto_plan=True, workers=3, stage_slots=[1, 2], max_inflight_batches=1)
    )
    result = resolve_pool(options, [op(10), op(10)], [node(8, 4)], 1)
    assert result.stage_slots == (1, 2) and result.max_inflight_batches == 1
    with pytest.raises(ComputeFlowError):
        resolve_pool(options, [op(10), op(10)], [node(3, 2)], 1)
    pinned = PartitionComputeFlowConfig.parse(dict(auto_plan=True, mode="static", stage_slots=[1, 2]))
    assert resolve_pool(pinned, [op(10), op(10)], [node(16, 8)], 1, 1).workers == 3
    static = PartitionComputeFlowConfig.parse(dict(auto_plan=True, mode="static"))
    with pytest.raises(ComputeFlowError, match="one available worker"):
        resolve_pool(static, [op(10), op(10)], [node(8, 1)], 1)


@pytest.mark.parametrize(
    "policy,rows,reason",
    [
        ("auto", 32767, "below_min_rows"),
        ("auto", 32768, "at_or_above_min_rows"),
        ("auto", None, "unknown_size"),
        ("always", 1, "always"),
        ("off", 20000, "off"),
    ],
)
def test_performance_probe_gate(policy, rows, reason):
    from data_juicer.core.elasticjuicer.auto_plan import performance_probe_reason

    options = PartitionComputeFlowConfig.parse(dict(auto_plan=True, probe_policy=policy))
    assert performance_probe_reason(options, rows) == reason


@pytest.mark.parametrize(
    "settings",
    [
        {"workers": "auto"},
        {"max_gpus": 2},
        {"auto_plan": True, "max_gpus": 0},
        {"auto_plan": True, "enabled": False},
        {"auto_plan": True, "probe_rows": 0},
        {"auto_plan": True, "probe_min_rows": -1},
        {"auto_plan": True, "probe_min_rows": True},
        {"auto_plan": True, "probe_policy": "unknown"},
        {"auto_plan": True, "allow_multi_node": True},
        {"probe_policy": "off"},
        {"auto_plan": True, "max_resident_models": 0},
    ],
)
def test_invalid_auto_options(settings):
    with pytest.raises(ComputeFlowError):
        PartitionComputeFlowConfig.parse(settings)


def test_seeded_cost_accounts_for_donor_release_and_busy_remaining_time():
    from data_juicer.core.elasticjuicer.compute_flow import (
        ComputeFlowConfig,
        ComputeFlowController,
        ReadyWork,
    )
    from data_juicer.core.elasticjuicer.partition_compute_flow import _compiled

    c = ComputeFlowController(_compiled(("a", "b"), 2), ComputeFlowConfig(switch_policy="cost_aware"))
    a, b = ("gpu", 0), ("gpu", 1)
    c.last_group = {a: "a", b: "b"}
    c.cost = {"a": 1, "b": 4}
    prior = {"cold": 0.7, "release": 0.3, "reload": 0.2}
    c.residency.setup_priors = dict(a=prior, b=prior)
    c.dispatched(b, "b", "resident", 5, 1)
    assert c.choose("gpu", [a], {"b": [ReadyWork(0, 1, 1)]}, {"b": 1}, 1) == (a, "b", "gain")
    assert c.residency.decision["estimated_gain_seconds"] == pytest.approx(4.0)
    c.observe_completion("b", b, dict(model_switched=False, rows=5, service_seconds=20.0, seconds=20.0))
    assert not c.residency.reservations


def test_last_donor_with_visible_followup_can_wait_until_return_is_worthwhile():
    from data_juicer.core.elasticjuicer.compute_flow import (
        ComputeFlowConfig,
        ComputeFlowController,
        ReadyWork,
    )
    from data_juicer.core.elasticjuicer.partition_compute_flow import _compiled

    c = ComputeFlowController(_compiled(("a", "b"), 2), ComputeFlowConfig(switch_policy="cost_aware"))
    a, b = ("gpu", 0), ("gpu", 1)
    c.cost = {"a": 1, "b": 1}
    c.last_group = {a: "a", b: "b"}
    c.residency.seen.update(((a, "a"), (b, "b")))
    c.residency.setup_priors = dict(a=dict(cold=5, reload=2, release=0), b=dict(cold=1, reload=1, release=0))
    c.residency.upstream_rows = {"a": 3}
    c.dispatched(b, "b", "resident", 2, 1)
    ready = {"b": [ReadyWork(0, 2, 1)]}
    assert c.choose("gpu", [a], ready, {"b": 1}, 1) is None
    assert c.residency.last_wait["b"]["donor_return_seconds"] == 2
    c.residency.upstream_rows.clear()
    assert c.choose("gpu", [a], ready, {"b": 1}, 1) == (a, "b", "gain")


@pytest.mark.parametrize("checkpoint", [False, True])
def test_public_executor_uses_measured_plan_and_preserves_rows(tmp_path, monkeypatch, checkpoint):
    import ray

    from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
    from data_juicer.core.executor.ray_executor_partitioned import (
        PartitionedRayExecutor,
    )

    from .test_partition_compute_flow import assert_rows, recipe

    def resolve(_self, dataset, ops):
        for op in ops:
            op._gpu_memory_fraction = 0.15
            op._gpu_rows_per_second = 100
            op._ej_resident_profile = dict(input_share=1, cold=0.05, reload=0.01, release=0.01, trials=[])

    monkeypatch.setattr(GPUMemoryProbe, "resolve", resolve)
    cfg = recipe(tmp_path, checkpoint=checkpoint, every_op=checkpoint)
    names = ["lazy_compute_flow_test_mapper"] * 2
    cfg.process = [{name: next(iter(item.values()))} for name, item in zip(names, cfg.process)]
    cfg.elastic_juicer_adaptive_batching = False
    cfg.partition.compute_flow = dict(auto_plan=True, max_gpus=1, probe_policy="always")
    ray.init(address="local", num_cpus=6, num_gpus=2, object_store_memory=160 * 1024**2, include_dashboard=False)
    try:
        result = PartitionedRayExecutor(cfg).run()
        assert_rows(result)
        flow = cfg._resolved_compute_flow_summary
        assert flow["executed_intervals"] > 0 and not flow["fallbacks"]
        assert all(p["workers"] == 1 for p in flow["pools"])
        if not checkpoint:
            assert all(p["controller"]["reassignments"] > 0 for p in flow["pools"])
    finally:
        ray.shutdown()


def test_short_transports_can_amortize_switches_without_raising_model_batch():
    options = PartitionComputeFlowConfig.parse(dict(auto_plan=True))
    ops = [op(5), op(5), op(5)]
    for stage in ops:
        stage.batch_size = 1
    result = resolve_pool(options, ops, [node(8, 1)], 1, 192)
    assert result.batch_size == 32
    assert [s.batch_size for s in ops] == [1, 1, 1]


def test_single_model_switch_releases_previous_stage_and_retains_controllers():
    import pyarrow as pa

    from data_juicer.core.elasticjuicer.partition_compute_flow import (
        _ROW_COLUMN,
        _ResidentWorker,
    )

    from .compute_flow_test_ops import LazyComputeFlowTestMapper

    specs = [
        dict(
            op_class=LazyComputeFlowTestMapper,
            op_args=(),
            op_kwargs=dict(batch_size=2, skip_op_error=False),
            max_batch_size=2,
            stage_id=stage,
        )
        for stage in ("a", "b")
    ]
    worker = _ResidentWorker(specs, 4096, max_resident_models=1)
    controllers = {key: runner.controller for key, runner in worker.runners.items()}
    table = pa.table({"id": [1], "value": [1], _ROW_COLUMN: [0]})
    for stage, switched in (("a", True), ("a", False), ("b", True), ("a", True)):
        table, metadata = worker.process(stage, table, terminal=False)
        assert metadata["model_switched"] is switched
        for key, runner in worker.runners.items():
            assert getattr(runner.op, "loaded", False) == (stage == key)
            assert runner.controller is controllers[key]
    assert table["value"].to_pylist() == [16]
