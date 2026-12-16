from collections import deque

import pytest

from data_juicer.core.elasticjuicer.compute_flow import (
    ComputeFlowConfig,
    ComputeFlowController,
    ComputeFlowError,
    ReadyWork,
)
from data_juicer.core.elasticjuicer.partition_compute_flow import _compiled


def controller(workers=8, **kwargs):
    return ComputeFlowController(
        _compiled(("screen", "features"), workers), ComputeFlowConfig(pools=("gpu",), **kwargs)
    )


def queue(count, since=0, rows=32):
    return deque(ReadyWork(i, rows, since) for i in range(count))


def test_default_pool_selection():
    c = ComputeFlowController(_compiled(("screen", "features"), 2), ComputeFlowConfig())
    assert c.pools == ("gpu",)
    assert c.targets == {"screen": 1, "features": 1}


@pytest.mark.parametrize(
    "options",
    [
        {"mode": "bogus"},
        {"ewma_alpha": 0},
        {"interval_seconds": float("nan")},
        {"starvation_seconds": -1},
        {"hysteresis_workers": True},
        {"initial_slots": (("screen", 7),)},
        {"initial_slots": (("unknown", 8),)},
        {"initial_slots": (("screen", 8), ("features", 0)), "mode": "static"},
    ],
)
def test_reject_invalid_controls(options):
    with pytest.raises(ComputeFlowError):
        controller(**options)


def test_reject_unknown_pool_and_static_deadlock():
    with pytest.raises(ComputeFlowError):
        ComputeFlowController(_compiled(("screen", "features"), 2), ComputeFlowConfig(pools=("missing",)))
    with pytest.raises(ComputeFlowError, match="at least one"):
        controller(workers=1, mode="static")


def test_rate_weighting_cold_exclusion_and_reversal():
    c = controller(ewma_alpha=1)
    key = ("gpu", 0)
    c.observe("screen", key, 0, 1000)
    c.observe("screen", key, 32, 1000)  # Cold initialization is not a throughput prior.
    c.observe("features", key, 32, 1000)
    assert c.cost == {} and c.cold_samples == 2
    c.observe("screen", key, 32, 1)
    c.observe("features", key, 32, 8)
    ready = {"screen": queue(100), "features": queue(100)}
    c.replan(ready, {}, 0)
    assert c.targets == {"screen": 1, "features": 7}
    # An actual workload change, including smaller partial batches, reverses
    # the allocation using seconds/row rather than raw task latency.
    c.observe("screen", key, 4, 1)
    c.observe("features", key, 32, 1)
    c.replan(ready, {}, 1)
    assert c.targets == {"screen": 7, "features": 1}
    assert c.rate_samples == 4


def test_epoch_interval_and_hysteresis():
    c = controller(hysteresis_workers=3)
    ready = {"screen": queue(100), "features": queue(100)}
    c.replan(ready, {}, 0)
    c.cost = {"screen": 1, "features": 2}
    assert c.replan(ready, {}, 0.1) == []
    c.replan(ready, {}, 1)
    assert c.targets == {"screen": 4, "features": 4}
    # A stage becoming empty bypasses hysteresis, so all capacity drains the tail.
    c.replan({"features": queue(100)}, {}, 2)
    assert c.targets == {"screen": 0, "features": 8}


def test_busy_leases_are_not_preempted_and_idle_capacity_is_borrowed():
    c = controller()
    ready = {"features": queue(20)}
    running = {"screen": [32] * 7, "features": [32]}
    c.replan(ready, running, 0)
    assert c.choose("gpu", deque(), ready, {"screen": 7, "features": 1}, 0) is None
    assert running == {"screen": [32] * 7, "features": [32]}
    c.targets = {"screen": 8, "features": 0}  # Old plan during cooldown.
    key, group, reason = c.choose("gpu", deque([("gpu", 6)]), ready, {}, 0)
    assert group == "features" and reason == "borrow"
    c.dispatched(key, "screen", "target")
    lease = c.dispatched(key, group, reason)
    assert lease["reassigned"] and c.borrowed == 1 and c.reassignments == 1


def test_fairness_when_there_are_fewer_workers_than_groups():
    c = controller(workers=1, starvation_seconds=1)
    ready = {"screen": queue(1, since=0), "features": queue(100, since=0.5)}
    c.targets = {"screen": 0, "features": 1}
    assert c.choose("gpu", deque([("gpu", 0)]), ready, {}, 1.1)[1:] == ("screen", "age")


def test_static_ownership_does_not_lend_idle_slots():
    c = controller(mode="static")
    ready = {"features": queue(100)}
    assert c.choose("gpu", deque([("gpu", 0)]), ready, {}, 10) is None
    assert c.choose("gpu", deque([("gpu", 0), ("gpu", 6)]), ready, {}, 10)[0] == ("gpu", 6)


@pytest.mark.parametrize("workers", [1, 2, 8])
def test_targets_stay_within_capacity(workers):
    c = controller(workers=workers)
    for i in range(100):
        ready = {"screen": queue(i % 19), "features": queue((i * 7) % 23)}
        running = {"screen": [32] * (i % (workers + 1))}
        c.replan(ready, running, i)
        assert all(0 <= n <= workers for n in c.targets.values())
        assert sum(c.targets.values()) <= workers
        assert all(c.targets[g] <= len(ready[g]) + len(running.get(g, ())) for g in ready)


@pytest.mark.parametrize("policy", ["affinity", "cost_aware"])
def test_hot_serves_immediately_and_first_server_unblocks_tail(policy):
    c = controller(workers=2, switch_policy=policy, starvation_seconds=5)
    a, b = ("gpu", 0), ("gpu", 1)
    c.last_group.update({a: "screen", b: "features"})
    ready = {"features": queue(1, rows=1)}
    assert c.choose("gpu", [a, b], ready, {}, 0) == (b, "features", "resident")
    assert c.choose("gpu", [a], ready, {}, 0) == (a, "features", "first_server")
    both = dict(ready, screen=queue(1, since=4))
    assert c.choose("gpu", [a], both, {}, 4) == (a, "screen", "resident")
    assert c.choose("gpu", [a], both, {}, 5) == (a, "features", "first_server")


def test_borrow_uses_remaining_seconds_and_counts_incoming():
    c = controller(switch_policy="cost_aware", cold_switch_seconds=1, min_gain_seconds=0.7)
    c.cost["features"] = 0.1
    a, b = ("gpu", 0), ("gpu", 1)
    c.last_group.update({a: "screen", b: "screen"})
    counts = {"features": 2}
    for n in (1, 12, 20):
        assert c.choose("gpu", [a, b], {"features": queue(n, rows=1)}, counts, 10) is None
    ready = {"features": queue(80, rows=1)}
    assert c.choose("gpu", [a, b], ready, counts, 10) == (a, "features", "gain")
    lease = c.dispatched(a, "features", "gain")
    assert lease["estimated_gain_seconds"] == pytest.approx(1)
    ready["features"].popleft()
    counts["features"] += 1
    assert c.choose("gpu", [b], ready, counts, 10) is None
    assert c.choose("gpu", [b], {"features": queue(1, rows=1000)}, counts, 10) is None


def test_switch_observations_price_direction_visit_and_separate_service():
    c = controller(switch_policy="cost_aware", ewma_alpha=1, cold_switch_seconds=20)
    a, b, d = ("gpu", 0), ("gpu", 1), ("gpu", 2)

    def complete(key, previous, latency, seconds):
        c.observe_completion(
            "features",
            key,
            dict(
                model_switched=True,
                previous_resident=previous,
                rows=10,
                switch_seconds=latency,
                service_seconds=seconds,
                seconds=latency + seconds,
            ),
        )

    complete(a, None, 8, 10)
    complete(b, None, 8, 10)
    complete(a, "screen", 1, 1)
    complete(b, "screen", 3, 1)
    c.last_group = dict.fromkeys([a, b, d], "screen")
    assert c.cost["features"] == 0.1
    assert c.residency._latency(a, "screen", "features") == (1, False)
    assert c.residency._latency(b, "screen", "features") == (3, False)
    assert c.residency._latency(d, "screen", "features") == (8, True)
    assert c.choose("gpu", [b, d, a], {"features": queue(80, rows=1)}, {"features": 2}, 3)[0] == a
    # The reverse direction starts unmeasured and cannot use the forward samples.
    assert c.residency._latency(a, "features", "screen") == (20, True)


def test_unknown_rates_wait_for_evidence_and_reverse_switch_needs_gain():
    c = controller(switch_policy="cost_aware", reload_switch_seconds=1)
    a = ("gpu", 1)
    c.last_group[a] = "features"
    ready = {"screen": queue(500, rows=1)}
    assert c.choose("gpu", [a], ready, {"screen": 2}, 1) is None
    c.cost["screen"] = 0.1
    assert c.choose("gpu", [a], ready, {"screen": 2}, 1) is None
    c.residency.seen.add((a, "screen"))
    assert c.choose("gpu", [a], ready, {"screen": 2}, 1) == (a, "screen", "gain")
    assert c.choose("gpu", [a], {"screen": queue(12, rows=1)}, {"screen": 2}, 100) is None


@pytest.mark.parametrize(
    "changes",
    [
        {"switch_policy": "bad"},
        {"switch_policy": "affinity", "max_resident_models": 0},
        {"mode": "static", "switch_policy": "cost_aware"},
        {"cold_switch_seconds": -1},
        {"reload_switch_seconds": True},
        {"min_gain_seconds": float("nan")},
    ],
)
def test_partition_switch_settings_validate(changes):
    from data_juicer.core.elasticjuicer.compute_flow import PartitionComputeFlowConfig

    with pytest.raises(ComputeFlowError):
        PartitionComputeFlowConfig.parse({"max_resident_models": 1, **changes})


def test_overdue_stage_uses_spare_before_taking_donors_last_hot_slot():
    c = controller(workers=3, switch_policy="cost_aware", starvation_seconds=1)
    warm, spare = ("gpu", 0), ("gpu", 1)
    c.last_group[warm] = "screen"
    ready = {"features": queue(1, since=0), "screen": queue(1, since=1)}
    assert c.choose("gpu", [warm, spare], ready, {}, 2) == (spare, "features", "first_server")
    c.dispatched(spare, "features", "first_server")
    assert c.choose("gpu", [warm], ready, {"features": 1}, 2) == (warm, "screen", "resident")


def test_gain_at_configured_margin_does_not_switch():
    c = controller(switch_policy="cost_aware", cold_switch_seconds=1, min_gain_seconds=1)
    c.cost["features"] = 0.1
    key = ("gpu", 0)
    assert c.choose("gpu", [key], {"features": queue(80, rows=1)}, {"features": 2}, 0) is None
    wait = c.summary()["last_wait_by_group"]["features"]
    assert wait["reason"] == "insufficient_gain"
    assert wait["estimated_gain_seconds"] == 1
    assert c.choose("gpu", [key], {"features": queue(81, rows=1)}, {"features": 2}, 0)[2] == "gain"


def test_only_admitted_work_due_during_setup_can_tip_borrow():
    c = controller(switch_policy="cost_aware", lookahead=True, cold_switch_seconds=1)
    actor = ("gpu", 0)
    c.last_group[actor] = "screen"
    c.cost.update(screen=0.1, features=0.1)
    ready = {"features": queue(9, rows=1)}
    busy = {"features": 1}
    assert c.choose("gpu", [actor], ready, busy, 10) is None
    r = c.residency
    source = [dict(stage="screen", key=("gpu", i), rows=16) for i in range(2, 5)]
    for task in source:
        r.reservations[task["key"]] = ("screen", 12)
    r.forecast({"screen": {"features": 0.5}}, source, c.cost)
    assert c.choose("gpu", [actor], ready, busy, 10) is None
    for task in source:
        r.reservations[task["key"]] = ("screen", 10.2)
    r.forecast({"screen": {"features": 0.5}}, source, c.cost)
    assert c.choose("gpu", [actor], {}, busy, 10) is None
    assert c.choose("gpu", [actor], ready, busy, 10) == (actor, "features", "gain")
    assert r.decision["forecast_worker_seconds"] == pytest.approx(2.4)
    assert r.decision["forecast_needed_for_destination"]


def test_observed_release_transfers_to_new_destination_without_charging_startup_twice():
    r = controller(switch_policy="cost_aware").residency
    r.setup_priors = {g: dict(cold=5, reload=2, release=0.0) for g in ("a", "b", "c")}
    assert r._latency(("gpu", 2), "a", "c") == (5, True)
    r.observe(
        ("gpu", 0),
        "b",
        dict(model_switched=True, previous_resident="a", release_seconds=0.25, load_seconds=5.75, switch_seconds=6),
    )
    assert r._latency(("gpu", 2), "a", "c") == (5.25, True)
    assert r._latency(("gpu", 2), "a", "b") == (6, True)
    r.observe(
        ("gpu", 1),
        "a",
        dict(model_switched=True, previous_resident="c", release_seconds=1.25, load_seconds=3, switch_seconds=4.25),
    )
    assert r._latency(("gpu", 2), "c", "b") == (7, True)
