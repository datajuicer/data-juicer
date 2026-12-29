"""Driver-observed task timeouts in Ray Compute Flow."""

from types import SimpleNamespace
from unittest.mock import Mock

import pyarrow as pa
import pytest

from data_juicer.core.elasticjuicer import ray_compute_flow as compute_flow_runtime
from data_juicer.core.elasticjuicer.compute_flow import ComputeFlowController

from .test_partitioned_ray_compute_flow import options


@pytest.fixture
def batch_driver(tmp_path, monkeypatch):
    """Run the real scheduler with virtual time and metadata refs keyed by (stage, unit)."""
    now = 0.0
    completed = []
    runtime = Mock()
    runtime.put.side_effect = lambda table: (table["id"][0].as_py(),)
    runtime.data.from_arrow_refs.side_effect = lambda refs: refs
    runtime.get.return_value = {"rows": 1, "seconds": 0.1}
    monkeypatch.setattr(compute_flow_runtime, "ray", runtime)
    monkeypatch.setattr(compute_flow_runtime, "time", SimpleNamespace(monotonic=lambda: now))

    def run(ready_at, *, event_cost=0, poll_cost=0, get_cost=0, stages=("map",)):
        def wait(refs, *, num_returns, timeout):
            nonlocal now
            assert 0 < num_returns <= len(refs)
            if timeout:
                now = max(now, min(now + timeout, min(ready_at[ref[1]] for ref in refs)))
            else:
                now += poll_cost
            done = [ref for ref in refs if ready_at[ref[1]] <= now][:num_returns]
            return done, [ref for ref in refs if ref not in done]

        def get(ref):
            nonlocal now
            now += get_cost
            return runtime.get.return_value

        def event(kind, **fields):
            nonlocal now
            if kind == "complete":
                completed.append((fields["unit"], fields["slot"]))
                if len(completed) == 1:
                    now += event_cost

        def submit(stage, payload, terminal):
            return (*payload, stage), (stage, payload[0])

        runtime.wait.side_effect = wait
        if get_cost:
            runtime.get.side_effect = get
        session = compute_flow_runtime.RayComputeFlowSession(options(task_timeout_seconds=1), tmp_path)
        session.pools.append({})
        session.flow = ComputeFlowController(
            compute_flow_runtime._compiled(stages, 2), session.options.controller_config()
        )
        session._event = event
        for slot in range(2):
            actor = Mock()
            actor.process.options.return_value.remote.side_effect = submit
            session.actors[("gpu", slot)] = actor
        batches = (pa.table({"id": [i]}) for i in range(len(ready_at)))
        try:
            return session._execute_batches(next(batches), batches, stages)
        finally:
            session.finish()

    return run, runtime, completed


@pytest.mark.parametrize("ready_at, event_cost", [(0.99, 0), (0.99, 0.02), (1.0, 0.02), (0.70, 0.31)])
def test_batch_ready_by_deadline(batch_driver, ready_at, event_cost):
    run, runtime, completed = batch_driver
    assert run([ready_at, ready_at], event_cost=event_cost) == [(0, "map"), (1, "map")]
    assert completed == [(0, 0), (1, 1)]
    assert runtime.get.call_count == 2


def test_batch_single_ready_before_slow_get(batch_driver):
    run, runtime, completed = batch_driver
    assert run([0.99], get_cost=0.02) == [(0, "map")]
    assert completed == [(0, 0)]
    assert compute_flow_runtime.time.monotonic() == pytest.approx(1.01)
    runtime.get.assert_called_once_with(("map", 0))
    assert all(call.kwargs["timeout"] > 0 for call in runtime.wait.call_args_list)


def test_batch_pending_timeout_after_completion_event(batch_driver):
    run, runtime, completed = batch_driver
    with pytest.raises(TimeoutError, match="task timed out"):
        run([0.99, 1.30], event_cost=0.02)
    assert completed == [(0, 0)]
    assert compute_flow_runtime.time.monotonic() == pytest.approx(1.01)
    assert runtime.get.call_count == 1


def test_batch_none_ready(batch_driver):
    run, runtime, completed = batch_driver
    with pytest.raises(TimeoutError, match="task timed out"):
        run([1.30, 1.30])
    assert not completed
    runtime.get.assert_not_called()
    assert all(call.kwargs["timeout"] > 0 for call in runtime.wait.call_args_list)


def test_batch_separate_wait_deadlines(batch_driver):
    run, _, completed = batch_driver
    with pytest.raises(TimeoutError, match="exceeded its timeout"):
        run([0.99, 0.99], poll_cost=0.02)
    assert completed == [(0, 0)]


def test_batch_reuses_both_slots_between_stages(batch_driver):
    run, _, completed = batch_driver
    assert run([0.99, 0.99], event_cost=0.02, stages=("a", "b")) == [(0, "a", "b"), (1, "a", "b")]
    assert completed == [(0, 0), (1, 1)] * 2


def test_batch_out_of_order_stages(batch_driver):
    run, runtime, completed = batch_driver
    assert run([0.6, 0.1], stages=("a", "b")) == [(0, "a", "b"), (1, "a", "b")]
    assert [unit for unit, _ in completed] == [1, 1, 0, 0]
    assert runtime.get.call_count == 4


def test_batch_task_error(batch_driver):
    run, runtime, completed = batch_driver
    runtime.get.side_effect = [runtime.get.return_value, ValueError("mapper failed")]
    with pytest.raises(ValueError, match="mapper failed"):
        run([0.99, 0.99], poll_cost=0.02)
    assert completed == [(0, 0)]
