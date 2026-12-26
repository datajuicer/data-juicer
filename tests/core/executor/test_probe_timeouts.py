from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import pytest
import ray

from data_juicer.core.executor import gpu_memory_probe as module
from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe


@pytest.mark.parametrize("hardware", [False, True])
def test_ordered_and_hardware_waits_cancel_only_their_task(monkeypatch, hardware):
    remote = Mock()
    remote.options.return_value = remote
    remote.remote.return_value = "owned-task"
    fake = Mock(exceptions=ray.exceptions)
    fake.remote.return_value = Mock(return_value=remote)
    fake.get.side_effect = ray.exceptions.GetTimeoutError("busy")
    monkeypatch.setattr(module, "ray", fake)
    ticks = iter((0, 0, 1, 1))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    probe = GPUMemoryProbe("unused", probe_timeout_seconds=1)
    with pytest.raises(TimeoutError, match="including resource wait"):
        if hardware:
            probe._read_hardware_with_ray()
        else:
            probe._run_stage_with_ray(SimpleNamespace(_name="blocked", accelerator="cpu"), [], False)
    fake.get.assert_called_once_with("owned-task", timeout=1)
    fake.cancel.assert_called_once_with("owned-task", force=True)


def test_explicit_unbounded_wait_keeps_heartbeats(monkeypatch):
    fake = Mock(exceptions=ray.exceptions)
    fake.get.side_effect = [ray.exceptions.GetTimeoutError("busy"), {"ok": True}]
    monkeypatch.setattr(module, "ray", fake)
    assert GPUMemoryProbe("unused", probe_timeout_seconds=None)._get_probe_result("task", "op") == {"ok": True}
    assert fake.get.call_count == 2
    fake.get.assert_called_with("task", timeout=30)
    fake.cancel.assert_not_called()


@pytest.mark.parametrize("invalid", [0, -1, True, float("nan"), float("inf")])
def test_invalid_deadline_fails_closed(invalid):
    with pytest.raises(ValueError):
        GPUMemoryProbe("unused", probe_timeout_seconds=invalid)


def test_real_ray_pending_task_is_cancelled(ray_cluster):
    # Keep this task pending regardless of how many GPUs the shared cluster has.
    unavailable = f"unavailable_{uuid4().hex}"
    future = ray_cluster.remote(num_cpus=0, resources={unavailable: 1})(lambda: True).remote()
    try:
        with pytest.raises(TimeoutError, match="resource wait"):
            GPUMemoryProbe("unused", probe_timeout_seconds=0.1)._get_probe_result(future, "pending")
        with pytest.raises(ray.exceptions.TaskCancelledError):
            ray.get(future, timeout=5)
        assert ray.get(ray.remote(lambda: 42).remote(), timeout=5) == 42
    finally:
        # Even a failed cancellation assertion must not leave an unschedulable task.
        ray.cancel(future, force=True)
