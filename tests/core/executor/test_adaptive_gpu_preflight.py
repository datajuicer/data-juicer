import json

import pytest

from data_juicer.config.config import build_base_parser
from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
from data_juicer.ops import Mapper
from tests.core.executor.test_gpu_memory_probe import FakeDataset, metrics


class AdaptiveProbeMapper(Mapper):
    _name = "audit_adaptive_probe"
    _batched_op = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._op_cfg = {self._name: dict(kwargs)}

    def process_batched(self, samples, rank=None):
        return samples


def mapper(**overrides):
    kwargs = dict(
        accelerator="cuda", batch_size=4, adaptive_batching=True, skip_op_error=False, ray_execution_mode="actor"
    )
    kwargs.update(overrides)
    return AdaptiveProbeMapper(**kwargs)


def test_probe_retries_clean_window_and_propagates_runtime_cap(tmp_path):
    calls = []

    def runner(op, rows, measure):
        calls.append((op.batch_size, [row["id"] for row in rows]))
        if op.batch_size > 2:
            rows[0]["id"] = -1
            raise RuntimeError("CUDA out of memory: injected")
        return {"rows": rows, "metrics": metrics(), "profile": {"steady_batch_seconds": 2, "steady_rows_per_second": 2}}

    op = mapper()
    data = FakeDataset([{"id": i} for i in range(4)])
    record = GPUMemoryProbe(str(tmp_path), oom_policy="adaptive", stage_runner=runner).resolve(data, [op])[0]
    assert calls == [(4, [0, 1, 2, 3]), (2, [0, 1, 2, 3])]
    assert op.batch_size == op._init_kwargs["batch_size"] == op._op_cfg[op._name]["batch_size"] == 2
    assert record["batch_size"] == 2 and record["requested_batch_size"] == 4
    assert record["sample_count"] == 4 and record["profile"]["steady_batch_seconds"] == 1
    assert record["probe_attempts"] == [4, 2]
    fresh = mapper()
    calls.clear()
    GPUMemoryProbe(
        str(tmp_path),
        oom_policy="adaptive",
        stage_runner=runner,
        hardware_reader=lambda: {"gpu_name": "Fake GPU", "total_mb": 1000},
    ).resolve(data, [fresh])
    assert calls == [] and fresh.batch_size == 2


@pytest.mark.parametrize(
    "kind,policy,kwargs,expected",
    [
        ("oom", "fail", {}, [4]),
        ("ordinary", "adaptive", {}, [4]),
        ("oom", "adaptive", {"adaptive_batching": False}, [4]),
        ("oom", "adaptive", {"skip_op_error": True}, [4]),
        ("oom", "adaptive", {}, [4, 2, 1]),
    ],
)
def test_only_opted_in_ooms_retry_and_failure_never_publishes(tmp_path, kind, policy, kwargs, expected):
    calls = []

    def fail(op, rows, measure):
        calls.append(op.batch_size)
        if kind == "oom":
            raise MemoryError("injected")
        raise ValueError("bad input")

    with pytest.raises(RuntimeError, match="formal Ray experiment was not started"):
        GPUMemoryProbe(str(tmp_path), oom_policy=policy, stage_runner=fail).resolve(
            FakeDataset([{"id": i} for i in range(4)]), [mapper(**kwargs)]
        )
    assert calls == expected
    assert not (tmp_path / "gpu_probe_results.json").exists()


def test_downstream_receives_every_original_row_after_backoff(tmp_path):
    observed = []

    def runner(op, rows, measure):
        if op.batch_size > 2:
            raise MemoryError("injected")
        observed.append([row["id"] for row in rows])
        return {"rows": rows, "metrics": metrics()}

    GPUMemoryProbe(str(tmp_path), oom_policy="adaptive", stage_runner=runner).resolve(
        FakeDataset([{"id": i} for i in range(8)]), [mapper(), mapper(batch_size=8)]
    )
    assert observed == [list(range(8)), list(range(8))]


def test_strict_policy_cannot_reuse_adaptive_measurement(tmp_path):
    def runner(op, rows, measure):
        if op.batch_size > 2:
            raise MemoryError("injected")
        return {"rows": rows, "metrics": metrics()}

    data = FakeDataset([{"id": i} for i in range(4)])
    GPUMemoryProbe(str(tmp_path), oom_policy="adaptive", stage_runner=runner).resolve(data, [mapper()])
    saved = (tmp_path / "gpu_probe_results.json").read_bytes()
    with pytest.raises(RuntimeError):
        GPUMemoryProbe(str(tmp_path), oom_policy="fail", stage_runner=runner).resolve(data, [mapper()])
    assert (tmp_path / "gpu_probe_results.json").read_bytes() == saved
    assert json.loads(saved)["oom_policy"] == "adaptive"


def test_policy_configuration_is_explicit():
    parser = build_base_parser()
    assert parser.parse_args(["--auto"]).partition.gpu_probe_oom_policy == "fail"
    assert (
        parser.parse_args(["--auto", "--partition.gpu_probe_oom_policy=adaptive"]).partition.gpu_probe_oom_policy
        == "adaptive"
    )
    with pytest.raises(ValueError, match="gpu_probe_oom_policy"):
        GPUMemoryProbe("unused", oom_policy="ignore")
