import json
from pathlib import Path
from types import SimpleNamespace

import pytest


def test_corrupt_resident_cache_cannot_supply_dispatch_costs():
    from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe

    profile = dict(
        cold=2, release=0.1, reload=1, input_share=0.5, trials=[dict(status="eligible", batch=4, rows_per_second=10)]
    )
    record = dict(
        memory=1,
        num_gpus=1,
        gpu_total_mb=1024,
        measured_memory_mb=40,
        memory_fraction=0.1,
        resident_profile=profile,
        batch_size=4,
        requested_batch_size=10,
        profile=dict(steady_rows_per_second=10),
    )
    assert GPUMemoryProbe._valid_cached_record(record)
    assert not GPUMemoryProbe._valid_cached_record(dict(record, batch_size=2))
    assert not GPUMemoryProbe._valid_cached_record(dict(record, resident_profile=dict(profile, cold=float("nan"))))


def test_probe_free_memory_admission(tmp_path):
    from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
    from tests.core.elasticjuicer.compute_flow_test_ops import LazyComputeFlowTestMapper

    op = LazyComputeFlowTestMapper(batch_size=4, skip_op_error=False)
    probe = GPUMemoryProbe(
        str(tmp_path), resident_tuning=dict(actors_per_gpu=2, probe_rows=32, memory_fraction_limit=0.8)
    )
    with pytest.raises(ValueError, match="calibrated memory"):
        probe.resolve_admission(None, [op], allow_measurement=False)
    op._gpu_memory_fraction = 0.4
    op._ej_resident_profile = {"input_share": 0.1}
    op._gpu_rows_per_second = 50.0
    assert probe.resolve_admission(None, [op], allow_measurement=False) == []
    assert op._ej_resident_profile is None and op._gpu_rows_per_second == 0
    assert op.batch_size == 4 and not list(tmp_path.iterdir())
    probe.resident_tuning["actors_per_gpu"] = 1
    fresh = LazyComputeFlowTestMapper(batch_size=4, skip_op_error=False)
    assert probe.resolve_admission(None, [fresh], allow_measurement=False) == []
    assert fresh.batch_size == 1 and fresh._ej_runtime_memory_limit == 0.8
    assert fresh._ej_runtime_batch_ceiling == 4
    probe.resolve_admission(None, [fresh], allow_measurement=False)
    assert fresh._ej_runtime_batch_ceiling == 4


def test_inband_memory_budget_retries_without_publishing_failed_slice(monkeypatch):
    import torch

    from data_juicer.core.elasticjuicer.adaptive_mapper import OOMSafeAdaptiveMapper
    from data_juicer.core.elasticjuicer.batch_controller import AdaptiveBatchController
    from data_juicer.core.elasticjuicer.partition_compute_flow import _ResidentWorker
    from data_juicer.core.executor import gpu_memory_probe

    def measure(call):
        value = call()
        return value, {"measured_memory_mb": len(value["id"]) * 100, "total_mb": 1000}

    monkeypatch.setattr(gpu_memory_probe, "_measure_cuda_call", measure)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    worker = _ResidentWorker([], 1024)
    worker.memory_limits = {"x": 0.55}
    controller = AdaptiveBatchController(initial_batch_size=1, max_batch_size=8)
    sizes = []

    def process(batch):
        sizes.append(len(batch["id"]))
        return batch

    mapper = OOMSafeAdaptiveMapper(lambda batch: worker._checked_slice("x", process, batch), controller)
    rows = {"id": list(range(256))}
    assert mapper(rows) == rows
    assert min(sizes) == 1 and max(sizes) > 4
    assert mapper.oom_retries >= 1


def test_resident_probe_accepts_arrow_mapper_results_without_mutating_inputs():
    import pyarrow as pa

    from data_juicer.core.executor.resident_probe import _run_candidate_rows

    def mapper(batch):
        batch["payload"][0].append(2)
        return pa.table(batch)

    rows = [dict(payload=[1])]
    assert _run_candidate_rows(SimpleNamespace(_name="arrow", batch_size=1, process_batched=mapper), rows) == [
        dict(payload=[1, 2])
    ]
    assert rows == [dict(payload=[1])]


def test_resident_profiles_reused_across_job_dirs_and_invalidated_on_changed_rows(tmp_path, monkeypatch):
    from data_juicer.core.executor import resident_probe
    from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
    from tests.core.executor.test_gpu_memory_probe import FakeDataset, FakeOp

    calls = []
    hardware = dict(total_mb=4096, gpu_name="test")

    def sample(probe, ops, candidates, rows):
        calls.append(rows)
        record = probe._record_from_metrics(
            0,
            ops[0],
            dict(hardware, measured_memory_mb=400),
            1,
            probe_mode="resident",
            dependencies=[],
            profile=dict(steady_rows_per_second=10),
        )
        record.update(
            batch_size=1,
            requested_batch_size=1,
            resident_profile=dict(
                cold=1,
                reload=0.5,
                release=0.1,
                input_share=1,
                trials=[dict(status="eligible", batch=1, rows_per_second=10)],
            ),
        )
        return [record]

    monkeypatch.setattr(resident_probe, "run_resident_probe", sample)
    monkeypatch.delenv("NVIDIA_TF32_OVERRIDE", raising=False)
    for job, value, reused in (("one", "a", 0), ("two", "a", 1), ("three", "b", 0), ("precision", "a", 0)):
        if job == "precision":
            monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "0")
        probe = GPUMemoryProbe(
            str(tmp_path / job), resident_tuning=dict(probe_rows=1), hardware_reader=lambda: hardware
        )
        probe.resolve(FakeDataset([dict(text=value)]), [FakeOp("gpu", accelerator="cuda")])
        assert probe.reused_stages == reused
        assert (tmp_path / job / "gpu_probe_results.json").is_file()
    assert len(calls) == 3

    # The job-local and shared files can independently lose their profile.
    # Corruption must trigger a fresh measurement, never a partial plan.
    for path in (Path(probe.report_path), Path(probe.shared_report)):
        report = json.loads(path.read_text())
        report["operators"][0]["resident_profile"] = None
        path.write_text(json.dumps(report))
    probe.resolve(FakeDataset([dict(text="a")]), [FakeOp("gpu", accelerator="cuda")])
    assert len(calls) == 4 and probe.reused_stages == 0
