import pytest

from data_juicer.config.config import build_base_parser
from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
from tests.core.executor.test_adaptive_gpu_preflight import mapper
from tests.core.executor.test_gpu_memory_probe import FakeGPUPipeline


class UnreadableInput:
    def get(self, count):
        raise AssertionError("Unsupported Pipeline plans must fail before scanning input")


def test_actionable_barrier_error_precedes_data_scan(tmp_path):
    ops = [FakeGPUPipeline(accelerator="cpu"), mapper(memory=1, num_gpus=1)]
    with pytest.raises(RuntimeError, match="gpu_probe_profile_configured_ops=false"):
        GPUMemoryProbe(str(tmp_path)).resolve(UnreadableInput(), ops)


def test_recommended_setting_actually_allows_explicit_pipeline_resources(tmp_path):
    ops = [FakeGPUPipeline(accelerator="cpu"), mapper(memory=1, num_gpus=1)]
    assert GPUMemoryProbe(str(tmp_path), profile_configured_ops=False).resolve(UnreadableInput(), ops) == []


def test_unresolved_resources_cannot_bypass_pipeline_barrier(tmp_path):
    with pytest.raises(RuntimeError, match="cannot replay"):
        GPUMemoryProbe(str(tmp_path), profile_configured_ops=False).resolve(
            UnreadableInput(), [FakeGPUPipeline(accelerator="cpu"), mapper()]
        )


def test_profile_control_default_and_validation():
    parser = build_base_parser()
    assert parser.parse_args(["--auto"]).partition.gpu_probe_profile_configured_ops is True
    cfg = parser.parse_args(["--auto", "--partition.gpu_probe_profile_configured_ops=false"])
    assert cfg.partition.gpu_probe_profile_configured_ops is False
    with pytest.raises(ValueError, match="boolean"):
        GPUMemoryProbe("unused", profile_configured_ops="false")
