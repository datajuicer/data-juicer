import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from data_juicer.core.elasticjuicer.compute_flow import compute_flow_config
from data_juicer.core.executor.ray_gpu_resources import (
    _IntervalResourceError,
    gpu_actor_requests_fit,
    make_gpu_probe,
    validate_ray_fallback,
)


class RayGPUResourcesTest(unittest.TestCase):
    def test_ordinary_ray_probe_keeps_lightweight_cache_policy(self):
        with TemporaryDirectory() as work_dir:
            for executor in ("ray", "ray_partitioned"):
                for enabled in (False, True):
                    with self.subTest(executor=executor, enabled=enabled):
                        cfg = {"executor_type": executor, "compute_flow": {"enabled": enabled}}
                        probe = make_gpu_probe(cfg, work_dir, {}, compute_flow_config(cfg))
                        self.assertIs(probe.strict_cache, enabled)

    def test_fractional_actors_respect_memory_and_worker_limits_per_device(self):
        for memory, limit in ((0.55, 4), (0.25, 1)):
            with self.subTest(memory=memory, limit=limit):
                specs = [dict(num_gpus=0.25, memory_fraction=memory, max_per_device=limit)]
                self.assertFalse(gpu_actor_requests_fit(specs, [2], total_gpus=1))
                self.assertTrue(gpu_actor_requests_fit(specs, [2], total_gpus=2))

    @patch("data_juicer.utils.ray_cluster_utils.detect_cluster_topology")
    def test_fallback_reserves_an_input_cpu_above_the_actor_minimum(self, topology):
        op = SimpleNamespace(use_ray_actor=lambda: True, num_proc=(2, 8), num_cpus=1, accelerator="cuda", num_gpus=0.5)
        topology.return_value = SimpleNamespace(total_cpus=3, total_gpus=1)
        validate_ray_fallback([op], {})
        topology.return_value.total_cpus = 2
        with self.assertRaisesRegex(_IntervalResourceError, "input CPU"):
            validate_ray_fallback([op], {})
