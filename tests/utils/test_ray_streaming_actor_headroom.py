from unittest.mock import patch

from data_juicer.ops.filter.text_length_filter import TextLengthFilter
from data_juicer.ops.mapper.whitespace_normalization_mapper import (
    WhitespaceNormalizationMapper,
)
from data_juicer.utils import ray_utils
from data_juicer.utils.process_utils import calculate_ray_np
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RayStreamingActorHeadroomTest(DataJuicerTestCaseBase):
    def allocate(self, operators, cpus):
        with (
            patch.object(ray_utils, "ray_cpu_count", return_value=cpus),
            patch.object(ray_utils, "ray_gpu_count", return_value=0),
            patch.object(ray_utils, "ray_available_memories", return_value=[16 * 1024]),
        ):
            calculate_ray_np(operators, reserve_streaming_task_cpu=True)

    def test_automatic_actor_pools_leave_capacity_for_tasks(self):
        operators = [
            WhitespaceNormalizationMapper(ray_execution_mode="actor", num_cpus=1),
            TextLengthFilter(ray_execution_mode="actor", num_cpus=1),
        ]
        self.allocate(operators, cpus=4)
        minima = [op.num_proc[0] if isinstance(op.num_proc, tuple) else op.num_proc for op in operators]
        self.assertEqual(sum(minima), 3)

    def test_infeasible_actor_minima_report_the_missing_task_cpu(self):
        operators = [
            WhitespaceNormalizationMapper(ray_execution_mode="actor", num_cpus=1),
            TextLengthFilter(ray_execution_mode="actor", num_cpus=1),
        ]
        with self.assertRaisesRegex(ValueError, "leaving fewer than 1 CPU for streaming tasks"):
            self.allocate(operators, cpus=2)

    def test_zero_cpu_actor_does_not_reserve_extra_headroom(self):
        op = WhitespaceNormalizationMapper(ray_execution_mode="actor", num_cpus=0)
        self.allocate([op], cpus=1)
        self.assertEqual(op.num_proc, 1)
        self.assertEqual(op.num_cpus, 0)

    def test_fixed_zero_cpu_actor_leaves_the_requested_task_cpu_available(self):
        mapper = WhitespaceNormalizationMapper(ray_execution_mode="actor", num_cpus=2)
        filter_op = TextLengthFilter(ray_execution_mode="actor", num_cpus=0, num_proc=1)

        self.allocate([mapper, filter_op], cpus=3)

        self.assertEqual((mapper.num_cpus, mapper.num_proc), (2, 1))
        self.assertEqual((filter_op.num_cpus, filter_op.num_proc), (0, 1))
