"""Regression tests for PyAV context cleanup and FusedSequentialBatchOp profiling."""

import sys
import unittest
from collections import deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

from data_juicer.ops.base_op import Mapper
from data_juicer.ops.fused_batch_executor import (
    GENERAL_FUSED_EXECUTION_POLICY,
    _cleanup_context_rows,
    execute_sequential_batch,
)
from data_juicer.ops.fused_sequential_batch_op import FusedSequentialBatchOp
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class _FakeVideoStream:
    def __init__(self):
        self.close = Mock()


class _FakeInputContainer:
    def __init__(self, video_streams=None, close_side_effect=None):
        self.streams = SimpleNamespace(video=list(video_streams or []))
        self.close = Mock(side_effect=close_side_effect)


class _DummyAvModuleObject:
    pass


_DummyAvModuleObject.__module__ = "av.container"


class _MockMapper(Mapper):
    _batched_op = True

    def __init__(self, name="mock_mapper", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._name = name

    def process_batched(self, samples, rank=None, **kwargs):
        return samples


class _ContextContainerWriter(Mapper):
    _batched_op = True

    def __init__(self, containers, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._name = "context_container_writer"
        self._containers = containers

    def process_batched(self, samples, context=False):
        if context:
            for key, container in self._containers.items():
                samples[Fields.context][0][key] = container
        return samples


class _FailingMapper(Mapper):
    _batched_op = True

    def __init__(self, message="sub-op boom", *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._name = "failing_mapper"
        self._message = message

    def process_batched(self, samples, context=False):
        raise RuntimeError(self._message)


class TestCleanupContextRows(DataJuicerTestCaseBase):
    def test_closes_audio_only_and_multi_stream_containers_once(self):
        audio_only = _FakeInputContainer(video_streams=[])
        stream_1 = _FakeVideoStream()
        stream_2 = _FakeVideoStream()
        normal_video = _FakeInputContainer(video_streams=[stream_1, stream_2])
        fake_av_container = SimpleNamespace(InputContainer=_FakeInputContainer)

        context_rows = [
            None,
            {"audio": audio_only, "plain": "value"},
            {"audio_dup": audio_only, "video": normal_video},
        ]

        with patch.dict(sys.modules, {"av.container": fake_av_container}):
            _cleanup_context_rows(context_rows)

        audio_only.close.assert_called_once_with()
        stream_1.close.assert_called_once_with(strict=False)
        stream_2.close.assert_called_once_with(strict=False)
        normal_video.close.assert_called_once_with()

    def test_execute_sequential_batch_closes_containers_on_success_and_error(self):
        fake_av_container = SimpleNamespace(InputContainer=_FakeInputContainer)

        audio_only_ok = _FakeInputContainer(video_streams=[])
        stream_ok = _FakeVideoStream()
        video_ok = _FakeInputContainer(video_streams=[stream_ok])
        with patch.dict(sys.modules, {"av.container": fake_av_container}):
            result = execute_sequential_batch(
                {"text": ["a"]},
                [_ContextContainerWriter({"a": audio_only_ok, "v": video_ok})],
                policy=GENERAL_FUSED_EXECUTION_POLICY,
            )

        self.assertNotIn(Fields.context, result)
        audio_only_ok.close.assert_called_once_with()
        stream_ok.close.assert_called_once_with(strict=False)
        video_ok.close.assert_called_once_with()

        audio_only_err = _FakeInputContainer(video_streams=[])
        stream_err = _FakeVideoStream()
        video_err = _FakeInputContainer(video_streams=[stream_err])
        with patch.dict(sys.modules, {"av.container": fake_av_container}):
            with self.assertRaisesRegex(RuntimeError, "sub-op boom"):
                execute_sequential_batch(
                    {"text": ["a"]},
                    [_ContextContainerWriter({"a": audio_only_err, "v": video_err}), _FailingMapper()],
                    policy=GENERAL_FUSED_EXECUTION_POLICY,
                )

        audio_only_err.close.assert_called_once_with()
        stream_err.close.assert_called_once_with(strict=False)
        video_err.close.assert_called_once_with()

    def test_close_error_logs_warning_and_closes_remaining_containers(self):
        failing_container = _FakeInputContainer(video_streams=[], close_side_effect=RuntimeError("close failed"))
        second_stream = _FakeVideoStream()
        second_container = _FakeInputContainer(video_streams=[second_stream])
        fake_av_container = SimpleNamespace(InputContainer=_FakeInputContainer)

        with (
            patch.dict(sys.modules, {"av.container": fake_av_container}),
            patch("loguru.logger.warning") as mock_warning,
        ):
            _cleanup_context_rows([{"first": failing_container, "second": second_container}])

        failing_container.close.assert_called_once_with()
        second_stream.close.assert_called_once_with(strict=False)
        second_container.close.assert_called_once_with()
        mock_warning.assert_called_once()
        self.assertIn("close failed", mock_warning.call_args.args[0])

    def test_does_not_import_or_install_av_when_unloaded(self):
        dummy_av_obj = _DummyAvModuleObject()
        with (
            patch.dict(sys.modules, {"av": None, "av.container": None}),
            patch(
                "data_juicer.utils.lazy_loader.LazyLoader._install_package",
                side_effect=AssertionError("Cleanup must not install PyAV"),
            ),
            patch(
                "data_juicer.utils.lazy_loader.LazyLoader._load",
                side_effect=AssertionError("Cleanup must not load PyAV"),
            ),
        ):
            _cleanup_context_rows([{"text": "hello", "fake_av": dummy_av_obj}])
            result = execute_sequential_batch(
                {"text": ["hello"]},
                [_ContextContainerWriter({"fake_av": dummy_av_obj, "text": "hello"})],
                policy=GENERAL_FUSED_EXECUTION_POLICY,
            )

        self.assertNotIn(Fields.context, result)


class TestFusedSequentialBatchOpProfiling(DataJuicerTestCaseBase):
    def test_profiling_history_is_bounded_to_log_interval(self):
        fused = FusedSequentialBatchOp(
            fused_ops=[_MockMapper("op_a"), _MockMapper("op_b")],
            accelerator="cpu",
        )
        total_batches = 65
        ticks = []
        cursor = 0.0
        expected_op_a = []
        expected_op_b = []
        for batch_idx in range(total_batches):
            dur_a = (batch_idx + 1) * 0.001
            dur_b = (batch_idx + 1) * 0.002
            ticks.extend([cursor, cursor + dur_a])
            cursor += dur_a
            ticks.extend([cursor, cursor + dur_b])
            cursor += dur_b
            expected_op_a.append(dur_a * 1000.0)
            expected_op_b.append(dur_b * 1000.0)

        with patch("data_juicer.ops.fused_batch_executor.perf_counter", side_effect=ticks):
            for _ in range(total_batches):
                fused.process_batched({"text": ["sample"]})

        self.assertEqual(fused._prof_batch_count, total_batches)
        self.assertEqual(set(fused._prof_op_wall_ms.keys()), {"op_a", "op_b"})

        interval = fused._prof_log_interval
        self.assertEqual(interval, 10)
        for key, expected in (("op_a", expected_op_a), ("op_b", expected_op_b)):
            history = fused._prof_op_wall_ms[key]
            self.assertIsInstance(history, deque)
            self.assertEqual(history.maxlen, interval)
            self.assertEqual(len(history), interval)
            for actual_ms, expected_ms in zip(history, expected[-interval:]):
                self.assertAlmostEqual(actual_ms, expected_ms, places=6)

    def test_duplicate_sub_op_names_keep_separate_timings(self):
        fused = FusedSequentialBatchOp(
            fused_ops=[
                _MockMapper("whitespace_normalization_mapper"),
                _MockMapper("unique_mapper"),
                _MockMapper("whitespace_normalization_mapper"),
            ],
            accelerator="cpu",
        )
        total_batches = 15
        ticks = []
        cursor = 0.0
        expected = {
            "whitespace_normalization_mapper#0": [],
            "unique_mapper": [],
            "whitespace_normalization_mapper#2": [],
        }
        for batch_idx in range(total_batches):
            durations = (
                ("whitespace_normalization_mapper#0", 0.001 + batch_idx * 0.0001),
                ("unique_mapper", 0.005 + batch_idx * 0.0001),
                ("whitespace_normalization_mapper#2", 0.020 + batch_idx * 0.0001),
            )
            for label, dur in durations:
                ticks.extend([cursor, cursor + dur])
                cursor += dur
                expected[label].append(dur * 1000.0)

        with patch("data_juicer.ops.fused_batch_executor.perf_counter", side_effect=ticks):
            for _ in range(total_batches):
                fused.process_batched({"text": ["sample"]})

        self.assertEqual(set(fused._prof_op_wall_ms.keys()), set(expected.keys()))
        interval = fused._prof_log_interval
        for label, values in expected.items():
            history = fused._prof_op_wall_ms[label]
            self.assertIsInstance(history, deque)
            self.assertEqual(history.maxlen, interval)
            self.assertEqual(len(history), interval)
            for actual_ms, expected_ms in zip(history, values[-interval:]):
                self.assertAlmostEqual(actual_ms, expected_ms, places=6)

        self.assertNotEqual(
            list(fused._prof_op_wall_ms["whitespace_normalization_mapper#0"]),
            list(fused._prof_op_wall_ms["whitespace_normalization_mapper#2"]),
        )

    def test_duplicate_label_avoids_collision_with_existing_name(self):
        ops = [_MockMapper("dup"), _MockMapper("dup"), _MockMapper("dup#0")]
        labels = FusedSequentialBatchOp._build_profiling_op_labels(ops)

        self.assertEqual(len(labels), 3)
        self.assertEqual(len(set(labels)), 3)
        self.assertEqual(labels[2], "dup#0")
        self.assertNotEqual(labels[0], "dup#0")
        self.assertNotEqual(labels[1], "dup#0")


if __name__ == "__main__":
    unittest.main(verbosity=2)
