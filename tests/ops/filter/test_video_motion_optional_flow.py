"""Regression coverage for optional Farneback flow materialization."""

import copy
import unittest
from pathlib import Path
from unittest.mock import patch

from data_juicer.ops.filter.video_motion_score_filter import VideoCapture, VideoMotionScoreFilter, cv2
from data_juicer.utils.constant import Fields, MetaKeys


class VideoMotionOptionalFlowTest(unittest.TestCase):
    video = str(Path(__file__).resolve().parents[1] / "data" / "video1.mp4")

    def check_optional_output(self, source, **options):
        enabled = VideoMotionScoreFilter(if_output_optical_flow=True, size=32, **options)
        disabled = VideoMotionScoreFilter(if_output_optical_flow=False, size=32, **options)

        with_flow = enabled.compute_stats_single(copy.deepcopy(source))
        [matrices] = with_flow[Fields.meta][MetaKeys.video_optical_flow]
        self.assertGreater(len(matrices), 0)
        self.assertEqual(len(matrices[0][0][0]), 2)
        with patch(
            "data_juicer.ops.filter.video_motion_score_filter.np.stack",
            side_effect=AssertionError("disabled flow output must not stack matrices"),
        ):
            score_only = disabled.compute_stats_single(copy.deepcopy(source))
        self.assertEqual(score_only[Fields.stats], with_flow[Fields.stats])
        self.assertEqual(disabled.process_single(score_only), enabled.process_single(with_flow))
        self.assertNotIn(MetaKeys.video_optical_flow, score_only[Fields.meta])

    def test_video_without_requested_output(self):
        sample = {"videos": [self.video], Fields.stats: {}, Fields.meta: {}}
        self.check_optional_output(sample, sampling_fps=1.0)

    def test_frame_field_without_requested_output(self):
        frames = []
        with VideoCapture(self.video) as capture:
            for _ in range(5):
                ok, frame = capture.read()
                self.assertTrue(ok)
                ok, buffer = cv2.imencode(".png", frame)
                self.assertTrue(ok)
                frames.append(buffer.tobytes())

        sample = {"frames": [frames], Fields.stats: {}, Fields.meta: {}}
        self.check_optional_output(sample, frame_field="frames", original_fps=4.0, sampling_fps=2.0)
