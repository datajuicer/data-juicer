import os
import shutil
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np
from datasets import Dataset

from data_juicer.ops.filter.video_motion_score_filter import \
    VideoMotionScoreFilter, _position_video_capture, cv2
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoMotionScoreFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')  # 1.869317
    vid2_path = os.path.join(data_path, 'video2.mp4')  # 3.52111
    vid3_path = os.path.join(data_path, 'video3.mp4')  # 1.1731424

    img1_path = os.path.join(data_path, 'img6.jpg')

    def _run_helper(self, op, source_list, target_list, select_field=None):
        dataset = Dataset.from_list(source_list)
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = op.run(dataset)
        if select_field is not None:
            dataset = dataset.select_columns(column_names=select_field)
        else:
            dataset = dataset.select_columns(column_names=[op.video_key])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_default(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        op = VideoMotionScoreFilter()
        self._run_helper(op, ds_list, tgt_list)

    def test_downscale(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }]
        op = VideoMotionScoreFilter(min_score=1.0, size=120)
        self._run_helper(op, ds_list, tgt_list)

    def test_downscale_max(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }]
        op = VideoMotionScoreFilter(min_score=1.0, size=120, max_size=160)
        self._run_helper(op, ds_list, tgt_list)

    def test_downscale_relative(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }]
        op = VideoMotionScoreFilter(min_score=0.005, size=(120, 160), relative=True)
        self._run_helper(op, ds_list, tgt_list)

    def test_high(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid2_path]}]
        op = VideoMotionScoreFilter(min_score=3.0)
        self._run_helper(op, ds_list, tgt_list)

    def test_low(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid3_path]}]
        op = VideoMotionScoreFilter(min_score=0.0, max_score=1.50)
        self._run_helper(op, ds_list, tgt_list)

    def test_middle(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid1_path]}]
        op = VideoMotionScoreFilter(min_score=1.5, max_score=3.0)
        self._run_helper(op, ds_list, tgt_list)

    def test_any(self):
        ds_list = [{
            'videos': [self.vid1_path, self.vid2_path]
        }, {
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'videos': [self.vid1_path, self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path, self.vid2_path]
        }, {
            'videos': [self.vid1_path, self.vid3_path]
        }]
        op = VideoMotionScoreFilter(min_score=1.5,
                                    max_score=3.0,
                                    any_or_all='any')
        self._run_helper(op, ds_list, tgt_list)

    def test_all(self):
        ds_list = [{
            'videos': [self.vid1_path, self.vid2_path]
        }, {
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'videos': [self.vid1_path, self.vid3_path]
        }]
        tgt_list = []
        op = VideoMotionScoreFilter(min_score=1.5,
                                    max_score=3.0,
                                    any_or_all='all')
        self._run_helper(op, ds_list, tgt_list)

    def test_parallel(self):
        import multiprocess as mp
        mp.set_start_method('forkserver', force=True)

        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid1_path]}]
        op = VideoMotionScoreFilter(min_score=1.5, max_score=3.0, num_proc=2)
        self._run_helper(op, ds_list, tgt_list)

    def test_output_optical_flow(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        op = VideoMotionScoreFilter(if_output_optical_flow=True)
        dataset = Dataset.from_list(ds_list)
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats, num_proc=1)
        dataset = dataset.filter(op.process, num_proc=1)
        metas = dataset.select_columns(column_names=[Fields.meta])
        self.assertIn(MetaKeys.video_optical_flow, metas.features[Fields.meta])

        dataset = dataset.select_columns(column_names=[op.video_key])
        res_list = dataset.to_list()
        self.assertEqual(res_list, tgt_list)

    def test_short_forward_skips_preserve_sampled_frames(self):
        for fps in (0.25, 2, 30):
            with self.subTest(fps=fps):
                kwargs = {"sampling_fps": fps, "size": (16, 16), "if_output_optical_flow": True}
                baseline = VideoMotionScoreFilter(**kwargs)
                baseline.setup_model()
                expected = baseline._compute_motion_scores_from_video(self.vid1_path)
                sequential = VideoMotionScoreFilter(prefer_sequential_decode=True, **kwargs)
                sequential.setup_model()
                actual = sequential._compute_motion_scores_from_video(self.vid1_path)
                self.assertTrue(expected[1])
                self.assertEqual(actual, expected)

    def test_short_grab_failure_falls_back_to_the_requested_frame(self):
        cap = Mock()
        cap.get.side_effect = [3.0, 6.0]
        cap.grab.side_effect = [True, False]
        self.assertTrue(_position_video_capture(cap, 6, ffmpeg=True, prefer_sequential_decode=True))
        self.assertEqual(cap.grab.call_count, 2)
        cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 6)

    def test_clamped_seek_ends_video_sampling(self):
        cap = Mock()
        cap.get.return_value = 556.0
        cap.set.return_value = True
        self.assertFalse(_position_video_capture(cap, 585, ffmpeg=True, prefer_sequential_decode=False))
        cap.grab.assert_not_called()
        cap.set.assert_called_once_with(cv2.CAP_PROP_POS_FRAMES, 585)

    def test_frame_field(self):
        ds_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path]],
        }]
        tgt_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }]
        op = VideoMotionScoreFilter(min_score=0, max_score=3.0, frame_field='frames', num_proc=2)
        self._run_helper(op, ds_list, tgt_list, select_field=['frames'])

    def test_frame_field_without_original_fps(self):
        """When original_fps is not specified, all frames are processed
        (backward compatible behavior)."""
        ds_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path]],
        }]
        tgt_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }]
        op = VideoMotionScoreFilter(
            min_score=0, max_score=3.0,
            frame_field='frames', sampling_fps=2,
        )
        self._run_helper(op, ds_list, tgt_list, select_field=['frames'])

    def test_frame_field_with_original_fps(self):
        """When original_fps is specified, frames are sampled at sampling_fps
        rate. With original_fps=30 and sampling_fps=2, sampling_step=15.
        For 3 identical frames (idx 0,1,2), only idx 0 is selected
        (0 % 15 == 0), resulting in no optical flow pairs -> score=-1."""
        ds_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path]],
        }]
        # With original_fps=30 and sampling_fps=2, step=15,
        # only frame 0 is selected from each video -> only 1 frame ->
        # no optical flow -> score=-1, which is < min_score=0 -> filtered out
        tgt_list = []
        op = VideoMotionScoreFilter(
            min_score=0, max_score=3.0,
            frame_field='frames', sampling_fps=2, original_fps=30,
        )
        self._run_helper(op, ds_list, tgt_list, select_field=['frames'])

    def test_frame_field_with_original_fps_small_step(self):
        """When original_fps is close to sampling_fps, sampling_step is small.
        With original_fps=4 and sampling_fps=2, sampling_step=2.
        For 3 identical frames (idx 0,1,2), frames 0 and 2 are selected
        (0%2==0, 2%2==0), resulting in 1 optical flow pair. Since frames
        are identical, motion score is 0, which is within [0, 3.0]."""
        ds_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path]],
        }]
        # step=2: for 3 frames, idx 0,2 selected -> 1 flow pair -> score=0
        # for 2 frames, idx 0 selected -> no flow pair -> score=-1
        # for 1 frame, idx 0 selected -> no flow pair -> score=-1
        # score=0 is in [0, 3.0] -> kept; score=-1 is not -> filtered
        tgt_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }]
        op = VideoMotionScoreFilter(
            min_score=0, max_score=3.0,
            frame_field='frames', sampling_fps=2, original_fps=4,
        )
        self._run_helper(op, ds_list, tgt_list, select_field=['frames'])

    def test_frame_field_with_original_fps_equal_sampling_fps(self):
        """When original_fps equals sampling_fps, sampling_step=1, all frames
        are processed (same as not specifying original_fps)."""
        ds_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path]],
        }]
        tgt_list = [{
            'frames': [[self.img1_path, self.img1_path, self.img1_path]],
        }, {
            'frames': [[self.img1_path, self.img1_path]],
        }]
        op = VideoMotionScoreFilter(
            min_score=0, max_score=3.0,
            frame_field='frames', sampling_fps=2, original_fps=2,
        )
        self._run_helper(op, ds_list, tgt_list, select_field=['frames'])


class VideoMotionScoreSamplingTest(DataJuicerTestCaseBase):
    """Score a texture that moves by a known number of pixels per frame."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir)
        super().tearDown()

    def _make_frames(self, width, height, shift, num_frames):
        dx, dy = shift
        full_h, full_w = height + dy * num_frames, width + dx * num_frames
        noise = np.random.default_rng(0).integers(0, 256, (full_h // 8 + 1, full_w // 8 + 1, 3), np.uint8)
        texture = cv2.resize(noise, (full_w, full_h), interpolation=cv2.INTER_CUBIC)
        return [texture[dy * i:dy * i + height, dx * i:dx * i + width].copy() for i in range(num_frames)]

    def _write_video(self, name, frames, fps=30):
        import av
        path = os.path.join(self.tmp_dir, name)
        with av.open(path, 'w') as container:
            stream = container.add_stream('mpeg4', rate=fps)
            stream.height, stream.width = frames[0].shape[:2]
            stream.bit_rate = 8_000_000
            for frame in frames:
                container.mux(stream.encode(av.VideoFrame.from_ndarray(frame, format='bgr24')))
            container.mux(stream.encode())
        return path

    def _encode_frames(self, frames):
        return [cv2.imencode('.png', frame)[1].tobytes() for frame in frames]

    def _score(self, sample, **kwargs):
        op = VideoMotionScoreFilter(if_output_optical_flow=True, **kwargs)
        sample = op.compute_stats_single({**sample, Fields.stats: {}, Fields.meta: {}})
        flows = sample[Fields.meta][MetaKeys.video_optical_flow][0]
        return sample[Fields.stats][StatsKeys.video_motion_score][0], np.array(flows).shape

    def test_resizing_keeps_the_frame_orientation(self):
        for name, shift in (('horizontal', (2, 0)), ('vertical', (0, 2))):
            frames = self._make_frames(320, 192, shift, 6)
            sources = [
                ({'videos': [self._write_video(f'{name}.mp4', frames)]}, {}),
                ({'frames': [self._encode_frames(frames)]}, {'frame_field': 'frames'}),
            ]
            for sample, config in sources:
                with self.subTest(motion=name, source=next(iter(sample))):
                    score, shape = self._score(sample, sampling_fps=30, size=96, **config)
                    self.assertEqual(shape, (5, 96, 160, 2))
                    # halving the frame halves the motion, whatever its direction
                    self.assertAlmostEqual(score, 1.0, delta=0.15)

    def test_divisible_keeps_the_frame_orientation(self):
        # the widths of 480p videos (854) are not divisible by 8, the default of the RAFT op
        frames = self._make_frames(214, 120, (2, 0), 4)
        sources = [
            ({'videos': [self._write_video('divisible.mp4', frames)]}, {}),
            ({'frames': [self._encode_frames(frames)]}, {'frame_field': 'frames'}),
        ]
        for sample, config in sources:
            with self.subTest(source=next(iter(sample))):
                score, shape = self._score(sample, sampling_fps=30, divisible=8, **config)
                self.assertEqual(shape, (3, 120, 208, 2))
                self.assertAlmostEqual(score, 2.0, delta=0.2)

    def test_first_frame_pair_uses_the_sampling_interval(self):
        frames = self._make_frames(320, 192, (1, 0), 13)
        video = {'videos': [self._write_video('interval.mp4', frames)]}
        for prefer_sequential_decode in (False, True):
            with self.subTest(prefer_sequential_decode=prefer_sequential_decode):
                # frames 0, 6 and 12
                score, shape = self._score(video, sampling_fps=5,
                                           prefer_sequential_decode=prefer_sequential_decode)
                self.assertEqual(shape[0], 2)
                self.assertAlmostEqual(score, 6.0, delta=0.4)

                # the interval is capped to compare the first and the last frame of a short video
                score, shape = self._score(video, sampling_fps=1,
                                           prefer_sequential_decode=prefer_sequential_decode)
                self.assertEqual(shape[0], 1)
                self.assertAlmostEqual(score, 12.0, delta=0.8)

        # the same frames extracted beforehand get the same score
        score, shape = self._score({'frames': [self._encode_frames(frames)]}, frame_field='frames',
                                   sampling_fps=5, original_fps=30)
        self.assertEqual(shape[0], 2)
        self.assertAlmostEqual(score, 6.0, delta=0.4)


if __name__ == '__main__':
    unittest.main()
