import os
import unittest
from unittest.mock import MagicMock, call, patch

from datasets import Dataset

from data_juicer.ops.filter import video_motion_score_raft_filter as raft
from data_juicer.ops.filter.video_motion_score_raft_filter import \
    VideoMotionScoreRaftFilter
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RaftModelSetupTest(unittest.TestCase):
    def setUp(self):
        models = MagicMock()
        self.factory = models.optical_flow.raft_large
        self.transforms = MagicMock()
        self.cuda = MagicMock(return_value=False)
        for patcher in (
            patch.object(raft, "tvm", models),
            patch.object(raft, "tvt", self.transforms),
            patch.object(raft, "cuda_device_count", return_value=4),
            patch.object(VideoMotionScoreRaftFilter, "use_cuda", self.cuda),
            patch.object(VideoMotionScoreRaftFilter, "_compute_motion_scores_from_frames", return_value=(1.0, [])),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.op = VideoMotionScoreRaftFilter(frame_field="frames")

    def _score(self, rank=None):
        sample = {"frames": [["a", "b"]], Fields.stats: {}}
        result = self.op.compute_stats_single(sample, rank=rank)
        self.assertEqual(result[Fields.stats][StatsKeys.video_motion_score], [1.0])

    def test_lazy_cpu_reuse(self):
        self.factory.assert_not_called()
        for _ in range(3):
            self._score()
        self.assertEqual(self.factory.call_count, 1)
        self.factory.return_value.to.assert_called_once_with("cpu")
        self.factory.return_value.eval.assert_called_once_with()
        self.transforms.Compose.assert_called_once()
        self.assertEqual(self.op.device, "cpu")

    def test_reuse_by_resolved_device(self):
        self.cuda.return_value = True
        for rank in (1, 5, 2, 6):
            self._score(rank)
            self.assertEqual(self.op.device, f"cuda:{rank % 4}")
        self.assertEqual(self.factory.call_count, 2)
        self.assertEqual(self.factory.return_value.to.call_args_list, [call("cuda:1"), call("cuda:2")])
        self._score()
        self.assertEqual(self.op.device, "cuda:0")

    def test_skip_empty_and_cached_samples(self):
        empty = self.op.compute_stats_single({Fields.stats: {}})
        self.assertEqual(empty[Fields.stats][StatsKeys.video_motion_score].size, 0)
        cached = {"frames": [["a", "b"]], Fields.stats: {StatsKeys.video_motion_score: [3.0]}}
        result = self.op.compute_stats_single(cached)
        self.assertEqual(result[Fields.stats][StatsKeys.video_motion_score], [3.0])
        self.factory.assert_not_called()

    def test_retry_after_failed_transfer(self):
        self.factory.return_value.to.side_effect = [RuntimeError("transfer failed"), None]
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            self._score()
        self.assertIsNone(self.op.model)
        self.assertIsNone(self.op.device)
        self.assertIsNone(self.op.transforms)
        self._score()
        self._score()
        self.assertEqual(self.factory.call_count, 2)

    def test_failed_switch_preserves_previous_device(self):
        self.cuda.return_value = True
        first, failed, retry = MagicMock(), MagicMock(), MagicMock()
        failed.to.side_effect = RuntimeError("transfer failed")
        self.factory.side_effect = [first, failed, retry]
        self._score(0)
        transforms = self.op.transforms
        with self.assertRaisesRegex(RuntimeError, "transfer failed"):
            self._score(1)
        self.assertIs(self.op.model, first)
        self.assertIs(self.op.transforms, transforms)
        self.assertEqual(self.op.device, "cuda:0")
        self._score(1)
        self.assertIs(self.op.model, retry)
        self.assertEqual(self.op.device, "cuda:1")


class VideoMotionScoreRaftFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')  # 10.766147
    vid2_path = os.path.join(data_path, 'video2.mp4')  # 10.098914
    vid3_path = os.path.join(data_path, 'video3.mp4')  # 2.0731936

    def _run_helper(self, op, source_list, target_list):
        dataset = Dataset.from_list(source_list)
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = op.run(dataset)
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
        op = VideoMotionScoreRaftFilter()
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
        op = VideoMotionScoreRaftFilter(min_score=1.0, size=128)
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
        op = VideoMotionScoreRaftFilter(min_score=1.0, size=256, max_size=256)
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
        op = VideoMotionScoreRaftFilter(min_score=0.005, size=(128, 160), relative=True)
        self._run_helper(op, ds_list, tgt_list)

    def test_high(self):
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
        op = VideoMotionScoreRaftFilter(min_score=10)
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
        op = VideoMotionScoreRaftFilter(min_score=0.0, max_score=3)
        self._run_helper(op, ds_list, tgt_list)

    def test_middle(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid2_path]}]
        op = VideoMotionScoreRaftFilter(min_score=3, max_score=10.2)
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
            'videos': [self.vid2_path, self.vid3_path]
        }]
        op = VideoMotionScoreRaftFilter(min_score=3,
                                    max_score=10.2,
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
        op = VideoMotionScoreRaftFilter(min_score=3,
                                    max_score=10.2,
                                    any_or_all='all')
        self._run_helper(op, ds_list, tgt_list)

    def test_parallel(self):
        import multiprocess as mp
        mp.set_start_method('spawn', force=True)

        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid2_path]
        }, {
            'videos': [self.vid3_path]
        }]
        tgt_list = [{'videos': [self.vid2_path]}]
        op = VideoMotionScoreRaftFilter(min_score=3, max_score=10.2, num_proc=2)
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
        op = VideoMotionScoreRaftFilter(if_output_optical_flow=True)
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


if __name__ == '__main__':
    unittest.main()
