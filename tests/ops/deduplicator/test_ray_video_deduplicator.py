import os
import unittest
from unittest.mock import Mock

from data_juicer.ops.deduplicator.ray_video_deduplicator import RayVideoDeduplicator
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase


class RayVideoDeduplicatorTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "data")
    video1_path = os.path.join(data_path, "video1.mp4")
    video2_path = os.path.join(data_path, "video2.mp4")
    video3_path = os.path.join(data_path, "video3.mp4")
    # video6.mp4 is a duplicate sample of video1.mp4
    video6_path = os.path.join(data_path, "video6.mp4")
    if not os.path.exists(video6_path):
        os.symlink(video1_path, video6_path)
    # video7.mp4 is a duplicate sample of video2.mp4
    video7_path = os.path.join(data_path, "video7.mp4")
    if not os.path.exists(video7_path):
        os.symlink(video2_path, video7_path)
    # video8.mp4 is a duplicate sample of video3.mp4
    video8_path = os.path.join(data_path, "video8.mp4")
    if not os.path.exists(video8_path):
        os.symlink(video3_path, video8_path)
    # video9.mp4 is a duplicate sample of video8.mp4
    video9_path = os.path.join(data_path, "video9.mp4")
    if not os.path.exists(video9_path):
        os.symlink(video8_path, video9_path)

    def _run_video_deduplicator(self, samples, target_list, **kwargs):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        # Keep each fixture in one batch so we can assert which copy survives.
        op = RayVideoDeduplicator(num_proc=1, auto_op_parallelism=False, **kwargs)
        dataset = RayDataset(ray.data.from_items(samples, override_num_blocks=1), auto_op_parallelism=False)
        dataset.process([op])
        rows = dataset.data.take_all()
        self.assertEqual([{key: row[key] for key in samples[0]} for row in rows], target_list)

    @TEST_TAG("ray")
    def test_missing_videos_bypass_backend(self):
        op = RayVideoDeduplicator()
        op.backend = Mock()
        batch = op.compute_stats({"videos": [None, [], None]})
        self.assertEqual(op.process(batch), [True, True, True])
        self.assertTrue(op.process_single(op.compute_stats_single({})))
        op.backend.is_unique_batch.assert_not_called()
        op.backend.is_unique.assert_not_called()

    @TEST_TAG("ray")
    def test_1(self):

        ds_list = [{"videos": [self.video1_path]}, {"videos": [self.video2_path]}, {"videos": [self.video3_path]}]
        tgt_list = [{"videos": [self.video1_path]}, {"videos": [self.video2_path]}, {"videos": [self.video3_path]}]
        self._run_video_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_2(self):

        ds_list = [{"videos": [self.video1_path]}, {"videos": [self.video2_path]}, {"videos": [self.video2_path]}]
        tgt_list = [{"videos": [self.video1_path]}, {"videos": [self.video2_path]}]
        self._run_video_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_3(self):

        ds_list = [
            {"videos": [self.video1_path]},
            {"videos": [self.video2_path]},
            {"videos": [self.video3_path]},
            {"videos": [self.video6_path]},
            {"videos": [self.video7_path]},
            {"videos": [self.video8_path]},
            {"videos": [self.video9_path]},
        ]
        tgt_list = [{"videos": [self.video1_path]}, {"videos": [self.video2_path]}, {"videos": [self.video3_path]}]
        self._run_video_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_3_consider_text(self):

    #     ds_list = [{
    #         'videos': [self.video1_path],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'videos': [self.video3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [self.video6_path],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video7_path],
    #         'text': '<video> text5'
    #     }, {
    #         'videos': [self.video8_path],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [self.video9_path],
    #         'text': '<video> text7'
    #     }]
    #     tgt_list = [{
    #         'videos': [self.video1_path],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'videos': [self.video3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [self.video7_path],
    #         'text': '<video> text5'
    #     }, {
    #         'videos': [self.video9_path],
    #         'text': '<video> text7'
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayVideoDeduplicator(consider_text=True)
    #     self._run_video_deduplicator(dataset, tgt_list, op)

    @TEST_TAG("ray")
    def test_4(self):

        ds_list = [
            {"videos": [self.video1_path, self.video2_path, self.video3_path]},
            {"videos": [self.video6_path, self.video7_path, self.video8_path]},
            {"videos": [self.video9_path, self.video7_path]},
            {"videos": [self.video8_path, self.video7_path]},
        ]
        tgt_list = [
            {"videos": [self.video1_path, self.video2_path, self.video3_path]},
            {"videos": [self.video9_path, self.video7_path]},
        ]
        self._run_video_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_4_consider_text(self):

    #     ds_list = [{
    #         'videos': [self.video1_path, self.video2_path, self.video3_path],
    #         'text': '<video> text1 <video> text2 <video> text3',
    #     }, {
    #         'videos': [self.video6_path, self.video7_path, self.video8_path],
    #         'text': '<video> text1 <video> text2 <video> text3',
    #     }, {
    #         'videos': [self.video9_path, self.video7_path],
    #         'text': '<video> text3 <video> text2',
    #     }, {
    #         'videos': [self.video8_path, self.video7_path],
    #         'text': '<video> text6 <video> text2',
    #     }]
    #     tgt_list = [{
    #         'videos': [self.video1_path, self.video2_path, self.video3_path],
    #         'text': '<video> text1 <video> text2 <video> text3',
    #     }, {
    #         'videos': [self.video9_path, self.video7_path],
    #         'text': '<video> text3 <video> text2',
    #     }, {
    #         'videos': [self.video8_path, self.video7_path],
    #         'text': '<video> text6 <video> text2',
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayVideoDeduplicator(consider_text=True)
    #     self._run_video_deduplicator(dataset, tgt_list, op)

    @TEST_TAG("ray")
    def test_5(self):

        ds_list = [
            {"videos": [self.video1_path, self.video2_path]},
            {"videos": [self.video2_path, self.video1_path]},
            {"videos": [self.video6_path, self.video7_path]},
            {"videos": [self.video9_path, self.video9_path]},
            {"videos": [self.video8_path, self.video8_path]},
        ]
        tgt_list = [
            {"videos": [self.video1_path, self.video2_path]},
            {"videos": [self.video2_path, self.video1_path]},
            {"videos": [self.video9_path, self.video9_path]},
        ]
        self._run_video_deduplicator(ds_list, tgt_list)

    @TEST_TAG("ray")
    def test_no_video(self):

        ds_list = [
            {"videos": [], "text": "<video> text1"},
            {"videos": [self.video2_path], "text": "<video> text2"},
            {"videos": [self.video3_path], "text": "<video> text3"},
            {"videos": [], "text": "<video> text1"},
            {"videos": [self.video7_path], "text": "<video> text5"},
            {"videos": [], "text": "<video> text3"},
            {"videos": [self.video9_path], "text": "<video> text7"},
        ]
        tgt_list = [
            {"videos": [], "text": "<video> text1"},
            {"videos": [self.video2_path], "text": "<video> text2"},
            {"videos": [self.video3_path], "text": "<video> text3"},
            {"videos": [], "text": "<video> text1"},
            {"videos": [], "text": "<video> text3"},
        ]
        self._run_video_deduplicator(ds_list, tgt_list)

    # @TEST_TAG("ray")
    # def test_no_video_consider_text(self):

    #     ds_list = [{
    #         'videos': [],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'videos': [self.video3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video7_path],
    #         'text': '<video> text5'
    #     }, {
    #         'videos': [],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [self.video9_path],
    #         'text': '<video> text3'
    #     }]
    #     tgt_list = [{
    #         'videos': [],
    #         'text': '<video> text1'
    #     }, {
    #         'videos': [self.video2_path],
    #         'text': '<video> text2'
    #     }, {
    #         'videos': [self.video3_path],
    #         'text': '<video> text3'
    #     }, {
    #         'videos': [self.video7_path],
    #         'text': '<video> text5'
    #     }, {
    #         'videos': [],
    #         'text': '<video> text3'
    #     }]
    #     dataset = self.generate_dataset(ds_list)
    #     op = RayVideoDeduplicator(consider_text=True)
    #     self._run_video_deduplicator(dataset, tgt_list, op)


if __name__ == "__main__":
    unittest.main()
