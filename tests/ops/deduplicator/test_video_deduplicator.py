import os
import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.deduplicator.video_deduplicator import VideoDeduplicator
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
import hashlib
from pathlib import Path
from unittest.mock import Mock
from unittest.mock import patch
from data_juicer.utils.constant import Fields
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.mm_utils import close_video
from data_juicer.utils.mm_utils import load_video


class VideoDeduplicatorTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    video1_path = os.path.join(data_path, 'video1.mp4')
    video2_path = os.path.join(data_path, 'video2.mp4')
    video3_path = os.path.join(data_path, 'video3.mp4')
    # video6.mp4 is a duplicate sample of video1.mp4
    video6_path = os.path.join(data_path, 'video6.mp4')
    if not os.path.exists(video6_path):
        os.symlink(video1_path, video6_path)
    # video7.mp4 is a duplicate sample of video2.mp4
    video7_path = os.path.join(data_path, 'video7.mp4')
    if not os.path.exists(video7_path):
        os.symlink(video2_path, video7_path)
    # video8.mp4 is a duplicate sample of video3.mp4
    video8_path = os.path.join(data_path, 'video8.mp4')
    if not os.path.exists(video8_path):
        os.symlink(video3_path, video8_path)
    # video9.mp4 is a duplicate sample of video8.mp4
    video9_path = os.path.join(data_path, 'video9.mp4')
    if not os.path.exists(video9_path):
        os.symlink(video8_path, video9_path)

    def _run_video_deduplicator(self, dataset: Dataset, target_list, op, show_num: int = 0):
        expected_keys = [op.video_key, op.text_key]
        key_list = [key for key in expected_keys
                    if len(target_list) > 0 and key in target_list[0]]

        dataset = dataset.map(op.compute_hash)
        dataset, dup_pairs = op.process(dataset, show_num=show_num)
        dataset = dataset.select_columns(column_names=key_list)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)
        return dup_pairs
    
    def test_multi_worker_deduplication(self):
        rows = [
            {"id": 1, "text": "first", "videos": [self.video1_path]},
            {"id": 2, "text": "second", "videos": [self.video1_path]},
        ]
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc):
                op = VideoDeduplicator(num_proc=num_proc, auto_op_parallelism=False)
                result = op.run(Dataset.from_list(rows))
                self.assertEqual(result["id"][:], [1])

    def test_0(self):
        
        ds_list = [{
            'videos': [self.video1_path]
        }]
        tag_list = [{
            'videos': [self.video1_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        dup_pairs = self._run_video_deduplicator(dataset, tag_list, op)
        self.assertEqual(len(dup_pairs), 0)

    def test_1(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)
    
    def test_1_show_num(self):
        
        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        dup_pairs = self._run_video_deduplicator(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 0)

    def test_2(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video2_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)
    
    def test_2_show_num(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video2_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        dup_pairs = self._run_video_deduplicator(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 1)

    def test_3(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }, {
            'videos': [self.video6_path]
        }, {
            'videos': [self.video7_path]
        }, {
            'videos': [self.video8_path]
        }, {
            'videos': [self.video9_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_3_consider_text(self):

        ds_list = [{
            'videos': [self.video1_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video6_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [self.video8_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text7'
        }]
        tgt_list = [{
            'videos': [self.video1_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text7'
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator(consider_text=True)
        self._run_video_deduplicator(dataset, tgt_list, op)
    
    def test_3_consider_text_show_num(self):

        ds_list = [{
            'videos': [self.video1_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video6_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [self.video8_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text7'
        }]
        tgt_list = [{
            'videos': [self.video1_path],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text7'
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator(consider_text=True)
        dup_pairs = self._run_video_deduplicator(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 1)

    def test_4(self):

        ds_list = [{
            'videos': [self.video1_path, self.video2_path, self.video3_path]
        }, {
            'videos': [self.video6_path, self.video7_path, self.video8_path]
        }, {
            'videos': [self.video9_path, self.video7_path]
        }, {
            'videos': [self.video8_path, self.video7_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path, self.video2_path, self.video3_path]
        }, {
            'videos': [self.video9_path, self.video7_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_4_consider_text(self):

        ds_list = [{
            'videos': [self.video1_path, self.video2_path, self.video3_path],
            'text': '<video> text1 <video> text2 <video> text3',
        }, {
            'videos': [self.video6_path, self.video7_path, self.video8_path],
            'text': '<video> text1 <video> text2 <video> text3',
        }, {
            'videos': [self.video9_path, self.video7_path],
            'text': '<video> text3 <video> text2',
        }, {
            'videos': [self.video8_path, self.video7_path],
            'text': '<video> text6 <video> text2',
        }]
        tgt_list = [{
            'videos': [self.video1_path, self.video2_path, self.video3_path],
            'text': '<video> text1 <video> text2 <video> text3',
        }, {
            'videos': [self.video9_path, self.video7_path],
            'text': '<video> text3 <video> text2',
        }, {
            'videos': [self.video8_path, self.video7_path],
            'text': '<video> text6 <video> text2',
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator(consider_text=True)
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_5(self):

        ds_list = [{
            'videos': [self.video1_path, self.video2_path]
        }, {
            'videos': [self.video2_path, self.video1_path]
        }, {
            'videos': [self.video6_path, self.video7_path]
        }, {
            'videos': [self.video9_path, self.video9_path]
        }, {
            'videos': [self.video8_path, self.video8_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path, self.video2_path]
        }, {
            'videos': [self.video2_path, self.video1_path]
        }, {
            'videos': [self.video9_path, self.video9_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_no_video(self):

        ds_list = [{
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [],
            'text': '<video> text3'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text7'
        }]
        tgt_list = [{
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [],
            'text': '<video> text3'
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator()
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_no_video_consider_text(self):

        ds_list = [{
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [],
            'text': '<video> text3'
        }, {
            'videos': [self.video9_path],
            'text': '<video> text3'
        }]
        tgt_list = [{
            'videos': [],
            'text': '<video> text1'
        }, {
            'videos': [self.video2_path],
            'text': '<video> text2'
        }, {
            'videos': [self.video3_path],
            'text': '<video> text3'
        }, {
            'videos': [self.video7_path],
            'text': '<video> text5'
        }, {
            'videos': [],
            'text': '<video> text3'
        }]
        dataset = Dataset.from_list(ds_list)
        op = VideoDeduplicator(consider_text=True)
        self._run_video_deduplicator(dataset, tgt_list, op)

    def test_order_and_repeated_slots(self):
        a, b = self.video1_path, self.video2_path
        sequences = [[a], [a, a], [a, b], [b, a], [a, b, a], [a, a, b]]
        samples = [{"videos": paths} for paths in sequences]
        dataset = Dataset.from_list(samples + [samples[2]])
        self._run_video_deduplicator(dataset, samples, VideoDeduplicator())

    def test_bytes_with_repeated_placeholders(self):
        a, b = Path(self.video1_path).read_bytes(), Path(self.video2_path).read_bytes()
        samples = [{"videos": ["placeholder"] * 2, "video_bytes": data} for data in ([a, b], [a, a], [b, a])]
        op = VideoDeduplicator()
        dataset = Dataset.from_list(samples + [samples[0]]).map(op.compute_hash)
        kept, _ = op.process(dataset)
        self.assertEqual(kept["video_bytes"][:], [[a, b], [a, a], [b, a]])

    def test_consumed_context_video(self):
        video = load_video(self.video1_path)
        self.addCleanup(close_video, video)
        expected = hashlib.md5()
        for packet in video.demux():
            if packet.stream.type == "video":
                expected.update(bytes(packet))
        sample = {"videos": ["a"], Fields.context: {"a": video}}
        result = VideoDeduplicator().compute_hash(sample, context=True)
        self.assertEqual(result[HashKeys.videohash], expected.hexdigest())
        self.assertTrue(any(packet.size for packet in video.demux(video=0)))

    def test_failed_context_only_closes_new_video(self):
        borrowed, opened = Mock(), Mock()
        borrowed.demux.return_value = []
        opened.streams.video = []
        opened.demux.side_effect = ValueError("corrupt")
        sample = {"videos": ["a", "b"], Fields.context: {"a": borrowed}}
        with patch("data_juicer.ops.deduplicator.video_deduplicator.load_video", return_value=opened):
            with self.assertRaisesRegex(ValueError, "corrupt"):
                VideoDeduplicator().compute_hash(sample, context=True)
        self.assertEqual(sample[Fields.context], {"a": borrowed})
        borrowed.close.assert_not_called()
        opened.close.assert_called_once_with()

    def test_video_cleanup(self):
        op = VideoDeduplicator()
        for fail in (False, True):
            with self.subTest(fail=fail):
                video = Mock()
                video.streams.video = []
                video.demux.return_value = []
                if fail:
                    video.demux.side_effect = ValueError("corrupt")
                sample = {"videos": ["a", "a"]}
                with patch("data_juicer.ops.deduplicator.video_deduplicator.load_video", return_value=video) as load:
                    if fail:
                        with self.assertRaisesRegex(ValueError, "corrupt"):
                            op.compute_hash(sample)
                    else:
                        op.compute_hash(sample)
                load.assert_called_once_with("a")
                video.demux.assert_called_once_with()
                video.close.assert_called_once_with()


if __name__ == '__main__':
    unittest.main()
