# flake8: noqa: E501

import os
import shutil
import tempfile
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.base_op import Fields
from data_juicer.ops.mapper.video_split_by_duration_mapper import \
    VideoSplitByDurationMapper
from data_juicer.utils.file_utils import add_suffix_to_filename
from data_juicer.utils.mm_utils import SpecialTokens, load_file_byte
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoSplitByDurationMapperTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')
    vid2_path = os.path.join(data_path, 'video2.mp4')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    tmp_dir = tempfile.TemporaryDirectory().name

    def tearDown(self):
        super().tearDown()
        if os.path.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

    def _get_res_list(self, dataset, source_list):
        res_list = []
        origin_paths = [self.vid1_path, self.vid2_path, self.vid3_path]
        idx = 0
        for sample in dataset.to_list():
            output_paths = sample['videos']

            # for keep_original_sample=True
            if set(output_paths) <= set(origin_paths):
                res_list.append({
                    'text': sample['text'],
                    'videos': sample['videos']
                })
                continue

            source = source_list[idx]
            idx += 1

            output_file_names = [
                os.path.splitext(os.path.basename(p))[0] for p in output_paths
            ]
            split_frames_nums = []
            for origin_path in source['videos']:
                origin_file_name = os.path.splitext(
                    os.path.basename(origin_path))[0]
                cnt = 0
                for output_file_name in output_file_names:
                    if origin_file_name in output_file_name:
                        cnt += 1
                split_frames_nums.append(cnt)

            res_list.append({
                'text': sample['text'],
                'split_frames_num': split_frames_nums
            })

        return res_list

    def _run_video_split_by_duration_mapper(self,
                                            op,
                                            source_list,
                                            target_list,
                                            num_proc=1):
        dataset = Dataset.from_list(source_list)
        dataset = dataset.map(op.process, num_proc=num_proc)
        res_list = self._get_res_list(dataset, source_list)
        self.assertEqual(res_list, target_list)

    def test(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': [2]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': [3]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [5]
        }]
        op = VideoSplitByDurationMapper(split_duration=10,
                                        keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_split_videos_without_text_column(self):
        dataset = Dataset.from_list([{'videos': []}, {'videos': [self.vid1_path]}])
        with tempfile.TemporaryDirectory() as save_dir:
            op = VideoSplitByDurationMapper(
                split_duration=6,
                save_dir=save_dir, save_field='clips', legacy_split_by_text_token=False,
                keep_original_sample=False, batch_size=1, num_proc=1, skip_op_error=False,
            )
            [result] = op.run(dataset).to_list()
            self.assertNotIn('text', result)
            self.assertEqual(result['videos'], [self.vid1_path])
            self.assertTrue(result['clips'])
            self.assertTrue(all(os.path.isfile(path) for path in result['clips']))

    def test_keep_original_sample_preserves_save_field(self):
        dataset = Dataset.from_list([
            {'text': 'no video', 'videos': []},
            {'text': SpecialTokens.video, 'videos': [self.vid1_path]},
        ])
        for batch_size in (1, 2):
            with self.subTest(batch_size=batch_size):
                with tempfile.TemporaryDirectory() as output_dir:
                    op = VideoSplitByDurationMapper(
                        split_duration=6, save_dir=output_dir, save_field='clips',
                        keep_original_sample=True, batch_size=batch_size, num_proc=1, skip_op_error=False,
                    )
                    missing, original, generated = op.run(dataset).to_list()

                    self.assertIsNone(missing['clips'])
                    self.assertIsNone(original['clips'])
                    self.assertEqual(original['videos'], [self.vid1_path])
                    self.assertEqual(generated['videos'], [self.vid1_path])
                    self.assertEqual(len(generated['clips']), 2)
                    self.assertTrue(all(os.path.isfile(clip) for clip in generated['clips']))

    def test_keep_ori_sample(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': [2]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': [3]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [5]
        }]
        op = VideoSplitByDurationMapper()
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_multi_process(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': [2]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': [3]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [5]
        }]
        op = VideoSplitByDurationMapper(keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op,
                                                 ds_list,
                                                 tgt_list,
                                                 num_proc=2)

    def test_multi_chunk(self):
        ds_list = [{
            'text':
            f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。',
            'videos': [self.vid1_path, self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'text':
            f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid1_path, self.vid3_path]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': [2, 3]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [3, 5]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [2, 5]
        }]
        op = VideoSplitByDurationMapper(keep_original_sample=False, ffmpeg_extra_args='-movflags frag_keyframe+empty_moov')
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def _split_decimal_tail(self, minimum, overlap=0, split=0.2, count=3, origin=0, rate=10):
        from fractions import Fraction

        import av
        import numpy as np

        source_dir = tempfile.TemporaryDirectory()
        self.addCleanup(source_dir.cleanup)
        source = os.path.join(source_dir.name, "source.mkv" if rate == 10 else "source.mp4")
        with av.open(source, "w") as container:
            stream = container.add_stream("ffv1" if rate == 10 else "mpeg4", rate=rate)
            stream.width = stream.height = 16
            stream.thread_count = 1
            stream.pix_fmt = "yuv420p"
            for i in range(count):
                frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), (i * 20) % 256, dtype=np.uint8), format="rgb24")
                frame.pts = origin + i
                frame.time_base = Fraction(1, rate)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())

        op = VideoSplitByDurationMapper(
            split_duration=split,
            overlap_duration=overlap,
            min_last_split_duration=minimum,
            video_backend="av",
            keep_original_sample=False,
            save_dir=source_dir.name,
            save_field="clips",
            num_proc=1,
            skip_op_error=False,
        )
        dataset = Dataset.from_list([{"text": SpecialTokens.video, "videos": [source]}])
        [result] = op.run(dataset).to_list()
        self.assertEqual(result[Fields.source_file], [source] * len(result["clips"]))
        self.assertEqual(result["text"].count(SpecialTokens.video), len(result["clips"]))
        return result["clips"]

    def test_decimal_tail_frame_rate_duration(self):
        import av

        for rate, window in [(30, 8), (24, 4)]:
            with self.subTest(rate=rate):
                clips = self._split_decimal_tail(
                    window / rate, split=window / rate, count=window * 2, origin=3, rate=rate
                )
                self.assertEqual(len(clips), 2)
                with av.open(clips[-1]) as container:
                    container.streams.video[0].thread_count = 1
                    self.assertEqual(len(list(container.decode(video=0))), window)

    def test_decimal_tail_equal_to_minimum(self):
        import av

        clips = self._split_decimal_tail(0.1)
        self.assertEqual(len(clips), 2)
        with av.open(clips[-1]) as container:
            container.streams.video[0].thread_count = 1
            [last] = container.decode(video=0)
            self.assertAlmostEqual(last.to_ndarray(format="rgb24").mean(), 40, delta=2)

    def test_decimal_tail_equal_to_minimum_with_overlap(self):
        self.assertEqual(len(self._split_decimal_tail(0.2, overlap=0.1)), 2)

    def test_decimal_tail_below_minimum(self):
        self.assertEqual(len(self._split_decimal_tail(0.100001)), 1)

    def test_decimal_tail_with_nonzero_stream_start(self):
        import av
        import numpy as np

        clips = self._split_decimal_tail(0.6, overlap=0.4, split=0.6, count=8, origin=4)
        self.assertEqual(len(clips), 2)
        with av.open(clips[-1]) as container:
            container.streams.video[0].thread_count = 1
            values = [frame.to_ndarray(format="rgb24").mean() for frame in container.decode(video=0)]
        np.testing.assert_allclose(values, [40, 60, 80, 100, 120, 140], atol=2)

    def test_decimal_tail_with_nonzero_stream_start_below_minimum(self):
        clips = self._split_decimal_tail(0.600001, overlap=0.4, split=0.6, count=8, origin=4)
        self.assertEqual(len(clips), 1)

    def test_min_last_split_duration(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': [1]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': [3]
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': [5]
        }]
        op = VideoSplitByDurationMapper(split_duration=10,
                                        min_last_split_duration=3,
                                        keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_output_format_bytes(self, save_field=None):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': 2
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': 3
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': 5
        }]
        op = VideoSplitByDurationMapper(
            split_duration=10,
            keep_original_sample=False,
            output_format="bytes",
            save_field=save_field,
            save_dir=self.tmp_dir,
            legacy_split_by_text_token=True)

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1)
        res_list = dataset.to_list()

        save_field = save_field or "videos"
        for i in range(len(ds_list)):
            res = res_list[i]
            tgt = tgt_list[i]
            self.assertEqual(res['text'], tgt['text'])
            self.assertEqual(len(res[Fields.source_file]), tgt['split_frames_num'])
            for clip_path in res[Fields.source_file]:
                self.assertTrue(os.path.exists(clip_path))
            self.assertEqual(len(res[save_field]), tgt['split_frames_num'])
            self.assertTrue(all(isinstance(v, bytes) for v in res[save_field]))

    def test_output_format_bytes_save_field(self):
        self.test_output_format_bytes(save_field="clips")

    def test_input_video_bytes(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [load_file_byte(self.vid1_path)]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'videos': [load_file_byte(self.vid2_path)]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [load_file_byte(self.vid3_path)]
        }]
        tgt_list = [{
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。{SpecialTokens.eoc}',
            'split_frames_num': 2
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}',
            'split_frames_num': 3
        }, {
            'text':
            f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'split_frames_num': 5
        }]

        save_field = "clips"
        op = VideoSplitByDurationMapper(
            split_duration=10,
            keep_original_sample=False,
            output_format="bytes",
            save_field=save_field,
            save_dir=self.tmp_dir,
            legacy_split_by_text_token=True,
            video_backend="ffmpeg")

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1)
        res_list = dataset.to_list()

        for i in range(len(ds_list)):
            res = res_list[i]
            tgt = tgt_list[i]
            self.assertEqual(res['text'], tgt['text'])
            self.assertEqual(len(res[Fields.source_file]), tgt['split_frames_num'])
            for clip_path in res[Fields.source_file]:
                self.assertTrue(os.path.exists(clip_path))
            self.assertEqual(len(res[save_field]), tgt['split_frames_num'])
            self.assertTrue(all(isinstance(v, bytes) for v in res[save_field]))


    def test_short_video_bytes_output_preserves_original_data(self):
        original = load_file_byte(self.vid1_path)
        for backend in ('av', 'ffmpeg'):
            for legacy in (False, True):
                op = VideoSplitByDurationMapper(
                    split_duration=20,
                    min_last_split_duration=15,
                    keep_original_sample=False,
                    output_format='bytes',
                    legacy_split_by_text_token=legacy,
                    video_backend=backend,
                )
                for source in (self.vid1_path, original):
                    with self.subTest(backend=backend, legacy=legacy, input_type=type(source)):
                        result = op.process({'text': [SpecialTokens.video], 'videos': [[source]]})
                        self.assertEqual(len(result['videos'][0]), 1)
                        self.assertTrue(result['videos'][0][0] == original)
                        expected_sources = [self.vid1_path] if isinstance(source, str) else []
                        self.assertEqual(result[Fields.source_file], [expected_sources])
                        if legacy:
                            self.assertEqual(result['text'], [SpecialTokens.video + SpecialTokens.eoc])

    def test_short_byte_video_path_output_is_readable(self):
        with tempfile.TemporaryDirectory() as root:
            output_dir = os.path.join(root, 'clips')
            op = VideoSplitByDurationMapper(
                split_duration=20,
                min_last_split_duration=15,
                keep_original_sample=False,
                save_dir=output_dir,
                legacy_split_by_text_token=False,
            )
            result = op.process({'text': ['clip'], 'videos': [[load_file_byte(self.vid1_path)]]})
            [clip_path] = result['videos'][0]
            self.assertEqual(os.path.dirname(clip_path), output_dir)
            self.assertEqual(result[Fields.source_file], [[clip_path]])
            from data_juicer.utils.video_utils import create_video_reader

            reader = create_video_reader(clip_path, backend='ffmpeg')
            try:
                self.assertAlmostEqual(reader.metadata.duration, 11.76, delta=0.15)
            finally:
                reader.close()

    # ─── overlap_duration tests ───────────────────────────────────

    def test_overlap_basic(self):
        """split=10, overlap=5 → step=5.
        video1(11.76s): [0-10],[5-11.76] → 2 clips
        video2(23.17s): [0-10],[5-15],[10-20],[15-23.17] → 4 clips
        video3(49.58s): 9 clips
        """
        ds_list = [{
            'text': f'{SpecialTokens.video} vid1.',
            'videos': [self.vid1_path]
        }, {
            'text': f'{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text': f'{SpecialTokens.video} vid3.{SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text': f'{SpecialTokens.video}{SpecialTokens.video} vid1.{SpecialTokens.eoc}',
            'split_frames_num': [2]
        }, {
            'text': f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'split_frames_num': [4]
        }, {
            'text': f'{"".join([SpecialTokens.video] * 9)} vid3.{SpecialTokens.eoc}',
            'split_frames_num': [9]
        }]
        op = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_overlap_more_clips_than_no_overlap(self):
        """Overlap produces more clips than no-overlap for the same video.
        video2(23.17s):
          no-overlap split=10: [0-10],[10-20],[20-23.17] → 3 clips
          overlap=5  split=10: [0-10],[5-15],[10-20],[15-23.17] → 4 clips
        """
        ds_list = [{
            'text': f'{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }]
        op_no_overlap = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=0,
            keep_original_sample=False)
        op_overlap = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            keep_original_sample=False)

        dataset_no = Dataset.from_list(ds_list)
        dataset_no = dataset_no.map(op_no_overlap.process, num_proc=1)
        no_clips = len(dataset_no.to_list()[0]['videos'])

        dataset_ov = Dataset.from_list(ds_list)
        dataset_ov = dataset_ov.map(op_overlap.process, num_proc=1)
        ov_clips = len(dataset_ov.to_list()[0]['videos'])

        self.assertEqual(no_clips, 3)
        self.assertEqual(ov_clips, 4)
        self.assertGreater(ov_clips, no_clips)

    def test_overlap_short_video_no_split(self):
        """Video shorter than split_duration → return original, overlap irrelevant.
        video1(11.76s) with split=20, overlap=5: no split.
        """
        ds_list = [{
            'text': f'{SpecialTokens.video} vid1.',
            'videos': [self.vid1_path]
        }]
        op = VideoSplitByDurationMapper(
            split_duration=20,
            overlap_duration=5,
            keep_original_sample=False)
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1)
        res = dataset.to_list()[0]
        # Original path returned as-is
        self.assertEqual(res['videos'], [self.vid1_path])

    def test_overlap_with_min_last_split_duration(self):
        """split=10, overlap=5, min_last=10 → drop short last segments.
        video1(11.76s): [0-10], then start=5 remaining=6.76<10 → 1 clip
        video2(23.17s): [0-10],[5-15],[10-20], then start=15 remaining=8.17<10 → 3 clips
        video3(49.58s): 8 clips, then start=40 remaining=9.58<10 → 8 clips
        """
        ds_list = [{
            'text': f'{SpecialTokens.video} vid1.',
            'videos': [self.vid1_path]
        }, {
            'text': f'{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }, {
            'text': f'{SpecialTokens.video} vid3.{SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        tgt_list = [{
            'text': f'{SpecialTokens.video} vid1.{SpecialTokens.eoc}',
            'split_frames_num': [1]
        }, {
            'text': f'{SpecialTokens.video}{SpecialTokens.video}{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'split_frames_num': [3]
        }, {
            'text': f'{"".join([SpecialTokens.video] * 8)} vid3.{SpecialTokens.eoc}',
            'split_frames_num': [8]
        }]
        op = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            min_last_split_duration=10,
            keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_overlap_bytes_output(self):
        """Overlap with bytes output format."""
        ds_list = [{
            'text': f'{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }]
        save_field = "clips"
        op = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            keep_original_sample=False,
            output_format="bytes",
            save_field=save_field,
            save_dir=self.tmp_dir,
            legacy_split_by_text_token=True)

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1)
        res = dataset.to_list()[0]

        # video2(23.17s), split=10, overlap=5 → 4 clips
        self.assertEqual(len(res[save_field]), 4)
        self.assertTrue(all(isinstance(v, bytes) for v in res[save_field]))
        self.assertEqual(len(res[Fields.source_file]), 4)

    def test_overlap_non_legacy_save_field(self):
        """Overlap with non-legacy mode (save_field, no text token update)."""
        ds_list = [{
            'text': '',
            'videos': [self.vid3_path]
        }]
        save_field = "clips"
        op = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            keep_original_sample=False,
            save_field=save_field,
            save_dir=self.tmp_dir,
            legacy_split_by_text_token=False)

        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=1)
        res = dataset.to_list()[0]

        # video3(49.58s), split=10, overlap=5 → 9 clips
        self.assertEqual(len(res[save_field]), 9)
        # Original videos field untouched
        self.assertEqual(res['videos'], [self.vid3_path])

    def test_overlap_zero_same_as_default(self):
        """overlap_duration=0 produces identical results to the default."""
        ds_list = [{
            'text': f'{SpecialTokens.video} vid2.{SpecialTokens.eoc}',
            'videos': [self.vid2_path]
        }]
        op_default = VideoSplitByDurationMapper(
            split_duration=10,
            keep_original_sample=False)
        op_zero = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=0,
            keep_original_sample=False)

        dataset_d = Dataset.from_list(ds_list)
        dataset_d = dataset_d.map(op_default.process, num_proc=1)
        res_d = dataset_d.to_list()[0]

        dataset_z = Dataset.from_list(ds_list)
        dataset_z = dataset_z.map(op_zero.process, num_proc=1)
        res_z = dataset_z.to_list()[0]

        self.assertEqual(len(res_d['videos']), len(res_z['videos']))
        self.assertEqual(res_d['text'], res_z['text'])

    def test_overlap_validation_negative(self):
        """overlap_duration < 0 should raise AssertionError."""
        with self.assertRaises(AssertionError):
            VideoSplitByDurationMapper(split_duration=10, overlap_duration=-1)

    def test_overlap_validation_exceeds_split(self):
        """overlap_duration >= split_duration should raise AssertionError."""
        with self.assertRaises(AssertionError):
            VideoSplitByDurationMapper(split_duration=10, overlap_duration=10)
        with self.assertRaises(AssertionError):
            VideoSplitByDurationMapper(split_duration=10, overlap_duration=15)

    def test_overlap_multi_chunk(self):
        """Overlap with multi-video sample.
        video1(11.76s) split=10,overlap=5: 2 clips
        video3(49.58s) split=10,overlap=5: 9 clips
        """
        ds_list = [{
            'text': f'{SpecialTokens.video} v1.{SpecialTokens.eoc}{SpecialTokens.video} v3.{SpecialTokens.eoc}',
            'videos': [self.vid1_path, self.vid3_path]
        }]
        tgt_list = [{
            'text': f'{SpecialTokens.video}{SpecialTokens.video} v1.{SpecialTokens.eoc}{"".join([SpecialTokens.video] * 9)} v3.{SpecialTokens.eoc}',
            'split_frames_num': [2, 9]
        }]
        op = VideoSplitByDurationMapper(
            split_duration=10,
            overlap_duration=5,
            keep_original_sample=False)
        self._run_video_split_by_duration_mapper(op, ds_list, tgt_list)

    def test_batch_without_videos(self):
        # with keep_original_sample=False a sample without videos yields no
        # sample, also when no sample of the batch has a video
        op = VideoSplitByDurationMapper(keep_original_sample=False, save_dir=self.tmp_dir)
        samples = {'text': ['no video', 'no video either'], 'videos': [[], []]}
        self.assertEqual(op.process_batched(samples), {'text': [], 'videos': []})

        ds = Dataset.from_dict({
            'text': ['no video', f'{SpecialTokens.video} one video'],
            'videos': [[], [self.vid1_path]],
        })
        res = ds.map(op.process, batched=True, batch_size=1)
        self.assertEqual(len(res), 1)
        self.assertTrue(res[0]['videos'])


if __name__ == '__main__':
    unittest.main()
