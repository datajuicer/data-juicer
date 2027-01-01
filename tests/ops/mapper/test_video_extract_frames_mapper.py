import os
import os.path as osp
import re
import unittest
import tempfile
import shutil
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.video_extract_frames_mapper import \
    VideoExtractFramesMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.file_utils import dict_to_hash
from data_juicer.utils.mm_utils import SpecialTokens
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoExtractFramesMapperTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')
    vid2_path = os.path.join(data_path, 'video2.mp4')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    tmp_dir = tempfile.TemporaryDirectory().name

    def tearDown(self):
        super().tearDown()
        if osp.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

        default_frame_dir_prefix = self._get_default_frame_dir_prefix()
        if osp.exists(default_frame_dir_prefix):
            shutil.rmtree(osp.dirname(default_frame_dir_prefix))

    def _get_default_frame_dir_prefix(self):
        from data_juicer.ops.mapper.video_extract_frames_mapper import OP_NAME
        default_frame_dir_prefix = osp.abspath(osp.join(self.data_path, 
            f'{Fields.multimodal_data_output_dir}/{OP_NAME}/'))
        return default_frame_dir_prefix

    def _get_frames_list(self, filepath, frame_dir, frame_num):
        frames_dir = self._get_frames_dir(filepath, frame_dir)
        frames_list = [osp.join(frames_dir, f'frame_{i}.jpg') for i in range(frame_num)]
        return frames_list

    def _get_frames_dir(self, filepath, frame_dir, *, method='all_keyframes', frame_num=3, duration=0, backend='av'):
        return osp.join(frame_dir, dict_to_hash({
            'source_path': osp.realpath(filepath),
            'frame_sampling_method': method,
            'frame_num': frame_num,
            'duration': float(duration),
            'video_backend': backend,
        }))

    def _sort_files(self, file_list):
        return sorted(file_list, key=lambda x: int(re.search(r'(\d+)', x).group()))

    def test_all_frames_encodes_before_decoding_next_frame(self):
        def decode():
            yield np.zeros((4, 4, 3), dtype=np.uint8)
            self.assertEqual(save.call_count, 1)
            yield np.full((4, 4, 3), 255, dtype=np.uint8)

        video = Mock()
        video.extract_frames.side_effect = decode
        outputs = {}
        for fmt in ('bytes', 'path'):
            op = VideoExtractFramesMapper(frame_sampling_method='all_frames', output_format=fmt,
                                          frame_dir=self.tmp_dir)
            with patch.object(Image.Image, 'save', autospec=True, side_effect=Image.Image.save) as save:
                outputs[fmt] = op._process_video(video, self.vid1_path)
        self.assertEqual(len(outputs['path']), 2)
        self.assertEqual(len(outputs['bytes']), 2)
        for path, expected, value in zip(outputs['path'], outputs['bytes'], (0, 255)):
            with Image.open(path) as image:
                self.assertEqual(image.getpixel((0, 0)), (value,) * 3)
            with open(path, 'rb') as frame:
                self.assertEqual(frame.read(), expected)

    def test_all_frames_decode_failure_preserves_partial_cache(self):
        def decode():
            yield image
            yield image
            raise OSError('decode failed')

        image = np.zeros((4, 4, 3), dtype=np.uint8)
        op = VideoExtractFramesMapper(frame_sampling_method='all_frames', frame_dir=self.tmp_dir)
        directory = self._get_frames_dir(self.vid1_path, self.tmp_dir, method='all_frames')
        os.makedirs(directory)
        cached = osp.join(directory, 'frame_0.jpg')
        with open(cached, 'wb') as frame:
            frame.write(b'cached')
        video = Mock()
        video.extract_frames.return_value = decode()
        with self.assertRaisesRegex(OSError, 'decode failed'):
            op._process_video(video, self.vid1_path)
        self.assertEqual(os.listdir(directory), ['frame_0.jpg'])

        video.extract_frames.return_value = iter([image, image])
        paths = op._process_video(video, self.vid1_path)
        self.assertEqual(paths, [cached, osp.join(directory, 'frame_1.jpg')])
        self.assertTrue(osp.isfile(paths[1]))
        with open(cached, 'rb') as frame:
            self.assertEqual(frame.read(), b'cached')

        video.extract_frames.return_value = iter([image, image])
        with patch('tempfile.mkdtemp', side_effect=PermissionError('read-only cache')):
            self.assertEqual(op._process_video(video, self.vid1_path), paths)

    def test_all_frames_encode_failure_closes_decoder(self):
        def decode():
            try:
                for _ in range(2):
                    yield np.zeros((4, 4, 3), dtype=np.uint8)
            finally:
                closed()

        original_save = Image.Image.save

        def fail_on_second_frame(image, output, **kwargs):
            original_save(image, output, **kwargs)
            if save.call_count == 2:
                raise OSError('encode failed')

        for fmt in ('bytes', 'path'):
            closed = Mock()
            video = Mock()
            video.extract_frames.return_value = decode()
            op = VideoExtractFramesMapper(frame_sampling_method='all_frames', output_format=fmt,
                                          frame_dir=self.tmp_dir)
            with patch.object(Image.Image, 'save', autospec=True, side_effect=fail_on_second_frame) as save:
                with self.assertRaisesRegex(OSError, 'encode failed'):
                    op._process_video(video, self.vid1_path)
            closed.assert_called_once()
        directory = self._get_frames_dir(self.vid1_path, self.tmp_dir, method='all_frames')
        self.assertFalse(osp.exists(directory) and os.listdir(directory))

    def test_repeated_video_reference_reuses_frames_in_each_position(self):
        text = SpecialTokens.video + SpecialTokens.eoc + SpecialTokens.video
        for legacy in (False, True):
            with self.subTest(legacy=legacy):
                op = VideoExtractFramesMapper(output_format='bytes', legacy_split_by_text_token=legacy)
                sample = {'videos': [self.vid1_path, self.vid1_path], 'text': text}
                if legacy:
                    sample['videos'].append(self.vid2_path)
                with patch.object(op, '_process_video', wraps=op._process_video) as extract:
                    frames = op.process_single(sample)[MetaKeys.video_frames]

                self.assertTrue(frames[0])
                self.assertEqual(frames[0], frames[1])
                self.assertIsNot(frames[0], frames[1])
                self.assertEqual(frames[2:], [[]] if legacy else [])
                extract.assert_called_once()

    def test_same_named_videos_keep_their_own_frames(self):
        with tempfile.TemporaryDirectory() as root:
            first_source = osp.join(root, 'first', 'camera.mp4')
            second_source = osp.join(root, 'second', 'camera.mp4')
            for original, target in ((self.vid1_path, first_source), (self.vid2_path, second_source)):
                os.makedirs(osp.dirname(target))
                shutil.copyfile(original, target)

            sources = [first_source, second_source]
            extractor = VideoExtractFramesMapper(frame_dir=osp.join(root, 'frames'), legacy_split_by_text_token=False)
            bytes_extractor = VideoExtractFramesMapper(output_format='bytes', legacy_split_by_text_token=False)

            frame_paths = extractor.process_single({'videos': sources})[MetaKeys.video_frames]
            expected = bytes_extractor.process_single({'videos': sources})[MetaKeys.video_frames]
            self.assertNotEqual(expected[0][0], expected[1][0])
            self.assertNotEqual(osp.dirname(frame_paths[0][0]), osp.dirname(frame_paths[1][0]))
            for paths, frames in zip(frame_paths, expected):
                self.assertEqual(len(paths), len(frames))
                for path, frame in zip(paths, frames):
                    with open(path, 'rb') as saved_frame:
                        self.assertEqual(saved_frame.read(), frame)

            reversed_paths = extractor.process_single({'videos': sources[::-1]})[MetaKeys.video_frames]
            self.assertEqual(reversed_paths, frame_paths[::-1])

    def test_frame_cache_separates_sampling_settings(self):
        sample = {'videos': [self.vid1_path]}
        with tempfile.TemporaryDirectory() as frame_dir:
            options = {
                'frame_dir': frame_dir,
                'frame_sampling_method': 'uniform',
                'legacy_split_by_text_token': False,
            }
            two_frames = VideoExtractFramesMapper(frame_num=2, **options)
            three_frames = VideoExtractFramesMapper(frame_num=3, **options)
            uncached = VideoExtractFramesMapper(frame_num=3, output_format='bytes', **options)
            two_paths = two_frames.process_single(sample.copy())[MetaKeys.video_frames][0]
            three_paths = three_frames.process_single(sample.copy())[MetaKeys.video_frames][0]
            expected = uncached.process_single(sample.copy())[MetaKeys.video_frames][0]

            with open(three_paths[1], 'rb') as frame:
                self.assertTrue(frame.read() == expected[1], 'The middle frame must use the new sampling settings')
            self.assertEqual(len(three_paths), 3)
            self.assertNotEqual(osp.dirname(two_paths[0]), osp.dirname(three_paths[0]))
            self.assertEqual(three_frames.process_single(sample.copy())[MetaKeys.video_frames][0], three_paths)

    def test_duration(self):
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

        frame_num = 2
        frame_dir=os.path.join(self.tmp_dir, 'test1')
        vid1_frame_dir =  self._get_frames_dir(self.vid1_path, frame_dir, method='uniform', frame_num=frame_num)
        vid2_frame_dir =  self._get_frames_dir(self.vid2_path, frame_dir, method='uniform', frame_num=frame_num)
        vid3_frame_dir =  self._get_frames_dir(self.vid3_path, frame_dir, method='uniform', frame_num=frame_num)

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format="path",
            duration=0,
            frame_dir=frame_dir,
            batch_size=2,
            num_proc=1,
            video_backend='av')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[frame_num], [frame_num], [frame_num]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])

    def test_uniform_sampling(self):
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
        frame_num = 3
        frame_dir = os.path.join(self.tmp_dir, 'test1')
        vid1_frame_dir =  self._get_frames_dir(self.vid1_path, frame_dir, method='uniform', frame_num=frame_num, duration=10)
        vid2_frame_dir =  self._get_frames_dir(self.vid2_path, frame_dir, method='uniform', frame_num=frame_num, duration=10)
        vid3_frame_dir =  self._get_frames_dir(self.vid3_path, frame_dir, method='uniform', frame_num=frame_num, duration=10)

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            duration=10,
            frame_dir=frame_dir,
            batch_size=2,
            num_proc=1,
            video_backend='av')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[3], [6], [12]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])

    def test_all_keyframes_sampling(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}' + \
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]
        frame_dir=os.path.join(self.tmp_dir, 'test2')
        vid1_frame_dir =  self._get_frames_dir(self.vid1_path, frame_dir, duration=5)
        vid2_frame_dir =  self._get_frames_dir(self.vid2_path, frame_dir, duration=5)
        vid3_frame_dir =  self._get_frames_dir(self.vid3_path, frame_dir, duration=5)

        op = VideoExtractFramesMapper(
            frame_sampling_method='all_keyframes',
            frame_dir=frame_dir,
            duration=5,
            batch_size=2,
            num_proc=2,
            video_backend='av')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[4], [5, 13], [13]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir, vid3_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])

    def test_bytes_format(self):
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。旁边还有两只灰色猫咪和一只拉着灰狼的猫咪。',
            'videos': [self.vid1_path]
        }, {
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子，拿着一个东西，拍打自己的胃部。{SpecialTokens.eoc}' + \
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'text':
            f'{SpecialTokens.video} 两个长头发的女子正坐在一张圆桌前讲话互动。 {SpecialTokens.eoc}',
            'videos': [self.vid3_path]
        }]

        frame_key = 'frames_bytes'
        op = VideoExtractFramesMapper(
            frame_sampling_method='all_keyframes',
            frame_key=frame_key,
            output_format='bytes',
            duration=5,
            batch_size=2,
            num_proc=2,
            video_backend='av')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[4], [5, 13], [13]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    len(res_list[sample_i][frame_key][video_idx]),
                    tgt_frames_num[sample_i][video_idx]
                    )
                self.assertTrue(isinstance(res_list[sample_i][frame_key][video_idx][0], bytes))
    
    @unittest.skip('The default frame dir is not supported as it may contaminate the data. The frame dir must be specified')
    def test_default_frame_dir(self):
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

        frame_num = 2
        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            duration=5,
            batch_size=2,
            num_proc=1,
            video_backend='av'
            )

        vid1_frame_dir =  op._get_default_frame_dir(self.vid1_path)
        vid2_frame_dir =  op._get_default_frame_dir(self.vid2_path)
        vid3_frame_dir =  op._get_default_frame_dir(self.vid3_path)

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        frame_dir_prefix = self._get_default_frame_dir_prefix()
        self.assertIn(frame_dir_prefix, osp.abspath(vid1_frame_dir))
        self.assertIn(frame_dir_prefix, osp.abspath(vid2_frame_dir))
        self.assertIn(frame_dir_prefix, osp.abspath(vid3_frame_dir))

        tgt_frames_num = [[3], [6], [12]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])

    def test_legacy_split_by_text_token_false(self):
        ds_list = [{
            'text': '',
            'videos': [self.vid1_path]
        }, {
            'text': '',
            'videos': [self.vid2_path, self.vid3_path]
        }, {
            'text': '',
            'videos': [self.vid3_path]
        }]

        frame_key = 'frames'
        op = VideoExtractFramesMapper(
            frame_sampling_method='all_keyframes',
            frame_key=frame_key,
            output_format='bytes',
            batch_size=2,
            num_proc=2,
            video_backend='ffmpeg',
            legacy_split_by_text_token=False)

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()
        tgt_frames_num = [[3], [3, 6], [6]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    len(res_list[sample_i][frame_key][video_idx]),
                    tgt_frames_num[sample_i][video_idx]
                    )
                self.assertTrue(isinstance(res_list[sample_i][frame_key][video_idx][0], bytes))


    # ----------------------------------------------------------------
    # FFmpeg backend: uniform sampling tests
    # ----------------------------------------------------------------

    def test_ffmpeg_uniform_no_duration_path(self):
        """FFmpeg uniform sampling without duration, output as path."""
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

        frame_num = 2
        frame_dir = os.path.join(self.tmp_dir, 'test_ffmpeg_uniform_no_dur')
        vid1_frame_dir = self._get_frames_dir(self.vid1_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')
        vid2_frame_dir = self._get_frames_dir(self.vid2_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')
        vid3_frame_dir = self._get_frames_dir(self.vid3_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='path',
            duration=0,
            frame_dir=frame_dir,
            batch_size=2,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[frame_num], [frame_num], [frame_num]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])
                # verify frame files actually exist
                for frame_path in res_list[sample_i][MetaKeys.video_frames][video_idx]:
                    self.assertTrue(osp.exists(frame_path))

    def test_ffmpeg_uniform_with_duration_path(self):
        """FFmpeg uniform sampling with duration segmentation, output as path.
        Should produce same frame counts as the av backend test_uniform_sampling.
        """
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

        frame_num = 3
        frame_dir = os.path.join(self.tmp_dir, 'test_ffmpeg_uniform_dur')
        vid1_frame_dir = self._get_frames_dir(self.vid1_path, frame_dir, method='uniform', frame_num=frame_num, duration=10, backend='ffmpeg')
        vid2_frame_dir = self._get_frames_dir(self.vid2_path, frame_dir, method='uniform', frame_num=frame_num, duration=10, backend='ffmpeg')
        vid3_frame_dir = self._get_frames_dir(self.vid3_path, frame_dir, method='uniform', frame_num=frame_num, duration=10, backend='ffmpeg')

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            duration=10,
            frame_dir=frame_dir,
            batch_size=2,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        # Same expected counts as AV backend:
        # video1 (11.75s): 1 full segment [0,10) -> 3 frames
        # video2 (23.17s): 2 full segments [0,10),[10,20) -> 6 frames
        # video3 (49.58s): 4 full segments [0,10),[10,20),[20,30),[30,40) -> 12 frames
        tgt_frames_num = [[3], [6], [12]]
        tgt_frames_dir = [[vid1_frame_dir], [vid2_frame_dir], [vid3_frame_dir]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    res_list[sample_i][MetaKeys.video_frames][video_idx],
                    [osp.join(
                        tgt_frames_dir[sample_i][video_idx],
                        f'frame_{f_i}.jpg') for f_i in range(tgt_frames_num[sample_i][video_idx])
                    ])

    def test_ffmpeg_uniform_bytes_format(self):
        """FFmpeg uniform sampling with bytes output format."""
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

        frame_num = 3
        frame_field = 'frames_bytes'
        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='bytes',
            duration=0,
            frame_field=frame_field,
            batch_size=2,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    len(res_list[sample_i][frame_field][video_idx]),
                    frame_num)
                self.assertTrue(
                    isinstance(res_list[sample_i][frame_field][video_idx][0], bytes))

    def test_ffmpeg_uniform_bytes_with_duration(self):
        """FFmpeg uniform sampling with duration segmentation, bytes output."""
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

        frame_num = 3
        frame_field = 'frames_bytes'
        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='bytes',
            duration=10,
            frame_field=frame_field,
            batch_size=2,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        tgt_frames_num = [[3], [6], [12]]
        for sample_i in range(len(res_list)):
            num_videos = len(ds_list[sample_i]['videos'])
            for video_idx in range(num_videos):
                self.assertEqual(
                    len(res_list[sample_i][frame_field][video_idx]),
                    tgt_frames_num[sample_i][video_idx])
                self.assertTrue(
                    isinstance(res_list[sample_i][frame_field][video_idx][0], bytes))

    def test_ffmpeg_uniform_single_frame(self):
        """FFmpeg uniform sampling with frame_num=1 extracts middle frame."""
        ds_list = [{
            'text': f'{SpecialTokens.video} 白色的小羊站在一旁讲话。',
            'videos': [self.vid1_path]
        }]

        frame_num = 1
        frame_dir = os.path.join(self.tmp_dir, 'test_ffmpeg_single')
        vid1_frame_dir = self._get_frames_dir(self.vid1_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='path',
            duration=0,
            frame_dir=frame_dir,
            batch_size=1,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        self.assertEqual(
            res_list[0][MetaKeys.video_frames][0],
            [osp.join(vid1_frame_dir, 'frame_0.jpg')])
        self.assertTrue(osp.exists(res_list[0][MetaKeys.video_frames][0][0]))

    def test_ffmpeg_uniform_multi_video_per_sample(self):
        """FFmpeg uniform sampling with multiple videos in a single sample."""
        ds_list = [{
            'text':
            f'{SpecialTokens.video} 身穿白色上衣的男子。{SpecialTokens.eoc}' +
            f'{SpecialTokens.video} 两个长头发的女子。{SpecialTokens.eoc}',
            'videos': [self.vid2_path, self.vid3_path]
        }]

        frame_num = 4
        frame_dir = os.path.join(self.tmp_dir, 'test_ffmpeg_multi')
        vid2_frame_dir = self._get_frames_dir(self.vid2_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')
        vid3_frame_dir = self._get_frames_dir(self.vid3_path, frame_dir, method='uniform', frame_num=frame_num, backend='ffmpeg')

        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='path',
            duration=0,
            frame_dir=frame_dir,
            batch_size=1,
            num_proc=1,
            video_backend='ffmpeg')

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        self.assertEqual(len(res_list[0][MetaKeys.video_frames]), 2)
        self.assertEqual(
            res_list[0][MetaKeys.video_frames][0],
            [osp.join(vid2_frame_dir, f'frame_{i}.jpg') for i in range(frame_num)])
        self.assertEqual(
            res_list[0][MetaKeys.video_frames][1],
            [osp.join(vid3_frame_dir, f'frame_{i}.jpg') for i in range(frame_num)])

    def test_ffmpeg_uniform_legacy_split_false(self):
        """FFmpeg uniform sampling with legacy_split_by_text_token=False."""
        ds_list = [{
            'text': '',
            'videos': [self.vid1_path]
        }, {
            'text': '',
            'videos': [self.vid2_path, self.vid3_path]
        }]

        frame_num = 3
        frame_field = 'frames'
        op = VideoExtractFramesMapper(
            frame_sampling_method='uniform',
            frame_num=frame_num,
            output_format='bytes',
            duration=0,
            frame_field=frame_field,
            batch_size=2,
            num_proc=1,
            video_backend='ffmpeg',
            legacy_split_by_text_token=False)

        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        res_list = dataset.to_list()

        # Each video should have exactly frame_num frames
        self.assertEqual(len(res_list[0][frame_field][0]), frame_num)
        self.assertEqual(len(res_list[1][frame_field][0]), frame_num)
        self.assertEqual(len(res_list[1][frame_field][1]), frame_num)
        self.assertTrue(isinstance(res_list[0][frame_field][0][0], bytes))

    def test_ffmpeg_uniform_frame_count_matches_av(self):
        """Verify that ffmpeg uniform sampling produces the same frame count
        as the av backend for both with and without duration."""
        ds_list = [{
            'text': f'{SpecialTokens.video} test',
            'videos': [self.vid3_path]
        }]

        for frame_num in [1, 2, 3, 5]:
            for duration in [0, 5, 10, 15]:
                frame_field_av = f'frames_av_{frame_num}_{duration}'
                frame_field_ff = f'frames_ff_{frame_num}_{duration}'

                op_av = VideoExtractFramesMapper(
                    frame_sampling_method='uniform',
                    frame_num=frame_num,
                    output_format='bytes',
                    duration=duration,
                    frame_field=frame_field_av,
                    batch_size=1,
                    num_proc=1,
                    video_backend='av')

                op_ff = VideoExtractFramesMapper(
                    frame_sampling_method='uniform',
                    frame_num=frame_num,
                    output_format='bytes',
                    duration=duration,
                    frame_field=frame_field_ff,
                    batch_size=1,
                    num_proc=1,
                    video_backend='ffmpeg')

                dataset_av = Dataset.from_list(ds_list)
                dataset_av = op_av.run(dataset_av)
                res_av = dataset_av.to_list()

                dataset_ff = Dataset.from_list(ds_list)
                dataset_ff = op_ff.run(dataset_ff)
                res_ff = dataset_ff.to_list()

                av_count = len(res_av[0][frame_field_av][0])
                ff_count = len(res_ff[0][frame_field_ff][0])
                self.assertEqual(
                    av_count, ff_count,
                    f'Frame count mismatch for frame_num={frame_num}, '
                    f'duration={duration}: av={av_count}, ffmpeg={ff_count}')

    def test_mixed_video_batch(self):
        op = VideoExtractFramesMapper(
            frame_sampling_method="uniform",
            frame_num=1,
            output_format="bytes",
            frame_field="frames",
            legacy_split_by_text_token=False,
        )
        batch = {"text": ["before", "video", "after"], "videos": [[], [self.vid1_path], None]}
        result = op.process_batched(batch)
        self.assertEqual(result["text"], ["before", "video", "after"])
        before, video, after = result["frames"]
        self.assertEqual(before, [])
        self.assertEqual(after, [])
        self.assertIsInstance(video[0][0], bytes)
        self.assertEqual(op.process_single({"text": "only"}), {"text": "only", "frames": []})


if __name__ == '__main__':
    unittest.main()
