import os
import subprocess
import tempfile
import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.mapper.video_ffmpeg_wrapped_mapper import \
    VideoFFmpegWrappedMapper
from data_juicer.utils.mm_utils import close_video, load_video
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoFFmpegWrappedMapperTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')  # 640x360, 16:9
    vid2_path = os.path.join(data_path, 'video2.mp4')  # 480x640, 3:4
    vid3_path = os.path.join(data_path, 'video3.mp4')  # 362x640, 181:320

    def _run_op(self, ds_list, target_list, op, np=1):
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=np)

        def get_size(dataset):
            sizes = []
            res_list = dataset.to_list()
            for sample in res_list:
                sample_list = []
                for value in sample['videos']:
                    video = load_video(value)
                    width = video.streams.video[0].codec_context.width
                    height = video.streams.video[0].codec_context.height
                    sample_list.append((width, height))
                    close_video(video)
                sizes.append(sample_list)
            return sizes

        sizes = get_size(dataset)
        self.assertEqual(sizes, target_list)

    def test_regression_optional_audio(self):
        silent = os.path.join(self.data_path, 'video3-no-audio.mp4')
        with tempfile.TemporaryDirectory() as output_dir:
            op = VideoFFmpegWrappedMapper(filter_name='hflip', save_dir=output_dir, global_args=['-t', '0.2'])
            paths = op.process_single({'videos': [self.vid1_path, silent]})['videos']
            for path, expected in zip(paths, [1, 0]):
                video = load_video(path)
                try:
                    self.assertEqual(len(video.streams.audio), expected)
                    if expected:
                        self.assertGreater(next(video.decode(audio=0)).samples, 0)
                finally:
                    close_video(video)

    def test_filter_without_kwargs(self):
        with tempfile.TemporaryDirectory() as output_dir:
            mapper = VideoFFmpegWrappedMapper(filter_name='hflip', save_dir=output_dir)
            dataset = Dataset.from_list([{'videos': [self.vid1_path]}])
            output = dataset.map(mapper.process)[0]['videos'][0]
            self.assertNotEqual(output, self.vid1_path)
            decoded = subprocess.run(
                ['ffmpeg', '-v', 'error', '-xerror', '-i', output,
                 '-map', '0:v:0', '-frames:v', '1', '-f', 'rawvideo', 'pipe:1'],
                check=True, capture_output=True,
            )
            self.assertTrue(decoded.stdout)

    def test_resize(self):
        ds_list = [{
            'videos': [self.vid1_path, self.vid2_path, self.vid3_path]
        }]
        tgt_list = [[(400, 480), (400, 480), (400, 480)]]
        op = VideoFFmpegWrappedMapper('scale',
                                      filter_kwargs={
                                          'width': 400,
                                          'height': 480
                                      },
                                      capture_stderr=False)
        self._run_op(ds_list, tgt_list, op)

    def test_resize_parallel(self):
        ds_list = [{
            'videos': [self.vid1_path, self.vid2_path, self.vid3_path]
        }]
        tgt_list = [[(400, 480), (400, 480), (400, 480)]]
        op = VideoFFmpegWrappedMapper('scale',
                                      filter_kwargs={
                                          'width': 400,
                                          'height': 480
                                      },
                                      capture_stderr=False)
        self._run_op(ds_list, tgt_list, op, np=2)


if __name__ == '__main__':
    unittest.main()
