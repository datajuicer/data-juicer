import os
import shutil
import tempfile
import unittest
import numpy as np
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from data_juicer.utils.video_utils import (
    Clip,
    AVReader,
    FFmpegReader,
    DecordReader,
    Frames,
    VideoMetadata,
    VideoReader,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def is_valid_mp4_ffprobe(file_path):
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")

    cmd = ['ffprobe', '-v', 'error', '-select_streams', 'v:0',
           '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', file_path]
    output = subprocess.run(cmd, stdout=subprocess.PIPE,
                          stderr=subprocess.PIPE, timeout=10)
    
    if output.returncode != 0:
        return False
    if not output.stdout.decode().strip():
        return False
    return True


class TestVideoReader(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()
        data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                 '..',
                                 'ops',
                                 'data')
        self.vid_path1 = os.path.join(data_path, 'video1.mp4')
        self.temp_output_path = tempfile.mkdtemp(prefix="dj_test_video_utils_")

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            shutil.rmtree(self.temp_output_path)

        super().tearDown()

    def get_backends(self):
        """Get backends"""
        return {
            'av': AVReader,
            'ffmpeg': FFmpegReader,
            'decord': DecordReader
        }
    
    def test_metadata_consistency(self):
        """Test metadata consistency"""
        test_video_path = self.vid_path1
        backends = self.get_backends()
        
        for name, cls in backends.items():
            self.assertTrue(cls.is_available())

        metadata_results = {}
        readers = {}
        try:
            for name, cls in backends.items():
                reader = cls(test_video_path)
                readers[name] = reader
                metadata = reader.get_metadata()
                metadata_results[name] = metadata
        
            self.assertEqual(len(metadata_results), len(backends))            
            metadata_list = list(metadata_results.values())

            for metadata in metadata_list:
                self.assertEqual(metadata.height, 360)
                self.assertEqual(metadata.width, 640)
                self.assertEqual(metadata.fps, 24.0)
                self.assertEqual(metadata.num_frames, 282)
                self.assertEqual(metadata.duration, 11.75)
        finally:
            for reader in readers.values():
                reader.close()

    def test_av_metadata_uses_mkv_video_duration_even_with_longer_audio(self):
        import av

        from data_juicer.ops.mapper.video_extract_frames_mapper import VideoExtractFramesMapper

        extractor = VideoExtractFramesMapper(
            frame_sampling_method="all_frames", video_backend="av", output_format="bytes", legacy_split_by_text_token=False
        )
        for offset in (0, 5, 15):
            with self.subTest(offset=offset):
                path = Path(self.temp_output_path) / f"video-{offset}.mkv"
                with av.open(str(path), "w") as container:
                    video = container.add_stream("ffv1", rate=10)
                    video.width = video.height = 32
                    video.pix_fmt = "yuv420p"
                    video.codec_context.gop_size = 1
                    audio = container.add_stream("pcm_s16le", rate=8000)
                    audio.layout = "mono"
                    for i in range(10):
                        frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 20, dtype=np.uint8), format="rgb24")
                        frame.pts = i + offset
                        frame.time_base = Fraction(1, 10)
                        container.mux(video.encode(frame))
                    container.mux(video.encode())
                    audio_frame = av.AudioFrame.from_ndarray(
                        np.zeros((1, 16000), dtype=np.int16), format="s16", layout="mono"
                    )
                    audio_frame.sample_rate = 8000
                    container.mux(audio.encode(audio_frame))
                    container.mux(audio.encode())

                for source in (path, path.read_bytes()):
                    with AVReader(source) as reader:
                        self.assertIsNone(reader.video_stream.duration)
                        self.assertAlmostEqual(reader.container.duration / av.time_base, max(2.0, 1.0 + offset / 10))
                        self.assertAlmostEqual(reader.metadata.duration, 1.0)
                        self.assertEqual(len(extractor.extract_frames(reader)), 10)
                        frames = list(reader.extract_frames(0.2, 0.5))
                        self.assertEqual(len(frames), 3)
                        np.testing.assert_allclose([frame.mean() for frame in frames], [40, 60, 80], atol=2)
                        keyframes = reader.extract_keyframes(0.2, 0.5)
                        self.assertEqual(keyframes.indices, [2, 3, 4])
                        self.assertEqual(keyframes.pts_time, [0.2, 0.3, 0.4])

                output = str(Path(self.temp_output_path) / f"clip-{offset}.mkv")
                with AVReader(path) as reader:
                    clip = reader.extract_clip(0, None, output_path=output)
                self.assertEqual(clip.span, (0, None))
                with AVReader(output) as reader:
                    self.assertEqual(len(list(reader.extract_frames())), 10)

    def _write_keyframe_video(self, timestamps):
        import av

        path = Path(self.temp_output_path) / "keyframes.mkv"
        with av.open(str(path), "w") as container:
            stream = container.add_stream("ffv1", rate=10)
            stream.width = stream.height = 16
            stream.pix_fmt = "yuv420p"
            stream.codec_context.gop_size = 2
            for index, pts in enumerate(timestamps):
                pixels = np.full((16, 16, 3), 40 * index, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
                frame.pts = pts
                frame.time_base = Fraction(1, 10)
                container.mux(stream.encode(frame))
            container.mux(stream.encode())
        return path

    def test_av_keyframe_indices_at_constant_rate(self):
        with AVReader(self._write_keyframe_video(range(5))) as reader:
            keys = reader.extract_keyframes(0.1, 0.4)
            self.assertEqual(keys.indices, [2])
            self.assertEqual(keys.pts_time, [0.2])
            self.assertEqual(len(keys.frames), 1)
            with self.assertRaises(ValueError):
                reader.extract_keyframes(0.4, 0.1)

    def test_av_keyframe_indices_follow_decoded_order_across_gaps(self):
        with AVReader(self._write_keyframe_video([2, 3, 7, 8, 9])) as reader:
            decoded = list(reader.extract_frames())
            keys = reader.extract_keyframes()
            self.assertEqual(keys.pts_time, [0.0, 0.5, 0.7])
            self.assertEqual(keys.indices, [0, 2, 4])
            self.assertEqual(len(keys.frames), 3)
            for index, frame in zip(keys.indices, keys.frames):
                np.testing.assert_array_equal(frame, decoded[index])

            window = reader.extract_keyframes(0.5, 0.7, return_meta_only=True)
            self.assertEqual(window.frames, [])
            self.assertEqual(window.pts_time, [0.5])
            self.assertEqual(window.indices, [2])

    def test_av_metadata_uses_container_duration_only_for_single_stream(self):
        reader = AVReader.__new__(AVReader)
        reader.video_stream_index = 0
        reader.video_stream = SimpleNamespace(
            duration=None, time_base=Fraction(1, 1000), metadata={}, average_rate=None, width=32, height=32, frames=0
        )
        reader.container = SimpleNamespace(duration=1_500_000, streams=[reader.video_stream])

        metadata = reader.get_metadata()
        self.assertEqual(metadata.duration, 1.5)
        self.assertEqual(metadata.fps, 0.0)

        reader.container.streams.append(object())
        with self.assertRaisesRegex(ValueError, "Duration is unavailable for video stream 0"):
            reader.get_metadata()

    def _test_extract_frames(self, start_time, end_time, tgt_frames_num, 
                             extract_keyframes=False, check_np=True):
        test_video_path = self.vid_path1
        backends = self.get_backends()
        frame_results = {}
        indices_results = {}
        pts_time_results = {}
        readers = {}
        
        try:
            for name, cls in backends.items():
                reader = cls(test_video_path)
                readers[name] = reader
                if extract_keyframes:
                    frame_obj = reader.extract_keyframes(start_time, end_time)
                    frames = frame_obj.frames
                    indices = frame_obj.indices
                    pts_time = frame_obj.pts_time
                    indices_results[name] = indices
                    pts_time_results[name] = pts_time
                else:
                    frames = list(reader.extract_frames(start_time, end_time))
                frame_results[name] = frames

            backends_frames = list(frame_results.values())
            first_backend_frames = backends_frames[0]
            for cur_backend_frames in backends_frames:
                self.assertEqual(len(cur_backend_frames), tgt_frames_num)
                for i, frame in enumerate(cur_backend_frames):
                    self.assertEqual(frame.shape, (360, 640, 3))
                    self.assertTrue(isinstance(frame, np.ndarray))
                    if check_np:
                        np.testing.assert_array_equal(frame, first_backend_frames[i])
        finally:
            for reader in readers.values():
                reader.close()

        return indices_results, pts_time_results

    def test_extract_frames_full_video(self):
        self._test_extract_frames(0, None, 282, extract_keyframes=False, check_np=True)

    def test_extract_frames_time_range(self):
        self._test_extract_frames(1.0, 3.0, 48, extract_keyframes=False, check_np=True)

    def test_extract_keyframes(self):
        indices_results, pts_time_results = self._test_extract_frames(
            0, None, 3, extract_keyframes=True, check_np=True)
        
        backends = self.get_backends()
        for name, _ in backends.items():
            self.assertEqual(indices_results[name], [0, 144, 237])
            self.assertEqual(pts_time_results[name], [0.0, 6.0, 9.875])

    def test_extract_keyframes_time_range(self):
        indices_results, pts_time_results = self._test_extract_frames(
            0, 2.0, 1, extract_keyframes=True, check_np=False)

        backends = self.get_backends()
        for name, _ in backends.items():
            self.assertEqual(indices_results[name], [0])
            self.assertEqual(pts_time_results[name], [0.0])

    def test_extract_clip_numpy(self):
        test_video_path = self.vid_path1
        backends = self.get_backends()
        
        start_time, end_time = 1.0, 3.0
        clip_results = {}
        readers = {}
        
        try:
            for name, cls in backends.items():
                reader = cls(test_video_path)
                readers[name] = reader
                clip = reader.extract_clip(start_time, end_time)
                clip_results[name] = clip
                
                self.assertTrue(isinstance(clip, Clip))
                self.assertEqual(clip.encoded_data, None)
                self.assertEqual(clip.source_video, test_video_path)
                self.assertEqual(clip.span, (start_time, end_time))
                self.assertEqual(len(clip.frames), 48)
                np.testing.assert_array_equal(clip.frames, clip_results['av'].frames) 
        
        finally:
            for reader in readers.values():
                reader.close()

    def test_extract_clip_bytes(self):
        test_video_path = self.vid_path1
        backends = self.get_backends()
        
        start_time, end_time = 1.0, 3.0
        clip_results = {}
        readers = {}
        
        try:
            backends.pop('decord')
            for name, cls in backends.items():
                reader = cls(test_video_path)
                readers[name] = reader
                clip = reader.extract_clip(start_time, end_time, to_numpy=False)
                clip_results[name] = clip
                
                self.assertTrue(isinstance(clip, Clip))
                self.assertTrue(isinstance(clip.encoded_data, bytes))
                self.assertEqual(clip.source_video, test_video_path)
                self.assertEqual(clip.span, (start_time, end_time))
                self.assertEqual(clip.frames, None)
        finally:
            for reader in readers.values():
                reader.close()

    def test_extract_clip_output_path(self):
        test_video_path = self.vid_path1
        backends = self.get_backends()
        backends.pop('decord')
        
        start_time, end_time = 0, None
        clip_results = {}
        readers = {}

        output_clips_path = []
        try:
            for name, cls in backends.items():
                output_path = os.path.join(self.temp_output_path, f'{name}_out.mp4')
                output_clips_path.append(output_path)
                reader = cls(test_video_path)
                readers[name] = reader
                clip = reader.extract_clip(start_time, end_time, output_path=output_path)
                clip_results[name] = clip
                
                self.assertTrue(isinstance(clip, Clip))
                self.assertEqual(clip.encoded_data, None)
                self.assertEqual(clip.source_video, test_video_path)
                self.assertEqual(clip.span, (start_time, end_time))
                self.assertEqual(clip.frames, None)
                self.assertEqual(clip.path, output_path)
                self.assertTrue(os.path.exists(output_path))
                self.assertTrue(is_valid_mp4_ffprobe(output_path))
        finally:
            for reader in readers.values():
                reader.close()
        
        self.assertEqual(len(output_clips_path), 2)

        # check clip content
        check_backends = self.get_backends()
        check_readers = {}
        for clip_path in output_clips_path:
            try:
                for check_name, check_cls in check_backends.items():
                    check_reader = check_cls(clip_path)
                    check_readers[check_name] = check_reader
                    self.assertListEqual(check_reader.extract_keyframes().indices, [0, 144, 237])
                    self.assertEqual(len(list(check_reader.extract_frames())), 282)
            finally:
                for check_reader in check_readers.values():
                    check_reader.close()

    def test_context_manager(self):
        test_video_path = self.vid_path1
        start_time, end_time = 1.0, 3.0

        backends = self.get_backends()

        for name, cls in backends.items():
            with cls(test_video_path) as reader:
                metadata = reader.metadata
                extracted_frames = list(reader.extract_frames(start_time, end_time))
                all_frames = list(reader.extract_frames())
                clip_frames = reader.extract_clip(start_time, end_time).frames
                all_keyframes = reader.extract_keyframes()

                self.assertEqual(metadata.height, 360)
                self.assertEqual(metadata.width, 640)
                self.assertEqual(metadata.fps, 24.0)
                self.assertEqual(metadata.num_frames, 282)
                self.assertEqual(metadata.duration, 11.75)

                self.assertEqual(len(extracted_frames), 48)
                self.assertEqual(len(clip_frames), 48)
                np.testing.assert_array_equal(clip_frames, extracted_frames) 
                self.assertEqual(len(all_frames), 282)
                self.assertEqual(len(all_keyframes.frames), 3)

    def test_edge_cases(self):
        test_video_path = self.vid_path1
        backends = self.get_backends()

        for name, cls in backends.items():
            reader = cls(test_video_path)
            try:
                with self.assertRaises(ValueError) as cm:
                    list(reader.extract_frames(-1, 1))
                self.assertEqual(str(cm.exception), "start_time cannot be negative")
                
                with self.assertRaises(ValueError) as cm:
                    list(reader.extract_frames(3, 1))
                self.assertEqual(str(cm.exception), "end_time must be greater than start_time")
                
                metadata = reader.metadata
                video_duration = metadata.duration
                frames = list(reader.extract_frames(video_duration - 1, video_duration + 10))
                self.assertEqual(len(frames), 24)
                self.assertEqual(frames[0].shape, (360, 640, 3))
                
            finally:
                reader.close()

    def test_extract_keyframes_meta_only(self):
        """Test extract_keyframes with return_meta_only=True"""
        test_video_path = self.vid_path1
        backends = self.get_backends()

        for name, cls in backends.items():
            with cls(test_video_path) as reader:
                frames = reader.extract_keyframes(return_meta_only=True)
                self.assertEqual(frames.frames, [])
                self.assertEqual(frames.indices, [0, 144, 237])
                self.assertEqual(frames.pts_time, [0.0, 6.0, 9.875])


class TestVideoReaderBaseLogic(DataJuicerTestCaseBase):
    class TinyReader(VideoReader):
        def __init__(self):
            super().__init__("tiny")
            self.closed = False
            self.requests = []
            self.frames = [
                np.full((1, 1, 3), i, dtype=np.uint8)
                for i in range(5)
            ]

        def get_metadata(self):
            return VideoMetadata(height=1, width=1, fps=1.0, num_frames=5, duration=5.0)

        def extract_frames(self, start_time=0, end_time=None):
            self.requests.append((start_time, end_time))
            idx = min(int(start_time), len(self.frames) - 1)
            yield self.frames[idx]

        def extract_keyframes(self, start_time=0, end_time=None):
            return Frames(frames=[self.frames[0]], indices=[0], pts_time=[0.0])

        def extract_clip(self, start_time=0, end_time=None, output_path=None, to_numpy=True):
            return Clip(source_video=self.video_source, span=(start_time, end_time), frames=self.frames)

        def close(self):
            self.closed = True

        @classmethod
        def is_available(cls):
            return True

    def test_metadata_is_cached_and_context_manager_closes(self):
        reader = self.TinyReader()
        first = reader.metadata
        second = reader.metadata

        self.assertIs(first, second)
        with reader as active:
            self.assertIs(active, reader)
        self.assertTrue(reader.closed)

    def test_extract_frames_uniformly_uses_middle_or_even_spacing(self):
        reader = self.TinyReader()

        one = reader.extract_frames_uniformly(1)
        three = reader.extract_frames_uniformly(3)
        too_many = reader.extract_frames_uniformly(8)

        self.assertEqual([int(frame[0, 0, 0]) for frame in one], [2])
        self.assertEqual([int(frame[0, 0, 0]) for frame in three], [0, 2, 4])
        self.assertEqual(len(too_many), 5)

    def test_extract_frames_uniformly_by_seconds_skips_trailing_partial_segment(self):
        reader = self.TinyReader()

        frames = reader.extract_frames_uniformly_by_seconds(frame_num=2, duration=2.0)

        self.assertEqual([int(frame[0, 0, 0]) for frame in frames], [0, 2, 2, 4])

    def test_check_time_span_rejects_invalid_ranges(self):
        reader = self.TinyReader()

        with self.assertRaisesRegex(ValueError, "start_time cannot be negative"):
            reader.check_time_span(-0.1, 1)
        with self.assertRaisesRegex(ValueError, "end_time cannot be negative"):
            reader.check_time_span(0, 0)
        with self.assertRaisesRegex(ValueError, "end_time must be greater"):
            reader.check_time_span(2, 1)

    def test_ffmpeg_reader_reports_unavailable_when_binary_is_missing(self):
        if shutil.which("ffmpeg") is not None:
            self.skipTest("ffmpeg is installed")

        self.assertFalse(FFmpegReader.is_available())


if __name__ == '__main__':
    unittest.main()
