import os
import unittest
import numpy as np
import av
import io
from typing import Iterator

from PIL import ImageFilter
from PIL.Image import Image
from data_juicer.utils.lazy_loader import LazyLoader
cv2 = LazyLoader('cv2', 'opencv-contrib-python')

from data_juicer.utils.mm_utils import (
    remove_special_tokens, remove_non_special_tokens, load_data_with_context,
    load_image, load_video, load_audio, Fields, load_images, load_audios,
    load_videos, load_image_byte, load_images_byte, image_path_to_base64,
    image_byte_to_base64, pil_to_opencv, get_file_size, iou,
    calculate_resized_dimensions, get_video_duration, process_each_frame,
    get_decoded_frames_from_video, cut_video_by_seconds,
    extract_key_frames_by_seconds, extract_key_frames, get_key_frame_seconds,
    extract_video_frames_uniformly_by_seconds, extract_video_frames_uniformly,
    extract_audio_from_video, size_to_bytes, insert_texts_after_placeholders,
    timecode_string_to_seconds, parse_string_to_roi, image_to_bytes,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
import shutil
import subprocess
from itertools import islice
from unittest.mock import patch
import psutil

class MMTest(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()
        data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                 '..',
                                 'ops',
                                 'data')
        self.img_path = os.path.join(data_path, 'img1.png')
        self.vid_path = os.path.join(data_path, 'video1.mp4')
        self.aud_path = os.path.join(data_path, 'audio1.wav')
        self.temp_output_path = 'tmp/test_mm_utils/'
        os.makedirs(self.temp_output_path, exist_ok=True)

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            os.system(f'rm -rf {self.temp_output_path}')
        super().tearDown()

    def test_special_tokens(self):
        self.assertEqual(
            remove_special_tokens(
                '<__dj__image> <|__dj__eoc|> <|image|> <|eoc|> normal text'),
            '<|image|> <|eoc|> normal text')
        self.assertEqual(
            remove_non_special_tokens(
                '<__dj__image> <|__dj__eoc|> <|image|> <|eoc|> normal text'),
            '<__dj__image><|__dj__eoc|>')

    def test_load_data_with_context(self):
        # image, context off
        img_smple = {'images': [self.img_path]}
        res_img_sample, data = load_data_with_context(img_smple, False, [self.img_path], load_image)
        self.assertEqual(res_img_sample, img_smple)
        self.assertIsInstance(data[self.img_path], Image)

        # audio, context on, no context
        aud_smple = {'audios': [self.aud_path], Fields.context: {}}
        res_aud_smple, data = load_data_with_context(aud_smple, True, [self.aud_path], load_audio)
        self.assertIn(Fields.context, res_aud_smple)
        self.assertIn(self.aud_path, res_aud_smple[Fields.context])
        self.assertIsInstance(res_aud_smple[Fields.context][self.aud_path][0], np.ndarray)
        self.assertIsInstance(res_aud_smple[Fields.context][self.aud_path][1], int)
        self.assertIsInstance(data[self.aud_path], tuple)

        # video, context on, already in context
        vid_smple = {'videos': [self.vid_path], Fields.context: {self.vid_path: load_video(self.vid_path)}}
        res_vid_smple, data = load_data_with_context(vid_smple, True, [self.vid_path], load_video)
        self.assertEqual(res_vid_smple, vid_smple)
        self.assertIsInstance(data[self.vid_path], av.container.Container)

    def test_load_multiple_data(self):
        # images
        imgs = load_images([self.img_path, self.img_path])
        self.assertEqual(len(imgs), 2)
        for img in imgs:
            self.assertIsInstance(img, Image)

        # image bytes
        imgs = load_images_byte([self.img_path, self.img_path])
        self.assertEqual(len(imgs), 2)
        for img in imgs:
            self.assertIsInstance(img, bytes)

        # audios
        auds = load_audios([self.aud_path, self.aud_path])
        self.assertEqual(len(auds), 2)
        for aud in auds:
            self.assertIsInstance(aud[0], np.ndarray)
            self.assertIsInstance(aud[1], int)

        # videos
        vids = load_videos([self.vid_path, self.vid_path])
        self.assertEqual(len(vids), 2)
        for vid in vids:
            self.assertIsInstance(vid, av.container.Container)

        with self.assertRaises(FileNotFoundError):
            vid = load_video('invalid_path')

    def test_img_to_base64(self):
        self.assertIsInstance(image_path_to_base64(self.img_path), str)
        self.assertIsInstance(image_byte_to_base64(load_image_byte(self.img_path)), str)

    def test_image_to_bytes(self):
        pil_img = load_image(self.img_path)
        np.testing.assert_array_equal(np.array(load_image(image_to_bytes(pil_img))), np.array(pil_img))
        # also for modes JPEG cannot store, e.g. the RGBA output of image_remove_background_mapper
        rgba_img = pil_img.convert('RGBA')
        self.assertEqual(load_image(image_to_bytes(rgba_img)).size, rgba_img.size)

    def test_load_image_bytes_applies_exif_orientation(self):
        # a photo stored sideways with an EXIF tag that tells viewers to turn it upright
        from PIL import Image as PILImage
        exif = PILImage.Exif()
        exif[0x0112] = 6  # Orientation: rotate 90 degrees clockwise to display
        buf = io.BytesIO()
        load_image(self.img_path).resize((300, 200)).transpose(PILImage.Transpose.ROTATE_90).save(
            buf, format='JPEG', exif=exif)
        photo_path = os.path.join(self.temp_output_path, 'rotated.jpg')
        with open(photo_path, 'wb') as f:
            f.write(buf.getvalue())

        from_path = load_image(photo_path)
        from_bytes = load_image(buf.getvalue())
        self.assertEqual(from_path.size, (300, 200))
        self.assertEqual(from_bytes.size, (300, 200))
        np.testing.assert_array_equal(np.array(from_bytes), np.array(from_path))

    def test_pil_to_opencv(self):
        pil_img = load_image(self.img_path)
        opencv_img = pil_to_opencv(pil_img)
        self.assertIsInstance(opencv_img, np.ndarray)
        self.assertTrue((opencv_img == cv2.imread(self.img_path)).all())

        # test other mode
        pil_img = load_image(self.img_path)
        pil_img = pil_img.convert('LAB')
        opencv_img = pil_to_opencv(pil_img)
        self.assertIsInstance(opencv_img, np.ndarray)

    def test_get_file_size(self):
        self.assertIsInstance(get_file_size(self.img_path), int)

    def test_iou(self):
        test_data = [
            ((0, 0, 1, 1), (2, 2, 3, 3), 0),  # no overlap
            ((0, 0, 1, 1), (1, 1, 2, 2), 0),  # overlap on a point
            ((0, 0, 1, 1), (0, 1, 1, 2), 0),  # overlap on a border
            ((0, 0, 2, 2), (1, 1, 3, 3), 1.0/7.0),  # normal overlap
            ((0, 0, 3, 3), (1, 1, 2, 2), 1.0/9.0),  # contained
            ((0, 0, 1, 1), (0, 0, 1, 1), 1.0),  # same

            ((0, 0, 0, 0), (0, 0, 0, 0), 0),  # union is 0
            ((1, 1, 1, 1), (0, 0, 2, 2), 0),  # one of the box is a point
        ]
        for box1, box2, iou_gt in test_data:
            self.assertEqual(iou_gt, iou(box1, box2))

    def test_calculate_resized_dimensions(self):
        test_data = [
            ((224, 224), (336, 336), None, 1, (336, 336)),  # x1.5
            ((224, 224), None, None, 1, (224, 224)),  # no target size
            ((224, 336), 560, None, 1, (560, 840)),  # target short length
            ((224, 336), 560, 720, 1, (480, 720)),  # max_length
            ((224, 336), 560, None, 30, (540, 840)),  # divisible
        ]
        for ori_size, tgt_size, max_len, divisible, res_size in test_data:
            self.assertEqual(res_size, calculate_resized_dimensions(
                ori_size, tgt_size, max_len, divisible))

    def test_get_video_duration(self):
        # video path
        duration = get_video_duration(self.vid_path)
        self.assertIsInstance(duration, float)
        # video container
        vid = load_video(self.vid_path)
        container_duration = get_video_duration(vid)
        self.assertIsInstance(container_duration, float)
        self.assertEqual(duration, container_duration)

        # invalid input video
        with self.assertRaises(ValueError):
            get_video_duration(42)

    def test_get_decoded_frames_from_video(self):
        # video path
        iter = get_decoded_frames_from_video(self.vid_path)
        self.assertIsInstance(iter, Iterator)
        # video container
        vid = load_video(self.vid_path)
        container_iter = get_decoded_frames_from_video(vid)
        self.assertIsInstance(container_iter, Iterator)

    def test_cut_video_by_seconds(self):
        input_path = self.vid_path  # about 11.75 seconds
        output_path = os.path.join(self.temp_output_path, 'cut_res.mp4')
        # cut the video from 3 seconds to 5 seconds
        self.assertTrue(cut_video_by_seconds(input_path, output_path, 3, 5))
        self.assertAlmostEqual(get_video_duration(output_path), 2, delta=0.1)
        # cut the video from 3 seconds to 5 seconds with container
        container = load_video(input_path)
        self.assertTrue(cut_video_by_seconds(container, output_path, 3, 5))
        self.assertAlmostEqual(get_video_duration(output_path), 2, delta=0.1)
        # cut the video from 3 seconds to 5 seconds and return a container
        ret = cut_video_by_seconds(input_path, None, start_seconds=3, end_seconds=5)
        self.assertIsInstance(ret, io.BytesIO)
        self.assertAlmostEqual(get_video_duration(av.open(ret)), 2, delta=0.1)
        # different starts and ends
        self.assertTrue(cut_video_by_seconds(input_path, output_path, 0, 12))
        self.assertAlmostEqual(get_video_duration(output_path), 11.75, delta=0.1)
        self.assertTrue(cut_video_by_seconds(input_path, output_path, -1, 3))
        self.assertAlmostEqual(get_video_duration(output_path), 3, delta=0.1)
        self.assertTrue(cut_video_by_seconds(input_path, output_path, 10, 15))
        self.assertAlmostEqual(get_video_duration(output_path), 1.75, delta=0.1)
        self.assertTrue(cut_video_by_seconds(input_path, output_path, 10))
        self.assertAlmostEqual(get_video_duration(output_path), 1.75, delta=0.1)
        self.assertTrue(cut_video_by_seconds(input_path, output_path, 0))
        self.assertAlmostEqual(get_video_duration(output_path), get_video_duration(input_path))

    def test_process_each_frame(self):
        input_path = self.vid_path  # about 11.75 seconds
        output_path = os.path.join(self.temp_output_path, 'process_res.mp4')
        self.assertEqual(process_each_frame(input_path, output_path, lambda x: x), input_path)
        container = load_video(input_path)
        self.assertEqual(process_each_frame(container, output_path, lambda x: x), input_path)
        # the unused output video is removed
        self.assertFalse(os.path.exists(output_path))
        # tiny change
        def change_frame(frame: av.VideoFrame):
            img = frame.to_image()
            img = img.filter(ImageFilter.BLUR)
            return av.VideoFrame.from_image(img)
        self.assertEqual(process_each_frame(input_path, output_path, change_frame), output_path)
        # the audio is copied to the output video
        with av.open(input_path) as src, av.open(output_path) as res:
            self.assertEqual(len(res.streams.audio), 1)
            src_audio = [p for p in src.demux(src.streams.audio[0]) if p.dts is not None]
            res_audio = [p for p in res.demux(res.streams.audio[0]) if p.dts is not None]
            self.assertEqual(len(res_audio), len(src_audio))
            self.assertAlmostEqual(get_video_duration(res), get_video_duration(src), delta=0.1)

    def test_extract_key_frames(self):
        input_path = self.vid_path  # 11.75s
        key_frames_1 = extract_key_frames_by_seconds(input_path)
        self.assertIsInstance(key_frames_1, list)
        container = load_video(input_path)
        key_frames_2 = extract_key_frames_by_seconds(container, 3)
        self.assertIsInstance(key_frames_2, list)

        key_frames_3 = extract_key_frames(input_path)
        self.assertIsInstance(key_frames_3, list)

        # invalid input video
        with self.assertRaises(ValueError):
            extract_key_frames_by_seconds(42)
        with self.assertRaises(ValueError):
            extract_key_frames(42)

    def test_get_key_frame_seconds(self):
        input_path = self.vid_path  # 11.75s
        self.assertIsInstance(get_key_frame_seconds(input_path), list)

    def test_extract_frames_uniformly(self):
        input_path = self.vid_path  # 11.75s, 282 frames
        frames_1 = extract_video_frames_uniformly_by_seconds(input_path, 3, 1)
        self.assertEqual(len(frames_1), 33)  # floor(11.75 / 1) * 3

        container = load_video(input_path)
        frames_2 = extract_video_frames_uniformly_by_seconds(container, 5, 4)
        self.assertEqual(len(frames_2), 10)  # ceil(11.75 / 4) * 5

        frames_3 = extract_video_frames_uniformly(input_path, 1)
        self.assertEqual(len(frames_3), 1)
        frames_3 = extract_video_frames_uniformly(input_path, 7)
        self.assertEqual(len(frames_3), 7)
        frames_4 = extract_video_frames_uniformly(input_path, 300)
        self.assertEqual(len(frames_4), 282)

        with self.assertRaises(ValueError):
            extract_video_frames_uniformly_by_seconds(42, 3, 1)
        with self.assertRaises(ValueError):
            extract_video_frames_uniformly(42, 7)

    def test_extract_audio_from_video(self):
        input_path = self.vid_path
        output_path = os.path.join(self.temp_output_path, 'extracted_audio.mp3')
        data, sampling_rates, valid_stream_indexes = extract_audio_from_video(input_path, output_path)
        self.assertIsInstance(data, list)
        self.assertIsInstance(sampling_rates, list)
        self.assertIsInstance(valid_stream_indexes, list)
        self.assertEqual(len(data), len(sampling_rates))
        self.assertEqual(len(data), len(valid_stream_indexes))

        # set stream_indexes
        container = load_video(input_path)
        data, sampling_rates, valid_stream_indexes = extract_audio_from_video(container, output_path, stream_indexes=0)
        self.assertIsInstance(data, list)
        self.assertIsInstance(sampling_rates, list)
        self.assertIsInstance(valid_stream_indexes, list)
        self.assertEqual(len(data), len(sampling_rates))
        self.assertEqual(len(data), len(valid_stream_indexes))

        data, sampling_rates, valid_stream_indexes = extract_audio_from_video(input_path, output_path, stream_indexes=[0])
        self.assertIsInstance(data, list)
        self.assertIsInstance(sampling_rates, list)
        self.assertIsInstance(valid_stream_indexes, list)
        self.assertEqual(len(data), len(sampling_rates))
        self.assertEqual(len(data), len(valid_stream_indexes))

        # unsupported audio type
        with self.assertRaises(ValueError):
            extract_audio_from_video(42, output_path)
        with self.assertRaises(ValueError):
            extract_audio_from_video(input_path, output_path.replace('.mp3', '.wav'))

    def test_size_to_bytes(self):
        test_data = [
            ('1kb', 1024),
            ('5mib', 5 * 1024 * 1024),
            ('10GB', 10 * 1024 * 1024 * 1024),
            ('100TiB', 100 * 1024 * 1024 * 1024 * 1024),
            ('1024 PB', 1024 * 1024 * 1024 * 1024 * 1024 * 1024),
            ('3 eib', 3 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024),
            ('2 zb', 2 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024),
            ('9 YiB', 9 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024 * 1024),
            ('15', 15),
            ('1.5GB', 1536 * 1024 * 1024),
            ('0.5 MiB', 512 * 1024),
            ('.25kb', 256),
            ('2.5', 2),
        ]
        for size, expected_bytes in test_data:
            self.assertEqual(size_to_bytes(size), expected_bytes)

        with self.assertRaises(ValueError):
            size_to_bytes('mb')

        with self.assertRaises(ValueError):
            size_to_bytes('2 k')

        with self.assertRaises(ValueError):
            size_to_bytes('. GB')

        with self.assertRaises(ValueError):
            size_to_bytes('1.2.3GB')

    def test_insert_texts_after_placeholders(self):
        test_data = [
            ('ab<ph>cde', ['<ph>'], ['f'], ' ', 'ab<ph> f cde'),
            ('ab<ph1>cd<ph2>e', ['<ph1>', '<ph2>'], ['f', 'g'], '', 'ab<ph1>fcd<ph2>ge'),
        ]
        for string, phs, new_txts, delimiter, tgt_res in test_data:
            self.assertEqual(insert_texts_after_placeholders(string, phs, new_txts, delimiter), tgt_res)

        with self.assertRaises(ValueError):
            insert_texts_after_placeholders('test', ['<ph1>', '<ph2>'], ['only 1 text'])
        with self.assertRaises(ValueError):
            insert_texts_after_placeholders('no place holders', ['<ph1>', '<ph2>'], ['f', 'g'])

    def test_insert_texts_after_repeated_placeholders(self):
        # the captioning mappers pass [SpecialTokens.image] * img_count: the
        # i-th text belongs right after the i-th occurrence of the token
        test_data = [
            ('<ph><ph>', ['<ph>', '<ph>'], ['f', 'g'], ' ', '<ph> f <ph> g '),
            ('a<ph>b<ph>c<ph>', ['<ph>'] * 3, ['f', 'g', 'h'], '', 'a<ph>fb<ph>gc<ph>h'),
            # placeholders listed out of string order still find their own spot
            ('a<ph2>b<ph1>c', ['<ph1>', '<ph2>'], ['f', 'g'], '', 'a<ph2>gb<ph1>fc'),
            ('<a>x<b>y<a>', ['<b>', '<a>', '<a>'], ['1', '2', '3'], '', '<a>2x<b>1y<a>3'),
        ]
        for string, phs, new_txts, delimiter, tgt_res in test_data:
            self.assertEqual(insert_texts_after_placeholders(string, phs, new_txts, delimiter), tgt_res)

        with self.assertRaises(ValueError):
            # more texts than occurrences of the placeholder
            insert_texts_after_placeholders('<ph>', ['<ph>', '<ph>'], ['f', 'g'])

    def test_timecode_string_to_seconds(self):
        test_data = [
            ('23:59:59.123', 86399.123),
            ('23:59:59.123456', 86399.123456),
        ]
        for timecode, tgt_res in test_data:
            self.assertEqual(timecode_string_to_seconds(timecode), tgt_res)

        with self.assertRaises(ValueError):
            # missing milliseconds
            timecode_string_to_seconds('23:59:59')
        with self.assertRaises(ValueError):
            timecode_string_to_seconds('invalid timecode')

    def test_parse_string_to_roi(self):
        test_data = [
            ('3,30,5,50', 'pixel', (3, 30, 5, 50)),
            ('(0.1, 0, 1.3, 1)', 'ratio', (0.1, 0, 1, 1)),
            ('[22,    0,13,   1]', 'pixel', (22, 0, 13, 1)),
            ('[0.1, 0, 1.3, 1]', 'invalid_type', None),
            ('invalid roi string [0.1, 0, 1.3, 1]', 'pixel', None),
            ('', 'ratio', None),
        ]
        for roi_string, roi_type, tgt_res in test_data:
            self.assertEqual(parse_string_to_roi(roi_string, roi_type), tgt_res)

        # float pixels is invalid
        with self.assertRaises(ValueError):
            parse_string_to_roi('[0.1, 0, 1.3, 1]', 'pixel')

    def test_uniform_windows_use_source_frames(self):
        with av.open(self.vid_path) as container:
            source = list(islice(container.decode(video=0), 49))
            with patch("data_juicer.utils.mm_utils.cut_video_by_seconds", side_effect=AssertionError):
                frames = extract_video_frames_uniformly_by_seconds(container, 3, 1)
                middle = extract_video_frames_uniformly_by_seconds(container, 1, 1)
                pairs = extract_video_frames_uniformly_by_seconds(container, 2, 1)
                short = extract_video_frames_uniformly_by_seconds(container, 5, 0.125)
                self.assertEqual(extract_video_frames_uniformly_by_seconds(container, 3, 12), [])
            # Each 24 fps interval includes both endpoints, giving a 25-frame clip.
            for frame, index in zip(frames[:6], [0, 13, 24, 24, 37, 48]):
                self.assertEqual(frame.pts, source[index].pts)
                np.testing.assert_array_equal(frame.to_ndarray(), source[index].to_ndarray())
            self.assertEqual([f.pts for f in middle], [f.pts for f in frames[1::3]])
            self.assertEqual([f.pts for f in pairs], [f.pts for i, f in enumerate(frames) if i % 3 != 1])
            self.assertEqual(len(short), 93 * 4)
            container.seek(0)

    def test_video_path_descriptors(self):
        path = os.path.realpath(os.path.join(self.temp_output_path, "input.mp4"))
        shutil.copyfile(self.vid_path, path)
        # Keep references alive so garbage collection cannot hide a missing close.
        opened = []

        def track_open(*args, **kwargs):
            container = load_video(*args, **kwargs)
            opened.append(container)
            return container

        with patch("data_juicer.utils.mm_utils.load_video", side_effect=track_open):
            for _ in range(3):
                get_video_duration(path)
                extract_key_frames_by_seconds(path, 12)
                extract_key_frames(path)
                extract_video_frames_uniformly(path, 1)
                extract_video_frames_uniformly_by_seconds(path, 1, 10)
                extract_audio_from_video(path)
                with self.assertRaises(ValueError):
                    extract_audio_from_video(path, "invalid.wav")
                self.assertNotIn(path, [file.path for file in psutil.Process().open_files()])

    def test_extract_audio_multiple_streams(self):
        path = os.path.join(self.temp_output_path, "two_tracks.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                self.vid_path,
                "-t",
                "1",
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
                "-map",
                "0:a:0",
                "-c",
                "copy",
                path,
            ],
            check=True,
        )
        for indexes in (None, [0, 1]):
            with self.subTest(indexes=indexes):
                data, rates, valid = extract_audio_from_video(path, stream_indexes=indexes)
                self.assertEqual(valid, [0, 1])
                self.assertEqual(rates, [44100, 44100])
                self.assertGreater(data[0].size, 0)
                np.testing.assert_array_equal(data[0], data[1])

    def test_extract_audio_empty(self):
        silent = os.path.join(os.path.dirname(self.vid_path), "video3-no-audio.mp4")
        self.assertEqual(extract_audio_from_video(silent), ([], [], []))
        with av.open(self.vid_path) as container:
            for start, end in [(0, 0), (20, 21)]:
                data, rates, valid = extract_audio_from_video(container, start_seconds=start, end_seconds=end)
                self.assertEqual(valid, [0])
                self.assertEqual(rates, [44100])
                self.assertEqual(data[0].shape, (0,))
                self.assertEqual(data[0].dtype, np.float32)
            container.seek(0)

    def test_audio_window_excludes_frame_at_end(self):
        # AAC frames span 1024 samples. At 16 kHz only 8 s is aligned,
        # while at 32 kHz both 4 s and 8 s are frame boundaries.
        for rate in (16000, 32000):
            with self.subTest(rate=rate):
                path = os.path.join(self.temp_output_path, f"boundary-{rate}.mp4")
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error", "-i", self.vid_path, "-t", "9",
                        "-c:v", "copy", "-c:a", "aac", "-ar", str(rate), "-y", path,
                    ],
                    check=True,
                )
                with av.open(path) as container:
                    starts = [frame.time for frame in container.decode(audio=0)]
                self.assertIn(8.0, starts)
                if rate == 32000:
                    self.assertIn(4.0, starts)

                whole, _, _ = extract_audio_from_video(path, end_seconds=8)
                first, _, _ = extract_audio_from_video(path, end_seconds=4)
                second, _, _ = extract_audio_from_video(path, start_seconds=4, end_seconds=8)
                self.assertEqual(whole[0].size, 8 * rate)
                np.testing.assert_array_equal(np.concatenate([first[0], second[0]]), whole[0])

    def test_audio_zero_end_vs_end_of_stream(self):
        with av.open(self.vid_path) as container:
            samples = sum(frame.samples for frame in container.decode(audio=0))
        self.assertGreater(samples, 0)
        for end, expected in [(0, 0), (None, samples)]:
            with self.subTest(end=end):
                data, _, _ = extract_audio_from_video(self.vid_path, start_seconds=0, end_seconds=end)
                self.assertEqual(data[0].size, expected)

    def test_audio_window_with_delayed_track(self):
        for extension in ("mp4", "mkv"):
            with self.subTest(extension=extension):
                path = os.path.join(self.temp_output_path, f"delayed.{extension}")
                subprocess.run(
                    [
                        "ffmpeg", "-v", "error",
                        "-f", "lavfi", "-i", "color=s=64x64:r=10:d=6",
                        "-itsoffset", "1.5",
                        "-f", "lavfi", "-i", "anoisesrc=seed=42:sample_rate=48000:duration=4.5",
                        "-c:v", "libx264", "-c:a", "aac", "-y", path,
                    ],
                    check=True,
                )
                with av.open(path) as container:
                    audio = container.streams.audio[0]
                    self.assertEqual(container.start_time, 0)
                    # AAC priming can move the first packet back by one frame.
                    self.assertAlmostEqual(float(audio.start_time * audio.time_base), 1.5, delta=0.03)
                    expected = np.concatenate(
                        [frame.to_ndarray()[0] for frame in container.decode(audio) if 3 <= frame.time < 4]
                    )

                data, _, _ = extract_audio_from_video(path, start_seconds=3, end_seconds=4)
                np.testing.assert_array_equal(data[0], expected)

    def test_nonzero_start_time_uniform_and_audio_sampling(self):
        offset_path = os.path.join(self.temp_output_path, "offset.mp4")
        zero_path = os.path.join(self.temp_output_path, "zero.mp4")
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=320x180:r=12:d=5",
                "-f",
                "lavfi",
                "-i",
                "sine=frequency=440:sample_rate=44100:duration=5",
                "-c:v",
                "libx264",
                "-bf",
                "3",
                "-g",
                "12",
                "-c:a",
                "aac",
                "-output_ts_offset",
                "7",
                "-y",
                offset_path,
            ],
            check=True,
        )
        subprocess.run(
            ["ffmpeg", "-v", "error", "-i", offset_path, "-c", "copy", "-y", zero_path],
            check=True,
        )

        win_zero = extract_video_frames_uniformly_by_seconds(zero_path, 3, 1)
        win_off = extract_video_frames_uniformly_by_seconds(offset_path, 3, 1)
        self.assertEqual(len(win_zero), 12)
        self.assertEqual(len(win_off), 12)
        for f0, f1 in zip(win_zero, win_off):
            np.testing.assert_array_equal(f0.to_ndarray(format="rgb24"), f1.to_ndarray(format="rgb24"))

        whole_zero = extract_video_frames_uniformly(zero_path, 3)
        whole_off = extract_video_frames_uniformly(offset_path, 3)
        self.assertEqual(len(whole_zero), 3)
        self.assertEqual(len(whole_off), 3)
        self.assertEqual(len({f.pts for f in whole_off}), 3)
        for f0, f1 in zip(whole_zero, whole_off):
            np.testing.assert_array_equal(f0.to_ndarray(format="rgb24"), f1.to_ndarray(format="rgb24"))

        aud_zero, _, _ = extract_audio_from_video(zero_path, start_seconds=1, end_seconds=2)
        aud_off, _, _ = extract_audio_from_video(offset_path, start_seconds=1, end_seconds=2)
        self.assertGreater(aud_off[0].size, 0)
        np.testing.assert_array_equal(aud_zero[0], aud_off[0])


if __name__ == '__main__':
    unittest.main()
