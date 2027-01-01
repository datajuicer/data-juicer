import os
import shutil
import struct
import unittest

import numpy as np
from PIL import Image

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.mapper.video_face_blur_mapper import VideoFaceBlurMapper
from data_juicer.utils.mm_utils import close_video, detect_faces, load_video
from data_juicer.utils.model_utils import get_model
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TURN_CLOCKWISE = {
    90: Image.Transpose.ROTATE_270,
    180: Image.Transpose.ROTATE_180,
    270: Image.Transpose.ROTATE_90,
}


class VideoFaceBlurMapperTest(DataJuicerTestCaseBase):

    maxDiff = None

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid1_path = os.path.join(data_path, 'video1.mp4')
    vid4_path = os.path.join(data_path, 'video4.mp4')
    vid5_path = os.path.join(data_path, 'video5.mp4')
    face_path = os.path.join(data_path, 'lena-face.jpg')

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.chk_path = os.path.join(cls.data_path, cls.__name__)
        shutil.rmtree(cls.chk_path, ignore_errors=True)
        os.makedirs(cls.chk_path)

    def _run_helper(self, op, source_list, np=1):
        dataset = Dataset.from_list(source_list)
        dataset = dataset.map(op.process, num_proc=np)
        res_list = dataset.to_list()
        for source, res in zip(source_list, res_list):
            self.assertEqual(len(source[op.video_key]), len(res[op.video_key]))
            # for manual check
            for path in res[op.video_key]:
                basename = os.path.basename(path)
                dst = f'{self.chk_path}/{op.blur_type}:{op.radius}_np:{np}_{basename}'
                shutil.copy(path, dst)

    def test_gaussian_radius(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid4_path]
        }, {
            'videos': [self.vid5_path]
        }]
        op = VideoFaceBlurMapper(blur_type='gaussian', radius=10)
        self._run_helper(op, ds_list)

    def test_box_radius(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid4_path]
        }, {
            'videos': [self.vid5_path]
        }]
        op = VideoFaceBlurMapper(blur_type='box', radius=10)
        self._run_helper(op, ds_list)

    def test_mean(self):
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid4_path]
        }, {
            'videos': [self.vid5_path]
        }]
        op = VideoFaceBlurMapper(blur_type='mean')
        self._run_helper(op, ds_list)

    def test_gaussian_radius_parallel(self):
        import multiprocess as mp
        mp.set_start_method('forkserver', force=True)
    
        ds_list = [{
            'videos': [self.vid1_path]
        }, {
            'videos': [self.vid4_path]
        }, {
            'videos': [self.vid5_path]
        }]
        op = VideoFaceBlurMapper(blur_type='gaussian', radius=10)
        self._run_helper(op, ds_list, np=3)

    def _write_video_stored_turned(self, path, upright, rotation):
        # store the frames turned counter-clockwise by `rotation` degrees and add the
        # display matrix a phone writes, which tells players to turn them back clockwise
        stored = upright.transpose(TURN_CLOCKWISE[360 - rotation])
        w, h = stored.size
        matrix = {90: (0, 1, -1, 0, h, 0), 180: (-1, 0, 0, -1, w, h), 270: (0, -1, 1, 0, 0, w)}[rotation]
        self._write_video_with_matrix(path, stored, matrix)

    def _write_video_with_matrix(self, path, stored, matrix):
        import av
        container = av.open(path, 'w')
        stream = container.add_stream('mpeg4', rate=5)
        stream.width, stream.height = stored.size
        for _ in range(3):
            for packet in stream.encode(av.VideoFrame.from_image(stored)):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
        container.close()

        # PyAV can't write a display matrix, so set it in the track header box
        a, b, c, d, x, y = matrix
        with open(path, 'rb') as f:
            data = bytearray(f.read())
        tkhd = data.find(b'tkhd')
        self.assertEqual(data[tkhd + 4], 0)  # version 0 box
        data[tkhd + 44:tkhd + 80] = struct.pack('>9i', a << 16, b << 16, 0, c << 16, d << 16, 0, x << 16, y << 16, 1 << 30)
        with open(path, 'wb') as f:
            f.write(data)

    def _first_frame(self, path):
        container = load_video(path)
        frame = next(container.decode(video=0)).to_image()
        close_video(container)
        return frame

    def test_video_stored_turned_with_display_matrix(self):
        # phones store portrait videos sideways with a display matrix that tells players
        # to turn them upright; the face must be blurred as in a video stored upright
        op = VideoFaceBlurMapper(blur_type='gaussian', radius=10, save_dir=self.chk_path)
        model = get_model(op.model_key)
        upright = Image.new('RGB', (260, 200), 'gray')
        upright.paste(Image.open(self.face_path).convert('RGB'), (30, 0))
        for rotation in (90, 180, 270):
            with self.subTest(rotation=rotation):
                path = os.path.join(self.chk_path, f'turned_{rotation}.mp4')
                self._write_video_stored_turned(path, upright, rotation)
                shown = self._first_frame(path).transpose(TURN_CLOCKWISE[rotation])
                dets = detect_faces(shown, model, **op.extra_kwargs)
                self.assertEqual(len(dets), 1)
                x, y, w, h = dets[0]
                box = (x, y, x + w, y + h)
                face = np.asarray(shown.crop(box), dtype=float)
                blurred_face = np.asarray(shown.crop(box).filter(op.blur), dtype=float)

                res = op.process_single({'videos': [path]})['videos'][0]
                self.assertNotEqual(res, path)
                # the output has no display matrix, so it is written upright
                res_frame = self._first_frame(res)
                self.assertEqual(res_frame.size, upright.size)
                res_face = np.asarray(res_frame.crop(box), dtype=float)
                self.assertLess(np.abs(res_face - blurred_face).mean(), np.abs(res_face - face).mean())

    def test_video_stored_mirrored_with_display_matrix(self):
        # a mirrored display matrix must be undone too, not read as a rotation
        op = VideoFaceBlurMapper(blur_type='gaussian', radius=10, save_dir=self.chk_path)
        model = get_model(op.model_key)
        upright = Image.new('RGB', (260, 200), 'gray')
        upright.paste(Image.open(self.face_path).convert('RGB'), (30, 0))
        w, h = upright.size
        cases = {
            'hflip': (Image.Transpose.FLIP_LEFT_RIGHT, (-1, 0, 0, 1, w, 0)),
            'vflip': (Image.Transpose.FLIP_TOP_BOTTOM, (1, 0, 0, -1, 0, h)),
            'transpose': (Image.Transpose.TRANSPOSE, (0, 1, 1, 0, 0, 0)),
            'transverse': (Image.Transpose.TRANSVERSE, (0, -1, -1, 0, h, w)),
        }
        for name, (op_t, matrix) in cases.items():
            with self.subTest(case=name):
                path = os.path.join(self.chk_path, f'mirrored_{name}.mp4')
                # these four transposes are their own inverse
                self._write_video_with_matrix(path, upright.transpose(op_t), matrix)
                shown = self._first_frame(path).transpose(op_t)
                dets = detect_faces(shown, model, **op.extra_kwargs)
                self.assertEqual(len(dets), 1)
                x, y, fw, fh = dets[0]
                box = (x, y, x + fw, y + fh)
                face = np.asarray(shown.crop(box), dtype=float)
                blurred_face = np.asarray(shown.crop(box).filter(op.blur), dtype=float)

                res = op.process_single({'videos': [path]})['videos'][0]
                self.assertNotEqual(res, path)
                res_frame = self._first_frame(res)
                self.assertEqual(res_frame.size, upright.size)
                res_face = np.asarray(res_frame.crop(box), dtype=float)
                self.assertLess(np.abs(res_face - blurred_face).mean(), np.abs(res_face - face).mean())

    def test_video_stored_turned_without_faces_is_kept(self):
        op = VideoFaceBlurMapper(save_dir=self.chk_path)
        path = os.path.join(self.chk_path, 'turned_no_face.mp4')
        self._write_video_stored_turned(path, Image.new('RGB', (260, 200), 'gray'), 90)
        files = set(os.listdir(self.chk_path))

        res = op.process_single({'videos': [path]})['videos'][0]
        self.assertEqual(res, path)
        self.assertEqual(set(os.listdir(self.chk_path)), files)

if __name__ == '__main__':
    unittest.main()