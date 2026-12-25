import os
import unittest
import numpy as np
import shutil
import tempfile
from pathlib import Path
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.video_undistort_mapper import VideoUndistortMapper
from data_juicer.utils.constant import Fields, MetaKeys, CameraCalibrationKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class VideoUndistortMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    vid3_path = os.path.join(data_path, 'video3.mp4')
    vid12_path = os.path.join(data_path, 'video12.mp4')
    temp_dir = tempfile.TemporaryDirectory().name

    def tearDown(self) -> None:
        super().tearDown()

        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    def _run_and_assert(self, output_video_dir, num_proc):
        ds_list = [{
            'videos': [self.vid3_path],
            Fields.meta: {
                'camera_calibration': [{
                    CameraCalibrationKeys.intrinsics: [[465.4728460758426, 0, 181.0], [0, 465.4728460758426, 320.0], [0, 0, 1]],
                    CameraCalibrationKeys.xi: [0.203957462310791],
                    CameraCalibrationKeys.dist_coeffs: None,
                    CameraCalibrationKeys.rectify_R: None,
                    CameraCalibrationKeys.new_intrinsics: None,
                }],
            }
        },  {
            'videos': [self.vid12_path],
            Fields.meta: {
                'camera_calibration': [{
                    CameraCalibrationKeys.intrinsics: [[1227.3657989501953, 0, 960.0], [0, 1227.3657989501953, 540.0], [0, 0, 1]],
                    CameraCalibrationKeys.xi: [0.33518279],
                    CameraCalibrationKeys.dist_coeffs: None,
                    CameraCalibrationKeys.rectify_R: None,
                    CameraCalibrationKeys.new_intrinsics: None,
                }],
            }
        }]

        op = VideoUndistortMapper(
            output_video_dir=output_video_dir,
            camera_calibration_field='camera_calibration',
        )
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, num_proc=num_proc, with_rank=True)
        res_list = dataset.to_list()

        for sample in res_list:
            tag_list = sample[MetaKeys.undistorted_video]
            self.assertIsInstance(tag_list, list)
            self.assertGreater(len(tag_list), 0)


    def test(self):
        self._run_and_assert(output_video_dir=os.path.join(self.temp_dir, "output_video1"), num_proc=1)

    def test_mul_proc(self):
        self._run_and_assert(output_video_dir=os.path.join(self.temp_dir, "output_video2"), num_proc=2)

    def _write_video(self, path, channel=0):
        import av

        rgb = np.zeros((32, 32, 3), dtype=np.uint8)
        rgb[:, :, channel] = 220
        with av.open(str(path), "w") as container:
            stream = container.add_stream("libx264", rate=8)
            stream.width = stream.height = 32
            stream.pix_fmt = "yuv420p"
            for _ in range(4):
                container.mux(stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")))
            container.mux(stream.encode())

    def _make_mapper(self, output_dir):
        return VideoUndistortMapper(output_video_dir=str(output_dir), batch_size_each_video=2)

    def test_missing_omnidir_fails_before_processing_without_installing(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as directory:
            with patch.dict("sys.modules", {"cv2": SimpleNamespace(omnidir=SimpleNamespace())}):
                with patch("subprocess.run") as run:
                    with self.assertRaisesRegex(ImportError, "opencv-contrib-python"):
                        self._make_mapper(Path(directory) / "output")
                    run.assert_not_called()

    def _sample(self, *sources):
        calibration = {
            CameraCalibrationKeys.intrinsics: [[16, 0, 16], [0, 16, 16], [0, 0, 1]],
            CameraCalibrationKeys.xi: [1],
        }
        return {"videos": [str(path) for path in sources],
                Fields.meta: {"camera_calibration": [calibration for _ in sources]}}

    def test_long_multibyte_video_filename(self):
        import av

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            # 253 bytes in UTF-8 including .mp4, before the UUID suffix.
            source = root / ("视" * 83 + ".mp4")
            self._write_video(source)
            output_dir = root / "output"
            op = self._make_mapper(output_dir)
            [output] = op.process_single(self._sample(source))[MetaKeys.undistorted_video]
            self.assertLessEqual(len(os.fsencode(Path(output).name)), 255)
            # The filename must remain valid UTF-8 for serialization.
            output.encode("utf-8")
            with av.open(output) as container:
                self.assertEqual(len(list(container.decode(video=0))), 4)

    def test_failed_sample_removes_only_its_own_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "clip.mp4"
            self._write_video(source)
            output_dir = root / "output"
            op = self._make_mapper(output_dir)
            [existing] = op.process_single(self._sample(source))[MetaKeys.undistorted_video]
            original_contents = Path(existing).read_bytes()
            sample = self._sample(source, source)
            concatenate = op.concatenate_ts_files

            for _ in range(2):
                calls = 0

                def fail_second(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("second video failed")
                    return concatenate(*args)

                with patch.object(op, "concatenate_ts_files", side_effect=fail_second):
                    with self.assertRaisesRegex(RuntimeError, "second video failed"):
                        op.process_single(sample)

                self.assertEqual(calls, 2)
                self.assertNotIn(MetaKeys.undistorted_video, sample)
                self.assertEqual(list(output_dir.iterdir()), [Path(existing)])
                self.assertEqual(Path(existing).read_bytes(), original_contents)

            paths = op.process_single(sample)[MetaKeys.undistorted_video]
            self.assertEqual(len(paths), 2)
            self.assertCountEqual(list(output_dir.iterdir()), [Path(existing), *map(Path, paths)])

    def test_same_named_videos_keep_separate_outputs(self):
        import av

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for channel in (0, 1):
                source = root / str(channel) / "clip.mp4"
                source.parent.mkdir()
                self._write_video(source, channel)
                sources.append(str(source))

            output_dir = root / "output"
            op = self._make_mapper(output_dir)
            paths = []
            for source in sources:
                [path] = op.process_single(self._sample(source))[MetaKeys.undistorted_video]
                paths.append(Path(path))
            self.assertNotEqual(*paths)
            self.assertCountEqual(list(output_dir.iterdir()), paths)
            for channel, path in enumerate(paths):
                with av.open(str(path)) as container:
                    frames = list(container.decode(video=0))
                self.assertEqual(len(frames), 4)
                center = frames[0].to_ndarray(format="rgb24")[16, 16]
                self.assertEqual(int(center.argmax()), channel)


if __name__ == '__main__':
    unittest.main()
