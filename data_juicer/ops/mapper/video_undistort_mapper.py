import os
from itertools import chain, islice
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np
from loguru import logger

from data_juicer.utils.constant import CameraCalibrationKeys, Fields, MetaKeys
from data_juicer.utils.ffmpeg_utils import run_ffmpeg
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Mapper
from ..op_fusion import LOADED_VIDEOS

OP_NAME = "video_undistort_mapper"

ffmpeg = LazyLoader("ffmpeg", "ffmpeg-python")


def get_global_intrinsics(ks):
    fx = ks[:, 0, 0]
    fy = ks[:, 1, 1]
    cx = ks[:, 0, 2]
    cy = ks[:, 1, 2]

    global_k = np.eye(3)
    global_k[0, 0] = np.median(fx)
    global_k[1, 1] = np.median(fy)
    global_k[0, 2] = np.median(cx)
    global_k[1, 2] = np.median(cy)

    return global_k


@OPERATORS.register_module(OP_NAME)
@LOADED_VIDEOS.register_module(OP_NAME)
class VideoUndistortMapper(Mapper):
    """Undistort raw videos with corresponding camera intrinsics
    and distortion coefficients."""

    def __init__(
        self,
        output_video_dir: str = None,
        undistorted_video_field: str = MetaKeys.undistorted_video,
        camera_calibration_field: str = "camera_calibration",
        batch_size_each_video: int = 1000,
        crf: int = 22,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param output_video_dir: Output directory to save undistorted videos.
        :param undistorted_video_field: The field name to store the tags. It's
            "undistorted_video" in default.
        :param camera_calibration_field: The field name where the camera calibration info is stored.
        :param batch_size_each_video: Number of frames to process and save per
            temporary TS file batch.
        :param crf: Constant Rate Factor (CRF) for FFmpeg encoding quality.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)

        import cv2

        if not callable(getattr(getattr(cv2, "omnidir", None), "initUndistortRectifyMap", None)):
            raise ImportError(
                "video_undistort_mapper requires an OpenCV contrib build with omnidir. "
                "Install only opencv-contrib-python in this environment, remove competing "
                "opencv-python/headless packages, and restart the Python process."
            )

        self.VideoCapture = cv2.VideoCapture
        self.CAP_PROP_FRAME_HEIGHT = cv2.CAP_PROP_FRAME_HEIGHT
        self.CAP_PROP_FRAME_WIDTH = cv2.CAP_PROP_FRAME_WIDTH
        self.CAP_PROP_FPS = cv2.CAP_PROP_FPS
        self.omnidir = cv2.omnidir
        self.CV_16SC2 = cv2.CV_16SC2
        self.remap = cv2.remap
        self.INTER_CUBIC = cv2.INTER_CUBIC
        self.BORDER_CONSTANT = cv2.BORDER_CONSTANT
        self.cvtColor = cv2.cvtColor
        self.COLOR_BGR2RGB = cv2.COLOR_BGR2RGB

        self.output_video_dir = output_video_dir
        assert self.output_video_dir is not None, "output_video_dir must be specified to save the undistorted videos."
        os.makedirs(self.output_video_dir, exist_ok=True)

        self.undistorted_video_field = undistorted_video_field
        self.batch_size_each_video = batch_size_each_video
        self.crf = crf
        self.camera_calibration_field = camera_calibration_field

    def concatenate_ts_files(self, folder, batch_counts, output_path):
        """Concatenate batch TS files into final mp4."""
        inputs_path = os.path.join(folder, "inputs.txt")

        # Create a file list for ffmpeg
        with open(inputs_path, "w") as f:
            for i in range(batch_counts):
                f.write(f"file 'batch_{i:04d}.ts'\n")

        # Merge using ffmpeg concat demuxer
        stream = ffmpeg.input(inputs_path, format="concat", safe=0).output(
            output_path,
            c="copy",
            movflags="frag_keyframe+empty_moov",
        )
        run_ffmpeg(stream, overwrite_output=True, capture_stderr=True)

    def create_ffmpeg_writer(self, output_path, width, height, fps, crf):
        """Spawn an ffmpeg async encoding process for writing raw frames."""
        return (
            ffmpeg.output(
                ffmpeg.input(
                    "pipe:0",
                    format="rawvideo",
                    pix_fmt="rgb24",
                    s=f"{width}x{height}",
                    r=fps,
                ),
                output_path,
                **{
                    "preset": "medium",
                    "pix_fmt": "yuv420p",
                    "b:v": "0",
                    "c:v": "libx264",
                    "crf": str(crf),
                    "r": fps,
                    "movflags": "frag_keyframe+empty_moov",
                },
            )
            .overwrite_output()
            .run_async(quiet=True, pipe_stdin=True)
        )

    def _read_frames(self, capture):
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            yield frame

    def _undistort_video(self, video_path, K, D, xi, R, new_K):
        video_name = os.path.splitext(os.path.basename(video_path))[0]
        suffix = f"__dj_hash_#{uuid4().hex}#.mp4"
        name_max = os.pathconf(self.output_video_dir, "PC_NAME_MAX") if hasattr(os, "pathconf") else 255
        prefix_budget = (name_max if name_max > 0 else 255) - len(os.fsencode(suffix))
        if prefix_budget < 0:
            raise ValueError("Output filesystem filename limit is too small for the undistorted video suffix")
        # Truncate by encoded byte length without splitting a multibyte character.
        video_name = video_name[:prefix_budget]
        while len(os.fsencode(video_name)) > prefix_budget:
            video_name = video_name[:-1]
        output_path = os.path.join(self.output_video_dir, video_name + suffix)
        capture = self.VideoCapture(video_path)
        try:
            height = int(capture.get(self.CAP_PROP_FRAME_HEIGHT))
            width = int(capture.get(self.CAP_PROP_FRAME_WIDTH))
            fps = capture.get(self.CAP_PROP_FPS)
            map1, map2 = self.omnidir.initUndistortRectifyMap(
                K, D, xi, R, new_K, (width, height), self.CV_16SC2, self.omnidir.RECTIFY_PERSPECTIVE
            )
            frames = self._read_frames(capture)
            with TemporaryDirectory(prefix=".undistort-", dir=self.output_video_dir) as folder:
                batch_count = 0
                for first_frame in frames:
                    batch_path = os.path.join(folder, f"batch_{batch_count:04d}.ts")
                    writer = self.create_ffmpeg_writer(batch_path, width, height, fps, self.crf)
                    try:
                        with writer.stdin as stdin:
                            for frame in chain((first_frame,), islice(frames, self.batch_size_each_video - 1)):
                                undistorted = self.remap(
                                    frame, map1, map2, interpolation=self.INTER_CUBIC, borderMode=self.BORDER_CONSTANT
                                )
                                rgb = self.cvtColor(undistorted, self.COLOR_BGR2RGB)
                                stdin.write(rgb.tobytes())
                    finally:
                        return_code = writer.wait()
                    if return_code:
                        raise RuntimeError(f"FFmpeg failed to encode batch {batch_count} for {video_path}")
                    batch_count += 1

                if not batch_count:
                    raise ValueError(f"No frames decoded from {video_path}")
                temporary_output = os.path.join(folder, "video.mp4")
                self.concatenate_ts_files(folder, batch_count, temporary_output)
                os.replace(temporary_output, output_path)
        finally:
            capture.release()
        return output_path

    def process_single(self, sample, context=False):
        # check if it's generated already
        if self.undistorted_video_field in sample:
            return sample

        # there is no videos in this sample
        if self.video_key not in sample or not sample[self.video_key]:
            return []

        camera_calibration_field = self.camera_calibration_field
        intrinsics_field = CameraCalibrationKeys.intrinsics
        xi_field = CameraCalibrationKeys.xi
        dist_coeffs_field = CameraCalibrationKeys.dist_coeffs
        rotation_matrix_field = CameraCalibrationKeys.rectify_R
        new_intrinsics_field = CameraCalibrationKeys.new_intrinsics

        outputs = []
        try:
            for video_idx in range(len(sample[self.video_key])):
                cur_video_calibration = sample[Fields.meta][camera_calibration_field][video_idx]
                if not cur_video_calibration.get(intrinsics_field):
                    raise ValueError(
                        f"The sample must include an '{intrinsics_field}' field to store the 3x3 camera intrinsics matrix."
                    )

                if not cur_video_calibration.get(xi_field):
                    raise ValueError(
                        f"The sample must include an '{xi_field}' field to store the parameter xi in CMei's model."
                    )

                video_path = sample[self.video_key][video_idx]

                K = cur_video_calibration.get(intrinsics_field)  # 3x3 camera intrinsics.
                xi = cur_video_calibration.get(xi_field)  # The parameter xi for CMei's model.

                D = cur_video_calibration.get(
                    dist_coeffs_field, None
                )  # Distortion coefficients (k1,k2,p1,p2). If D is None then zero distortion is used.
                R = cur_video_calibration.get(
                    rotation_matrix_field, None
                )  # Rotation transform between the original and object space. If it is None, there is no rotation.
                new_K = cur_video_calibration.get(
                    new_intrinsics_field, None
                )  # New camera intrinsics. if new_K is empty then identity intrinsics are used.

                K = np.array(K, dtype=np.float32)
                xi = np.array(xi, dtype=np.float32)

                # frames k
                if len(K.shape) == 3:
                    K = get_global_intrinsics(K)
                if len(xi) > 1:

                    xi = np.median(xi)

                xi = np.array([xi], dtype=np.float64)

                if D is None:
                    D = np.array([0, 0, 0, 0], dtype=np.float32)
                else:
                    D = np.array(D, dtype=np.float32)

                if R is None:
                    R = np.eye(3)
                else:
                    R = np.array(R, dtype=np.float32)

                if new_K is None:
                    new_K = K
                else:
                    new_K = np.array(new_K, dtype=np.float32)

                output_path = self._undistort_video(video_path, K, D, xi, R, new_K)
                outputs.append(output_path)
        except Exception:
            for output_path in outputs:
                try:
                    os.remove(output_path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    logger.warning(f"Failed to remove undistorted video {output_path}: {exc}")
            raise

        sample[self.undistorted_video_field] = outputs

        return sample
