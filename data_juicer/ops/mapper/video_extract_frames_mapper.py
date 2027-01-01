import io
import os
import os.path as osp
from contextlib import ExitStack
from functools import partial
from tempfile import TemporaryDirectory

from loguru import logger
from PIL import Image
from pydantic import PositiveInt

from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.file_utils import dict_to_hash, is_remote_path
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import (
    SpecialTokens,
    extract_key_frames_by_seconds,
    extract_video_frames_uniformly,
    extract_video_frames_uniformly_by_seconds,
    load_data_with_context,
)
from data_juicer.utils.video_utils import create_video_reader

from ..base_op import OPERATORS, TAGGING_OPS, Mapper
from ..op_fusion import LOADED_VIDEOS

cv2 = LazyLoader("cv2", "opencv-contrib-python")

OP_NAME = "video_extract_frames_mapper"


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
@LOADED_VIDEOS.register_module(OP_NAME)
class VideoExtractFramesMapper(Mapper):
    """Mapper to extract frames from video files according to specified methods.

    Extracts frames from video files using either all keyframes or a uniform sampling
    method.

    Supported output formats are: ["path", "bytes"].
    If format is "path", the output is a list of lists, where each inner
    list contains the path of the frames of a single video.
    e.g.[
            [video1_frame1_path, video1_frame2_path, ...],
            [video2_frame1_path, video2_frame2_path, ...],
            ...
        ] (In the order of the videos).
    If format is "bytes", the output is a list of lists, where each inner
    list contains the bytes of the frames of a single video.
    e.g. [
            [video1_byte1, video1_byte2, ...],
            [video2_byte1, video2_byte2, ...],
            ...
        ] (In the order of the videos).

    - **Frame Sampling Methods**:
    - "all_keyframes": Extracts all keyframes from the video.
    - "all_frames": Extracts all frames from the video.
    - "uniform": Extracts a specified number of frames uniformly from the video.
    - If `duration` is set, the video is segmented into multiple segments based on the
      duration, and frames are extracted from each segment.
    - The output directory for the frames can be specified if output format is "path", else left to None.
    - The field name in the sample's metadata where the frame information is stored can be
      customized."""

    _batched_op = True

    def __init__(
        self,
        frame_sampling_method: str = "all_keyframes",
        output_format: str = "path",
        frame_num: PositiveInt = 3,
        duration: float = 0,
        frame_dir: str = None,
        frame_key: str = None,
        frame_field: str = MetaKeys.video_frames,
        legacy_split_by_text_token: bool = True,
        video_backend: str = "av",
        *args,
        **kwargs,
    ):
        """
        Initialization method.
        :param frame_sampling_method: sampling method of extracting frame
            videos from the videos. Should be one of
            ["all_keyframes", "all_frames", "uniform"].
            "all_keyframes" extracts all key frames (the number
            of which depends on the duration of the video).
            "all_frames" extracts every frame of the video.
            "uniform" extracts a specified number of frames uniformly
            from the video.
            If "duration" > 0, frame_sampling_method acts on every segment.
            Default: "all_keyframes".
        :param output_format: The output format of the frame videos.
            Supported formats are: ["path", "bytes"].
            If format is "path", the output is a list of lists, where each inner
            list contains the path of the frames of a single video.
            e.g.[
                    [video1_frame1_path, video1_frame2_path, ...],
                    [video2_frame1_path, video2_frame2_path, ...],
                    ...
                ] (In the order of the videos).
            If format is "bytes", the output is a list of lists, where each inner
            list contains the bytes of the frames of a single video.
            e.g. [
                    [video1_byte1, video1_byte2, ...],
                    [video2_byte1, video2_byte2, ...],
                    ...
                ] (In the order of the videos).
        :param frame_num: the number of frames to be extracted uniformly from
            the video. Only works when frame_sampling_method is "uniform". If
            it's 1, only the middle frame will be extracted. If it's 2, only
            the first and the last frames will be extracted. If it's larger
            than 2, in addition to the first and the last frames, other frames
            will be extracted uniformly within the video duration.
            If "duration" > 0, frame_num is the number of frames per segment.
        :param duration: The duration of each segment in seconds.
            If 0, frames are extracted from the entire video.
            If duration > 0, the video is segmented into multiple segments
            based on duration, and frames are extracted from each segment.
        :param frame_dir: Output directory to save extracted frames.
            If output_format is "path", must specify a directory.
        :param frame_key: The name of field to save generated frames info.
        :param frame_field: The name of field to save generated frames info.
        :param legacy_split_by_text_token: Whether to split by special tokens (e.g. <__dj__video>)
            in the text field and read videos in order, or use the 'videos' or 'frames' field directly.
        :param video_backend: video backend, can be `ffmpeg`, `av`.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self._init_parameters = self.remove_extra_parameters(locals())

        self.output_format = output_format.lower()
        assert self.output_format in [
            "path",
            "bytes",
        ], f"output_format '{output_format}' is not supported. Can only be one of ['path', 'bytes']."

        if frame_sampling_method not in ["all_keyframes", "all_frames", "uniform"]:
            raise ValueError(
                f"Frame sampling method "
                f"[{frame_sampling_method}] is not supported. "
                f'Can only be one of ["all_keyframes", "all_frames", "uniform"].'
            )

        self.frame_dir = frame_dir
        if self.output_format in ["path"]:
            assert frame_dir is not None, "'frame_dir' must be specified when output_format is in ['path']."
        self.frame_sampling_method = frame_sampling_method
        self.frame_num = frame_num
        self.duration = duration
        self.frame_key = frame_key
        self.frame_field = frame_field
        if self.frame_key:
            logger.warning("'frame_key' is deprecated, please use 'frame_field' instead.")
            self.frame_field = self.frame_key
        assert self.frame_field is not None, "'frame_field' must be specified."

        self.frame_fname_template = "frame_{}.jpg"
        self.legacy_split_by_text_token = legacy_split_by_text_token
        if legacy_split_by_text_token:
            logger.warning(
                "`legacy_split_by_text_token` is set to true, "
                "spliting the text field by special tokens "
                "(e.g. <__dj__video>) to read videos in order. "
                "This behavior will be deprecated in future versions. "
                "Please set `legacy_split_by_text_token` to False, "
                "and use the video field directly."
            )
        self.video_backend = video_backend
        assert self.video_backend in ["ffmpeg", "av"]

        if self.frame_sampling_method in ["uniform"]:
            assert self.video_backend in [
                "av",
                "ffmpeg",
            ], f"Only 'av' and 'ffmpeg' backends are supported for '{self.frame_sampling_method}' frame sampling method."
        if self.duration > 0:
            assert self.video_backend in [
                "av",
                "ffmpeg",
            ], f"Only 'av' and 'ffmpeg' backends are supported when duration > 0."

    def _get_default_frame_dir(self, original_filepath):
        original_dir = os.path.dirname(original_filepath)
        dir_token = f"/{Fields.multimodal_data_output_dir}/"
        if dir_token in original_dir:
            original_dir = original_dir.split(dir_token)[0]
        saved_dir = os.path.join(original_dir, f"{Fields.multimodal_data_output_dir}/{OP_NAME}")
        original_filename = osp.splitext(osp.basename(original_filepath))[0]
        hash_val = dict_to_hash(self._init_parameters)

        return osp.join(saved_dir, f"{original_filename}__dj_hash_#{hash_val}#")

    def extract_frames(self, video):
        # extract frame videos
        if self.frame_sampling_method == "all_keyframes":
            if self.duration:
                if self.video_backend == "av":
                    frames = extract_key_frames_by_seconds(video.container, self.duration)
                    frames = [frame.to_image() for frame in frames]
                else:
                    # For non-av backends, extract keyframes from each segment
                    video_duration = video.metadata.duration
                    import numpy as _np

                    timestamps = _np.arange(0, video_duration, self.duration).tolist()
                    timestamps.append(video_duration)
                    frames = []
                    for i in range(len(timestamps) - 1):
                        kf = video.extract_keyframes(start_time=timestamps[i], end_time=timestamps[i + 1])
                        frames.extend([Image.fromarray(img) for img in kf.frames])
            else:
                frames = video.extract_keyframes().frames
                frames = [Image.fromarray(img) for img in frames]
        elif self.frame_sampling_method == "all_frames":
            frames = [Image.fromarray(img) for img in video.extract_frames()]
        elif self.frame_sampling_method == "uniform":
            if self.video_backend == "av":
                # Use legacy av-specific functions
                if self.duration:
                    frames = extract_video_frames_uniformly_by_seconds(
                        video.container, self.frame_num, duration=self.duration
                    )
                else:
                    frames = extract_video_frames_uniformly(video.container, self.frame_num)
                frames = [frame.to_image() for frame in frames]
            else:
                # Use VideoReader interface (works for ffmpeg and other backends)
                if self.duration:
                    frames = video.extract_frames_uniformly_by_seconds(self.frame_num, duration=self.duration)
                else:
                    frames = video.extract_frames_uniformly(self.frame_num)
                frames = [Image.fromarray(img) for img in frames]
        else:
            raise ValueError(
                f"Not support sampling method \
                `{self.frame_sampling_method}`."
            )
        return frames

    def _process_video(self, video, video_key):
        if self.frame_sampling_method != "all_frames":
            return self._save_frames(self.extract_frames(video), video_key)

        # Keep extract_frames() list-valued for callers, but encode each decoded frame here.
        decoded = video.extract_frames()
        try:
            return self._save_frames(map(Image.fromarray, decoded), video_key)
        finally:
            # FFmpeg releases its subprocess when the iterator closes, even if saving failed.
            if hasattr(decoded, "close"):
                decoded.close()

    def _save_frames(self, frames, video_key):
        if self.output_format in ["path"]:
            source_path = str(video_key)
            if not is_remote_path(source_path):
                source_path = osp.realpath(source_path)
            frame_hash = dict_to_hash(
                {
                    "source_path": source_path,
                    "frame_sampling_method": self.frame_sampling_method,
                    "frame_num": self.frame_num,
                    "duration": float(self.duration),
                    "video_backend": self.video_backend,
                }
            )
            frame_dir = osp.join(self.frame_dir, frame_hash)
            os.makedirs(frame_dir, exist_ok=True)
            return self._save_frame_paths(frames, frame_dir)
        else:
            cur_frames_bytes = []
            for i, frame in enumerate(frames):
                stream = io.BytesIO()
                frame.save(stream, format="jpeg")
                cur_frames_bytes.append(stream.getvalue())

            return cur_frames_bytes

    def _save_frame_paths(self, frames, frame_dir):
        paths = []
        pending = []
        with ExitStack() as stack:
            staging = None
            for i, frame in enumerate(frames):
                name = self.frame_fname_template.format(i)
                path = osp.join(frame_dir, name)
                paths.append(path)
                if osp.exists(path):
                    continue
                if self.frame_sampling_method != "all_frames":
                    frame.save(path)
                    continue

                # A late decode failure must not publish a partially extracted video.
                if staging is None:
                    staging = stack.enter_context(TemporaryDirectory(dir=frame_dir))
                temporary = osp.join(staging, name)
                frame.save(temporary)
                pending.append((temporary, path))

            for temporary, path in pending:
                if not osp.exists(path):
                    os.replace(temporary, path)
        return paths

    def process_single(self, sample, context=False):
        # check if it's generated already
        if self.frame_field in sample and sample[self.frame_field]:
            return sample

        if self.video_key not in sample or not sample[self.video_key]:
            sample[self.frame_field] = []
            return sample

        # load videos
        loaded_video_keys = sample[self.video_key]
        video_reader = partial(create_video_reader, backend=self.video_backend)
        sample, videos = load_data_with_context(sample, context, loaded_video_keys, video_reader)
        videos_frames_list = [[] for _ in range(len(loaded_video_keys))]

        video_keys_to_extract = loaded_video_keys
        if self.legacy_split_by_text_token:
            chunks = sample[self.text_key].split(SpecialTokens.eoc)
            video_count = sum(chunk.count(SpecialTokens.video) for chunk in chunks if chunk)
            video_keys_to_extract = loaded_video_keys[:video_count]

        frames_by_video = {}
        for video_idx, video_key in enumerate(video_keys_to_extract):
            if video_key in frames_by_video:
                frames = frames_by_video[video_key].copy()
            else:
                frames = self._process_video(videos[video_key], video_key)
                frames_by_video[video_key] = frames
            videos_frames_list[video_idx] = frames

        if not context:
            for vid_key in videos:
                videos[vid_key].close()

        sample[self.frame_field] = videos_frames_list

        return sample
