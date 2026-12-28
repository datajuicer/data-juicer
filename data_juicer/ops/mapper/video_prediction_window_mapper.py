import io
from collections import deque
from fractions import Fraction
from itertools import islice
from math import isfinite
from os import PathLike
from typing import Optional

from datasets import List, Value
from pydantic import PositiveInt

from data_juicer.utils.mm_utils import av, get_decoded_frames_from_video

from ..base_op import OPERATORS, Mapper

OP_NAME = "video_prediction_window_mapper"


@OPERATORS.register_module(OP_NAME)
class VideoPredictionWindowMapper(Mapper):
    """Build history and future frame windows for temporal prediction from videos.

    Each window references frames from one source video by decoded frame index
    and presentation timestamp. Source videos are preserved for downstream loading.
    """

    _batched_op = True

    def __init__(
        self,
        history_length: PositiveInt = 4,
        prediction_length: PositiveInt = 4,
        frame_step: PositiveInt = 1,
        stride: PositiveInt = 4,
        max_gap_seconds: Optional[float] = None,
        output_field: str = "video_prediction_windows",
        **kwargs,
    ):
        """
        :param history_length: Number of observed frames per window.
        :param prediction_length: Number of future target frames per window.
        :param frame_step: Distance in decoded frames between selected frames.
        :param stride: Distance in decoded frames between candidate window starts.
        :param max_gap_seconds: Optional maximum time between consecutive selected frames.
        :param output_field: Top-level field to receive the windows.
        """
        super().__init__(**kwargs)
        for name, value in (
            ("history_length", history_length),
            ("prediction_length", prediction_length),
            ("frame_step", frame_step),
            ("stride", stride),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")

        if max_gap_seconds is not None and (
            type(max_gap_seconds) not in (int, float) or not isfinite(max_gap_seconds) or max_gap_seconds <= 0
        ):
            raise ValueError("max_gap_seconds must be a positive finite number")
        if not isinstance(output_field, str) or not output_field or output_field == self.video_key:
            raise ValueError("output_field must be non-empty and distinct from video_key")

        self.history_length = history_length
        self.prediction_length = prediction_length
        self.frame_step = frame_step
        self.stride = stride
        self.max_gap_seconds = None if max_gap_seconds is None else Fraction(str(max_gap_seconds))
        self.output_field = output_field

    def _get_output_features(self, input_features):
        index = Value("int64")
        frame = {"frame_index": index, "timestamp_seconds": Value("float64")}
        return {
            self.output_field: List({"video_index": index, "history_frames": List(frame), "future_frames": List(frame)})
        }

    def _iter_windows(self, video, video_index):
        source = io.BytesIO(video) if isinstance(video, bytes) else video
        span = (self.history_length + self.prediction_length - 1) * self.frame_step + 1
        recent_frames = deque(maxlen=span)
        with av.open(source) as container:
            if not container.streams.video:
                raise ValueError(f"Video at index {video_index} contains no video stream")

            for frame_index, frame in enumerate(get_decoded_frames_from_video(container)):
                timestamp = None
                if frame.pts is not None and frame.time_base is not None:
                    timestamp = frame.pts * frame.time_base
                recent_frames.append((frame_index, timestamp))

                start = frame_index - span + 1
                if start < 0 or start % self.stride:
                    continue
                selected = list(islice(recent_frames, 0, None, self.frame_step))
                if self.max_gap_seconds is not None:
                    timestamps = [timestamp for _, timestamp in selected]
                    if None in timestamps or any(
                        not 0 <= end - begin <= self.max_gap_seconds for begin, end in zip(timestamps, timestamps[1:])
                    ):
                        continue
                references = [
                    {"frame_index": index, "timestamp_seconds": None if timestamp is None else float(timestamp)}
                    for index, timestamp in selected
                ]
                yield {
                    "video_index": video_index,
                    "history_frames": references[: self.history_length],
                    "future_frames": references[self.history_length :],
                }

    def process_single(self, sample):
        windows = []
        videos = sample.get(self.video_key)
        if videos is None:
            videos = []
        if not isinstance(videos, (list, tuple)):
            raise ValueError(f"{self.video_key} must contain a list of video paths or bytes")
        for video_index, video in enumerate(videos):
            if not isinstance(video, (str, PathLike, bytes)):
                raise ValueError(f"Video at index {video_index} must be a path or bytes")
            windows.extend(self._iter_windows(video, video_index))
        sample[self.output_field] = windows
        return sample
