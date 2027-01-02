import io
from os import PathLike

from datasets import List, Value

from data_juicer.utils.mm_utils import av, get_decoded_frames_from_video

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("video_frame_timestamp_mapper")
class VideoFrameTimestampMapper(Mapper):
    """Extract decoded frame timestamps and keyframe flags from videos.

    Keep the original presentation timestamps in seconds and decoded frame
    indices. No image files or pixel arrays are emitted.
    """

    def __init__(self, output_field: str = "video_frame_timestamps", **kwargs):
        """
        :param output_field: Field containing per-video lists of frame references.
        """
        super().__init__(**kwargs)
        if not output_field or output_field == self.video_key:
            raise ValueError("Output field must differ from the video field")
        self.output_field = output_field

    def _get_output_features(self, input_features):
        frame = {"frame_index": Value("int64"), "timestamp_seconds": Value("float64"), "key_frame": Value("bool")}
        return {self.output_field: List({"video_index": Value("int64"), "frames": List(frame)})}

    def process_single(self, sample):
        result = []
        for index, video in enumerate(sample.get(self.video_key) or []):
            if not isinstance(video, (str, PathLike, bytes)):
                raise ValueError("Video must be a path or bytes")
            source = io.BytesIO(video) if isinstance(video, bytes) else video
            with av.open(source) as container:
                if not container.streams.video:
                    raise ValueError(f"Video at index {index} contains no video stream")
                frames = []
                for frame_index, frame in enumerate(get_decoded_frames_from_video(container)):
                    timestamp = (
                        float(frame.pts * frame.time_base)
                        if frame.pts is not None and frame.time_base is not None
                        else None
                    )
                    frames.append(
                        {"frame_index": frame_index, "timestamp_seconds": timestamp, "key_frame": bool(frame.key_frame)}
                    )
            result.append({"video_index": index, "frames": frames})
        sample[self.output_field] = result
        return sample
