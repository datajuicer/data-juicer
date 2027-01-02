from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("video_disjoint_window_mapper")
class VideoDisjointWindowMapper(Mapper):
    """Select a maximum set of non-overlapping prediction windows per video.

    Read history and future references from video_prediction_window_mapper.
    """

    def __init__(
        self,
        windows_field: str = "video_prediction_windows",
        output_field: str = "disjoint_windows",
        gap_frames: int = 0,
        **kwargs,
    ):
        """
        :param windows_field: Windows produced by video_prediction_window_mapper.
        :param output_field: Selected source window indices and inclusive frame bounds.
        :param gap_frames: Minimum unused decoded frames between retained spans.
        """
        super().__init__(**kwargs)
        fields = [windows_field, output_field]
        if any(not isinstance(field, str) or not field.strip() for field in fields) or len(set(fields)) != len(fields):
            raise ValueError("Input and output fields must be nonempty and distinct")
        if type(gap_frames) is not int or gap_frames < 0:
            raise ValueError("gap_frames must be a non-negative integer")
        self.windows_field = windows_field
        self.output_field = output_field
        self.gap_frames = gap_frames

    def _get_output_features(self, input_features):
        return {
            self.output_field: List(
                {key: Value("int64") for key in ("video_index", "window_index", "first_frame", "last_frame")}
            )
        }

    def process_single(self, sample):
        candidates = []
        for index, window in enumerate(sample[self.windows_field] or []):
            video = window["video_index"]
            if type(video) is not int or video < 0 or not window["history_frames"] or not window["future_frames"]:
                raise ValueError("Expected a video index and non-empty history and future")
            frames = [f["frame_index"] for f in window["history_frames"] + window["future_frames"]]
            if any(type(i) is not int or i < 0 for i in frames) or any(a >= b for a, b in zip(frames, frames[1:])):
                raise ValueError("Frame indices must be non-negative and strictly increasing")
            candidates.append((frames[-1], index, video, frames[0]))
        last_end = {}
        selected = []
        for end, index, video, start in sorted(candidates):
            if video in last_end and start <= last_end[video] + self.gap_frames:
                continue
            last_end[video] = end
            selected.append({"video_index": video, "window_index": index, "first_frame": start, "last_frame": end})
        sample[self.output_field] = sorted(selected, key=lambda record: record["window_index"])
        return sample
