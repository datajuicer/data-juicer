from collections import defaultdict
from math import isfinite

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("video_speech_activity_mapper")
class VideoSpeechActivityMapper(Mapper):
    """Compute speech and unannotated time intervals in each video.

    Merge overlapping or touching speech annotations, calculate their union
    coverage, and return the complement within each supplied video duration.
    All times use video-relative milliseconds.
    """

    def __init__(
        self,
        speech_field: str = "speech_segments",
        duration_field: str = "video_durations_ms",
        output_field: str = "speech_activity",
        **kwargs,
    ):
        """
        :param speech_field: List of video_index, start_ms, end_ms speech annotations.
        :param duration_field: Video durations in milliseconds, in video order.
        :param output_field: Per-video intervals and coverage statistics.
        """
        super().__init__(**kwargs)
        if len({self.video_key, speech_field, duration_field, output_field}) != 4:
            raise ValueError("Input and output fields must be distinct")
        self.speech_field = speech_field
        self.duration_field = duration_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        f = Value("float64")
        interval = {"start_ms": f, "end_ms": f}
        return {
            self.output_field: List(
                {
                    "video_index": Value("int64"),
                    "speech_ms": f,
                    "coverage": f,
                    "speech": List(interval),
                    "unannotated": List(interval),
                }
            )
        }

    def process_single(self, sample):
        durations = sample[self.duration_field] or []
        videos = sample.get(self.video_key) or []
        if len(durations) != len(videos):
            raise ValueError("One duration is required for every video")
        if any(type(d) not in (int, float) or not isfinite(d) or d < 0 for d in durations):
            raise ValueError("Video durations must be non-negative finite numbers")
        by_video = defaultdict(list)
        for segment in sample[self.speech_field] or []:
            index, start, end = segment["video_index"], segment["start_ms"], segment["end_ms"]
            if type(index) is not int or not 0 <= index < len(durations):
                raise ValueError("Invalid speech video_index")
            if (
                not all(type(t) in (int, float) and isfinite(t) for t in (start, end))
                or not 0 <= start < end <= durations[index]
            ):
                raise ValueError("Speech interval lies outside its video duration")
            by_video[index].append((start, end))
        result = []
        for index, duration in enumerate(durations):
            merged = []
            for start, end in sorted(by_video[index]):
                if merged and start <= merged[-1]["end_ms"]:
                    merged[-1]["end_ms"] = max(merged[-1]["end_ms"], end)
                else:
                    merged.append({"start_ms": start, "end_ms": end})
            gaps = []
            previous = 0
            for span in merged:
                if span["start_ms"] > previous:
                    gaps.append({"start_ms": previous, "end_ms": span["start_ms"]})
                previous = span["end_ms"]
            if duration > previous:
                gaps.append({"start_ms": previous, "end_ms": duration})
            speech_ms = sum(span["end_ms"] - span["start_ms"] for span in merged)
            result.append(
                {
                    "video_index": index,
                    "speech_ms": speech_ms,
                    "coverage": speech_ms / duration if duration else None,
                    "speech": merged,
                    "unannotated": gaps,
                }
            )
        sample[self.output_field] = result
        return sample
