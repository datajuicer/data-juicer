from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
from math import isfinite

from datasets import List, Value

from ..base_op import OPERATORS, Mapper

OP_NAME = "video_speech_grounding_mapper"


def _interval(record, video_count, field, index):
    video_index, start, end = record["video_index"], record["start_ms"], record["end_ms"]
    if type(video_index) is not int or not 0 <= video_index < video_count:
        raise ValueError(f"{field}[{index}] has an invalid video_index")
    if not all(type(value) in (int, float) and isfinite(value) for value in (start, end)) or not 0 <= start < end:
        raise ValueError(f"{field}[{index}] must satisfy 0 <= start_ms < end_ms with finite timestamps")
    return video_index, float(start), float(end)


@OPERATORS.register_module(OP_NAME)
class VideoSpeechGroundingMapper(Mapper):
    """Ground timestamped speech in the overlapping visual intervals of each video.

    The input row contains videos, speech segments and nonoverlapping visual
    intervals within each video. Its intervals share the same video-relative
    time base. The mapper emits exact intersections and per-row retention
    statistics. Each match keeps indices into the source speech and visual
    annotation lists for downstream training or clip extraction.
    """

    def __init__(
        self,
        speech_field: str = "speech_segments",
        visual_field: str = "visual_intervals",
        output_field: str = "speech_grounding",
        min_speech_overlap: float = 1.0,
        **kwargs,
    ):
        """Configure the input annotations and minimum speech coverage.

        :param speech_field: Field with video_index, start_ms, end_ms, and text records.
        :param visual_field: Field with video_index, start_ms, and end_ms records.
        :param output_field: Field for matched intervals and retention statistics.
        :param min_speech_overlap: Minimum fraction of the speech interval covered by one visual interval.
        """
        super().__init__(**kwargs)
        if type(min_speech_overlap) not in (float, int) or not 0 <= min_speech_overlap <= 1:
            raise ValueError("min_speech_overlap must be between 0 and 1")
        if len({self.video_key, speech_field, visual_field, output_field}) != 4:
            raise ValueError("The video, speech, visual, and output fields must be distinct")
        self.speech_field = speech_field
        self.visual_field = visual_field
        self.output_field = output_field
        self.min_speech_overlap = min_speech_overlap

    def _get_output_features(self, input_features):
        index, number = Value("int64"), Value("float64")
        return {
            self.output_field: {
                "matches": List(
                    {
                        "video_index": index,
                        "speech_index": index,
                        "visual_index": index,
                        "start_ms": number,
                        "end_ms": number,
                        "text": Value("string"),
                        "speech_overlap_ratio": number,
                    }
                ),
                "valid_segment_count": index,
                "retained_segment_count": index,
                "retention_rate": number,
                "mean_best_overlap_ratio": number,
            }
        }

    def process_single(self, sample):
        video_count = len(sample[self.video_key] or [])
        visual_by_video = defaultdict(list)
        for index, interval in enumerate(sample[self.visual_field] or []):
            video, start, end = _interval(interval, video_count, self.visual_field, index)
            visual_by_video[video].append((start, end, index))

        ends_by_video = {}
        for video, intervals in visual_by_video.items():
            intervals.sort()
            ends = []
            for start, end, _ in intervals:
                if ends and start < ends[-1]:
                    raise ValueError(f"Visual intervals overlap for video_index {video}")
                ends.append(end)
            ends_by_video[video] = ends

        matches = []
        valid_count, retained_count, best_overlap_sum = 0, 0, 0.0
        for speech_index, segment in enumerate(sample[self.speech_field] or []):
            video, start, end = _interval(segment, video_count, self.speech_field, speech_index)
            transcript = segment["text"] or ""
            if not transcript.strip():
                continue
            valid_count += 1
            # Preserve decimal millisecond boundaries when subtracting adjacent timestamps.
            duration = Decimal(str(end)) - Decimal(str(start))
            intervals = visual_by_video.get(video, ())
            index = bisect_right(ends_by_video.get(video, ()), start)
            best_overlap = 0.0
            match_count = len(matches)
            while index < len(intervals) and intervals[index][0] < end:
                visual_start, visual_end, visual_index = intervals[index]
                overlap_start, overlap_end = max(start, visual_start), min(end, visual_end)
                overlap = Decimal(str(overlap_end)) - Decimal(str(overlap_start))
                ratio = float(overlap / duration)
                best_overlap = max(best_overlap, ratio)
                if ratio >= self.min_speech_overlap:
                    matches.append(
                        {
                            "video_index": video,
                            "speech_index": speech_index,
                            "visual_index": visual_index,
                            "start_ms": overlap_start,
                            "end_ms": overlap_end,
                            "text": transcript,
                            "speech_overlap_ratio": ratio,
                        }
                    )
                index += 1
            retained_count += len(matches) > match_count
            best_overlap_sum += best_overlap

        sample[self.output_field] = {
            "matches": matches,
            "valid_segment_count": valid_count,
            "retained_segment_count": retained_count,
            "retention_rate": retained_count / valid_count if valid_count else None,
            "mean_best_overlap_ratio": best_overlap_sum / valid_count if valid_count else None,
        }
        return sample
