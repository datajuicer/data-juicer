from math import isfinite

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("video_prediction_window_quality_mapper")
class VideoPredictionWindowQualityMapper(Mapper):
    """Measure temporal continuity of video prediction windows.

    Use the timestamps from video_prediction_window_mapper to report
    missing timestamps, temporal order, and interval variation.
    """

    def __init__(
        self, windows_field: str = "video_prediction_windows", output_field: str = "video_window_quality", **kwargs
    ):
        """
        :param windows_field: Prediction window records.
        :param output_field: Per-window timestamp quality metrics.
        """
        super().__init__(**kwargs)
        if windows_field == output_field:
            raise ValueError("Input and output fields must differ")
        self.windows_field = windows_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        i, f = Value("int64"), Value("float64")
        return {
            self.output_field: List(
                {
                    "window_index": i,
                    "video_index": i,
                    "missing_timestamp_count": i,
                    "non_increasing_count": i,
                    "valid": Value("bool"),
                    "duration_seconds": f,
                    "mean_interval_seconds": f,
                    "max_interval_seconds": f,
                    "max_interval_deviation_seconds": f,
                    "prediction_gap_seconds": f,
                }
            )
        }

    def process_single(self, sample):
        result = []
        for index, window in enumerate(sample[self.windows_field] or []):
            history, future = window["history_frames"], window["future_frames"]
            timestamps = []
            for frame in history + future:
                value = frame.get("timestamp_seconds")
                timestamps.append(value if type(value) in (int, float) and isfinite(value) else None)
            missing = timestamps.count(None)
            intervals = [
                end - start for start, end in zip(timestamps, timestamps[1:]) if start is not None and end is not None
            ]
            non_increasing = sum(gap <= 0 for gap in intervals)
            valid = bool(history and future and not missing and not non_increasing)
            mean = sum(intervals) / len(intervals) if valid else None
            result.append(
                {
                    "window_index": index,
                    "video_index": window["video_index"],
                    "missing_timestamp_count": missing,
                    "non_increasing_count": non_increasing,
                    "valid": valid,
                    "duration_seconds": timestamps[-1] - timestamps[0] if valid else None,
                    "mean_interval_seconds": mean,
                    "max_interval_seconds": max(intervals) if valid else None,
                    "max_interval_deviation_seconds": max(abs(gap - mean) for gap in intervals) if valid else None,
                    "prediction_gap_seconds": intervals[len(history) - 1] if valid else None,
                }
            )
        sample[self.output_field] = result
        return sample
