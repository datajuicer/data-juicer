# video_prediction_window_quality_mapper

Measure temporal continuity of video prediction windows.

测量视频预测窗口的时间连续性。

Run after video_prediction_window_mapper. Measurements cover the history and future frame sequence in order, including their boundary. A valid window has both frame groups, finite timestamps, and strictly increasing time. Missing timestamps or non-increasing adjacent timestamps cause duration and interval metrics to be null. Interval deviation measures the largest absolute difference from the mean selected-frame interval.

## Example

Input JSONL row:

```json
{"video_prediction_windows": [{"video_index": 0, "history_frames": [{"timestamp_seconds": 0}, {"timestamp_seconds": 1}], "future_frames": [{"timestamp_seconds": 3}, {"timestamp_seconds": 4}]}, {"video_index": 1, "history_frames": [{"timestamp_seconds": 0}, {"timestamp_seconds": null}], "future_frames": [{"timestamp_seconds": 4}]}]}
```

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - video_prediction_window_quality_mapper:
      windows_field: "video_prediction_windows"
      output_field: "video_window_quality"
```

- [Source code](../../../data_juicer/ops/mapper/video_prediction_window_quality_mapper.py)
- [Tests](../../../tests/ops/mapper/test_video_prediction_window_quality_mapper.py)
- [Operator list](../../Operators.md)
