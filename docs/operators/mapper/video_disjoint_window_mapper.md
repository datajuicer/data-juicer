# video_disjoint_window_mapper

Select a maximum set of non-overlapping prediction windows per video.

按视频选出数量最多且帧区间互不重叠的预测窗口。

## Usage

Read history and future references from video_prediction_window_mapper. Treat the entire span from the first history frame to the last target as occupied, including skipped frames. Select the earliest finishing compatible interval per video to maximize the number retained. Break equal-end ties by source order. Return references in original input order. Video indices are local to a row.

Example input row

```json
{"video_prediction_windows":[{"video_index":0,"history_frames":[{"frame_index":0}],"future_frames":[{"frame_index":5}]},{"video_index":0,"history_frames":[{"frame_index":1}],"future_frames":[{"frame_index":2}]},{"video_index":0,"history_frames":[{"frame_index":3}],"future_frames":[{"frame_index":4}]}]}
```

```yaml
process:
  - video_disjoint_window_mapper:
      windows_field: "video_prediction_windows"
      output_field: "disjoint_windows"
      gap_frames: 0
```

The example retains windows 1 and 2. Selecting the longer window 0 would exclude both.

- [Source code](../../../data_juicer/ops/mapper/video_disjoint_window_mapper.py)
- [Tests](../../../tests/ops/mapper/test_video_disjoint_window_mapper.py)
- [Operator list](../../Operators.md)
