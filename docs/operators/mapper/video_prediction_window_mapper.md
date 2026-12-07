# video_prediction_window_mapper

Builds training windows for video prediction. Each window pairs observed frames with future target frames from the same source video.

从普通视频构建时序预测训练窗口。每个窗口包含同一视频的历史观测帧和未来目标帧。算子只输出帧引用，训练时可按原视频和帧索引加载图像。

## Parameters 参数

| Parameter | Default | Description |
|---|---|---|
| `video_key` | `videos` | Input column containing a list of video paths or encoded video bytes. |
| `history_length` | `4` | Number of history frames in each window. |
| `prediction_length` | `4` | Number of future target frames in each window. |
| `frame_step` | `1` | Index distance between consecutive selected frames, including at the history/target boundary. |
| `stride` | `4` | Index distance between consecutive candidate window starts. |
| `max_gap_seconds` | `null` | Optional inclusive limit on the elapsed time between consecutive selected frames. When set, windows with missing or decreasing timestamps are also skipped. |
| `output_field` | `video_prediction_windows` | Top-level column receiving the list of frame windows. |

## Example 示例

Given a row such as `{"videos": ["walk.mp4"]}`, the recipe reads the first video stream.

```yaml
dataset_path: videos.jsonl
export_path: windows.parquet
text_keys: []
process:
  - video_prediction_window_mapper:
      history_length: 2
      prediction_length: 1
      frame_step: 2
      stride: 4
```

For a video at 10 FPS starting at timestamp zero, the first window looks like this.

```json
{
  "video_index": 0,
  "history_frames": [
    {"frame_index": 0, "timestamp_seconds": 0.0},
    {"frame_index": 2, "timestamp_seconds": 0.2}
  ],
  "future_frames": [
    {"frame_index": 4, "timestamp_seconds": 0.4}
  ]
}
```

`video_index` is the position in the input video list. `frame_index` is the zero-based decoded frame index within that video. `timestamp_seconds` uses the source presentation timestamp and may be `null` when unavailable. Frame-based sampling preserves the source timing for variable-frame-rate videos.

The mapper keeps the input row and video sources. Each video starts its own sequence of candidate windows. Only complete windows are emitted, so a row with no videos or videos shorter than the requested window receives an empty list. Store the source videos alongside datasets that reference them so training can retrieve the frames.

- [Source code 源码](../../../data_juicer/ops/mapper/video_prediction_window_mapper.py)
- [Tests 测试](../../../tests/ops/mapper/test_video_prediction_window_mapper.py)
