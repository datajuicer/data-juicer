# video_fps_filter

Filter samples using the average frame rate reported in video stream metadata. The filter reads metadata without decoding frames and records one value per video in `video_fps`, in input order. For a variable-frame-rate stream the reported average says nothing about individual frame intervals.

按视频流元数据中的平均帧率筛选样本。算子只读取元数据，按视频输入顺序将帧率写入 `video_fps`。可变帧率视频使用流报告的平均值。

| Parameter | Default | Description |
| --- | --- | --- |
| `min_fps` | `0.0` | Lower bound in frames per second. |
| `max_fps` | `sys.maxsize` | Upper bound in frames per second. |
| `any_or_all` | `any` | Match at least one video or require all videos to match. |
| `video_backend` | `ffmpeg` | Select `ffmpeg` (FFprobe) or `av` (PyAV). |

The default bounds are inclusive. `min_closed_interval` and `max_closed_interval` can make the bounds exclusive. A stream with an unknown or zero rate does not match a range. Samples with no videos pass through. Backend errors follow the standard `skip_op_error` setting.

```yaml
process:
  - video_fps_filter:
      min_fps: 24
      max_fps: 60
      any_or_all: all
```

For video-only conversion, use the existing [FFmpeg mapper](../mapper/video_ffmpeg_wrapped_mapper.md) with `filter_name: fps` and `filter_kwargs: {fps: 24}`. To check the output, apply the FPS filter after conversion to rows without precomputed `video_fps` statistics. The standard size and cadence controls remain available through FFmpeg.

[Source](../../../data_juicer/ops/filter/video_fps_filter.py) · [Tests](../../../tests/ops/filter/test_video_fps_filter.py)
