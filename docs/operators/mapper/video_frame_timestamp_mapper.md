# video_frame_timestamp_mapper

Extract decoded frame timestamps and keyframe flags from videos.

提取视频解码帧的时间戳和关键帧标记。

Frame indices refer to decoded presentation order and restart for each video. Timestamps use PTS and the frame time base, in seconds, and are null if missing. The operator supports video paths and bytes, keeping the source videos so downstream temporal sampling can use these references.

## Example

Input JSONL row:

```json
{"videos": ["example.mp4"]}
```

For a four-frame video starting at 0 seconds and encoded at 4 fps, the frame timestamps are 0, 0.25, 0.5, and 0.75 seconds.

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - video_frame_timestamp_mapper:
      output_field: "video_frame_timestamps"
```

- [Source code](../../../data_juicer/ops/mapper/video_frame_timestamp_mapper.py)
- [Tests](../../../tests/ops/mapper/test_video_frame_timestamp_mapper.py)
- [Operator list](../../Operators.md)
