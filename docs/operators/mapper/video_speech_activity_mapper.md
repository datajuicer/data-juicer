# video_speech_activity_mapper

Compute speech and unannotated time intervals in each video.

计算每个视频的语音和未标注时间区间。

Provide durations from metadata and timestamped speech annotations in milliseconds. Intervals are half-open and must lie within the corresponding video. Overlapping/touching annotations merge before measuring coverage. Unannotated spans are the complement of supplied annotations; they may contain speech missing from ASR. This operator does not perform speech recognition.

## Example

Input JSONL row:

```json
{"videos": ["a.mp4", "b.mp4", "c.mp4"], "video_durations_ms": [100, 50, 0], "speech_segments": [{"video_index": 0, "start_ms": 30, "end_ms": 70}, {"video_index": 0, "start_ms": 10, "end_ms": 40}, {"video_index": 0, "start_ms": 70, "end_ms": 80}]}
```

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - video_speech_activity_mapper:
      speech_field: "speech_segments"
      duration_field: "video_durations_ms"
      output_field: "speech_activity"
```

- [Source code](../../../data_juicer/ops/mapper/video_speech_activity_mapper.py)
- [Tests](../../../tests/ops/mapper/test_video_speech_activity_mapper.py)
- [Operator list](../../Operators.md)
