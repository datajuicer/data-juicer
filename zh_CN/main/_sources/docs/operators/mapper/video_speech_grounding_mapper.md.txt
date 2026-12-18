# video_speech_grounding_mapper

Ground timestamped speech in the overlapping visual intervals of each video.

对齐同一视频的语音和画面区间，输出交集、源索引和片段保留率。

## Input and recipe

Each row contains a `videos` list and two annotation lists. `video_index` is the zero-based index into `videos`. Use video-relative milliseconds and half-open intervals `[start_ms, end_ms)`. Visual intervals may be unordered, but intervals for the same video must not overlap.

```json
{"videos":["example.mp4"],"speech_segments":[{"video_index":0,"start_ms":1100,"end_ms":1700,"text":"The drawer opens."}],"visual_intervals":[{"video_index":0,"start_ms":1000,"end_ms":2000}]}
```

```yaml
dataset_path: annotated_videos.jsonl
export_path: grounded_speech.jsonl
text_keys: []
process:
  - video_speech_grounding_mapper:
      speech_field: speech_segments
      visual_field: visual_intervals
      output_field: speech_grounding
      min_speech_overlap: 1.0
```

The example emits one `speech_grounding.matches` entry for `[1100, 1700)` with `speech_index: 0`, `visual_index: 0`, and `speech_overlap_ratio: 1.0`. Time bounds are the exact intersection and can be used to read a clip. The supplied transcript is unchanged. With a threshold below `1.0`, partial overlaps can repeat the full source transcript. Use finer speech annotations when a partial interval needs its own text.

`speech_overlap_ratio` is intersection duration divided by speech duration. `retention_rate` divides the number of retained speech segments by the number of valid, nonblank speech segments. A segment is counted once even if it matches several visual intervals. `mean_best_overlap_ratio` averages each valid segment's best coverage, counting unmatched segments as zero. Both rates are null when there are no valid speech segments. Prepare timestamped ASR output and visual intervals upstream.

- [Source code](../../../data_juicer/ops/mapper/video_speech_grounding_mapper.py)
- [Tests](../../../tests/ops/mapper/test_video_speech_grounding_mapper.py)
- [Operator list](../../Operators.md)
