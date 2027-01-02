# ray_audio_overlap_deduplicator

Detects time-shifted audio excerpts across Ray blocks and audits their aligned spans.

A recording in one block can contain a clip in another. Ray workers extract spectral landmarks,
vote on time offsets and verify continuous matches on CPU. The smallest `order_key` has priority,
so shuffling blocks does not change which recording owns a match. The default `audit` action keeps
every row.

检测不同 Ray 数据块中存在时间偏移的相同音频片段，记录两段音频中的对应时间范围。

工作进程在 CPU 上提取频谱特征，按时间偏移投票并验证连续重叠区间。算子按 `order_key` 升序确定来源，
数据块顺序不影响结果。默认的 `audit` 模式保留全部样本。仅当一条较早且仍保留的来源音频覆盖目标音频达到指定比例时，
`remove` 才会移除只含该目标音频的行。无音频或含多条音频的行始终保留，原始文件不会被修改。

Type 算子类型: **deduplicator**

Tags 标签: cpu, audio, ray

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|---|---|---|---|
| `order_key` | str | `__dj__uid` | Required input column with unique, non-null integers or strings of one type. Lower values come first. |
| `action` | str | `audit` | Keep all rows with `audit`, or filter eligible rows with `remove`. |
| `audit_field` | str or null | `audio_overlap_audit` | Audit column to add or replace. Set to null to disable. |
| `source_id_key` | str or null | `null` | Column holding the original source identifier. |
| `sample_rate` | int | `8000` | Mono analysis rate in Hz. Must cover the 300–3500 Hz analysis band. |
| `n_fft` | int | `512` | Hann window size in samples, at most 8192. |
| `hop_length` | int | `256` | Samples per frame step, at most `n_fft`. |
| `min_overlap_seconds` | float | `10.0` | Minimum verified continuous overlap. |
| `min_full_coverage_ratio` | float | `0.95` | Minimum fraction of the target covered by one retained source for removal. |
| `silence_rms_threshold` | float | `0.001` | Absolute frame RMS floor, combined with a track-relative floor. |
| `max_landmark_df` | int or null | `null` | Suppress landmarks found in more than this many tracks. Overrides the automatic cap. |
| `max_landmark_df_ratio` | float | `0.10` | The automatic cap is `max(20, ceil(ratio * track_count))`. |
| `min_matched_landmarks` | int | `10` | Minimum distinct aligned anchor pairs per region. |
| `max_gap_seconds` | float | `3.0` | Split regions at longer gaps between matched anchors. |
| `offset_tolerance_frames` | int | `2` | Frame jitter allowed on either side of an offset. |
| `min_spectral_correlation` | float | `0.50` | Minimum mean temporal correlation of active frequency bands. |
| `max_candidates_per_target` | int | `32` | Maximum earlier tracks verified per target track. |
| `num_partitions` | int | `16` | Number of landmark shards and target vote buckets, from 1 to 4096. |
| `num_workers` | int or null | `null` | Concurrent Ray tasks per stage. Falls back to a positive `num_proc`, then the cluster CPU count. |
| `audio_key` | str | `audios` | Common operator option naming the list of audio items in each row. |

The order column must differ from the audio column. Use the order column as `source_id_key`
to record the original key in each match. A separate source ID column may contain nulls.
Choose an `audit_field` distinct from the audio, order and source ID columns.

## 📊 Effect demonstration 效果演示

Each audio item can be a path, a dictionary with `path`, or a decoded dictionary with
`array` and `sampling_rate`. All workers need access to the files they read. PCM WAV uses
Python and NumPy. Other formats require a decoder supported by Data-Juicer's `load_audio`.

```yaml
executor_type: ray
process:
  - ray_audio_overlap_deduplicator:
      order_key: id
      source_id_key: id
      action: audit
      num_workers: 4
```

Suppose `clip.wav` is a 13-second excerpt starting 5 seconds into `recording.wav`.
The recording has the smaller ID even though it appears in the second block.

```python
import ray
import ray.data

from data_juicer.core.data.ray_dataset import RayDataset
from data_juicer.ops.deduplicator import RayAudioOverlapDeduplicator

ray.init()
try:
    data = ray.data.from_items([
        {"id": 20, "audios": ["clip.wav"]},
        {"id": 10, "audios": ["recording.wav"]},
    ], override_num_blocks=2)
    op = RayAudioOverlapDeduplicator(order_key="id", source_id_key="id")
    result = RayDataset(data, auto_op_parallelism=False).process([op])
    for row in result.data.take(2):
        print(row["id"], row["audio_overlap_audit"]["matches"])
    print(op.last_run_stats)
finally:
    ray.shutdown()
```

The clip's match should report `source_doc_idx` 0 (zero-based rank in ascending key order),
`source_doc_id` 10, `source_start_sec` near 5 and `target_start_sec` near 0.
The signed `offset_sec` equals target time minus source time, about −5 seconds here.
Each match also records both audio indices, end times, overlap duration, target coverage,
matched landmark count and spectral correlation. The operator maps the audit and keep
decisions back to the original rows without sorting the output by key.

Review `audio_count`, `matches`, `removed_eligible` and `suppressed_counts` before enabling
`action: remove`. Removal requires a single-audio row and one earlier **retained** source
covering at least `min_full_coverage_ratio` of that audio. For example, a 12-second match
in a 24-second target stays under the default policy. A removed source cannot authorize
another removal. Files on disk are never changed.

### Distributed execution 分布式执行

Workers keep decoded waveforms off the driver. They shuffle landmark postings and offset
votes, then fetch compact fingerprints only for tracks in the top candidates of each target.
The driver holds row keys, counts, optional source IDs, bounded candidates and verified
matches for the global decision. More partitions can reduce sort memory per worker, at the
cost of more tasks and object references.

`max_candidates_per_target` bounds verification for each target track. Common landmarks
are suppressed before voting. Both controls can hide true matches in repetitive audio.
Inspect `suppressed_counts.candidate_truncations` per row and `last_run_stats` for
`truncated`, `candidate_truncations`, silence, repetitive and ubiquitous suppression,
partition skew, fetched track count and stage timings. Shuffle byte counts measure logical
payloads, excluding Ray overhead. Speed or pitch changes can prevent constant-offset matches.

解码后的波形始终在工作进程中处理。算子只为入选的候选对按需获取紧凑指纹，按稳定键的全局排名将结果写回原行。
重复内容较多时，常见特征抑制和候选数量上限可能降低召回率。可查看每行的
`suppressed_counts.candidate_truncations` 和全局的 `last_run_stats["truncated"]`。

## 🔗 related links 相关链接

- [Standalone operator 单机算子](audio_overlap_deduplicator.md)
- [Source code 源代码](../../../data_juicer/ops/deduplicator/ray_audio_overlap_deduplicator.py)
- [Fingerprint kernel 指纹计算](../../../data_juicer/ops/deduplicator/_audio_overlap_fingerprint.py)
- [Unit tests 单元测试](../../../tests/ops/deduplicator/test_ray_audio_overlap_deduplicator.py)
- [Return to operator list 返回算子列表](../../Operators.md)
