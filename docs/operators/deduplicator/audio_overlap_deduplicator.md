# audio_overlap_deduplicator

Detects time-shifted audio excerpts across samples and audits their aligned spans.

An earlier recording may contain all or part of a later clip. The operator pairs spectral peaks,
votes on the relative time shift and checks that matched anchors form a continuous region with
correlated frequency-band envelopes. It runs on CPU in the standalone executor.
The default `audit` mode keeps every row and reports timestamps for each verified match.

检测不同样本间存在时间偏移的相同音频片段，记录两段音频中的对应时间范围。

算子对频谱峰值配对，根据相对时间偏移投票，再通过连续匹配点和分频带能量包络的相关性验证重叠区间。
仅支持单机 CPU 执行。默认的 `audit` 模式保留全部样本。`remove` 模式仅在较早且已保留的样本覆盖目标音频达到指定比例时，
才会移除仅含一条音频的目标行。无音频或含多条音频的行始终保留，原始音频文件不会被修改或删除。

Type 算子类型: **deduplicator**

Tags 标签: cpu, audio

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|---|---|---|---|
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
| `num_index_partitions` | int | `16` | Number of posting partitions and vote buckets sorted separately. |
| `temp_dir` | str or null | `null` | Existing scratch parent directory. Defaults to the system temporary directory. |

## 📊 Effect demonstration 效果演示

Each row supplies a list in `audios`, or in the column selected by the common `audio_key` option.
Entries can be local paths, dictionaries with `path`, or decoded dictionaries with `array` and
`sampling_rate`. Standard PCM WAV works with Python and NumPy. Other formats need a working
audio decoder supported by Data-Juicer's `load_audio`.

```yaml
process:
  - audio_overlap_deduplicator:
      action: audit
      source_id_key: id
```

For example, suppose `clip.wav` is a 13-second excerpt starting 5.317 seconds into
`recording.wav`. The second row should have a match with `source_doc_idx` 0,
`source_doc_id` "session", `source_start_sec` near 5.317, `target_start_sec` near 0 and
`target_coverage` near 1. The signed `offset_sec` is **target time minus source time**,
approximately −5.317 seconds. Timing is estimated at the analysis frame resolution.

```python
from data_juicer.core.data import NestedDataset
from data_juicer.ops.deduplicator import AudioOverlapDeduplicator

data = NestedDataset.from_list([
    {"id": "session", "audios": ["recording.wav"]},
    {"id": "excerpt", "audios": ["clip.wav"]},
])
op = AudioOverlapDeduplicator(source_id_key="id", num_proc=1)
audited = op.run(data)
print(audited[1]["audio_overlap_audit"]["matches"])
print(op.last_run_stats)

# After reviewing the audit, opt in to filtering eligible rows.
filtered = AudioOverlapDeduplicator(action="remove", num_proc=1).run(data)
```

In `remove` mode, the operator scans in input order. A single-audio row can be removed only
if one earlier **retained** row covers enough of its track. Coverage is the verified duration
divided by the target's original duration. For example, a 12-second match in a 24-second
target has roughly 50% coverage and stays under the default policy. Rows with zero or multiple
tracks always stay. No source files are modified.

### Audit fields 审核字段

- `audio_count` and `removed_eligible` describe the row and the eligibility decision in the selected mode.
- `matches` records original zero-based source row and audio indices, target audio index, optional source
  ID, both start and end times, signed offset, overlap duration in seconds, target coverage, matched
  anchor count and spectral correlation. A match can be reported even when its source cannot authorize removal.
- `suppressed_counts` totals silent frames, repetitive postings, postings discarded for ubiquitous
  landmarks and candidate truncations across the row's tracks. Run-level `last_run_stats` distinguishes
  distinct ubiquitous keys from discarded postings and reports index and scratch byte counts.

Scratch space holds fingerprints, postings and candidate votes until the run ends. A larger partition
count reduces typical sort memory. Highly repetitive material can generate many votes or lose matches
to suppression and candidate caps. Inspect the audit before filtering. Time stretching, pitch changes
and large edits can prevent a constant-offset match.

## 🔗 related links 相关链接

- Avery Li-Chun Wang, *An Industrial-Strength Audio Search Algorithm*, ISMIR 2003.
- [source code 源代码](../../../data_juicer/ops/deduplicator/audio_overlap_deduplicator.py)
- [fingerprint kernel 指纹计算](../../../data_juicer/ops/deduplicator/_audio_overlap_fingerprint.py)
- [unit test 单元测试](../../../tests/ops/deduplicator/test_audio_overlap_deduplicator.py)
- [Return operator list 返回算子列表](../../Operators.md)
