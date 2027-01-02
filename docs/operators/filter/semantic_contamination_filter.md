# semantic_contamination_filter

Detect benchmark overlap in text, images, video frames or precomputed embeddings.

The operator compares each sample to external evaluation records and reports the closest benchmark and record ID. Start with `audit_only: true` and inspect both hits and near misses before choosing thresholds. A similar sample may be a different problem with the same wording or an image with the same layout.

检测文本、图像、视频帧或预计算向量与评测集的重合。算子记录最近邻的评测集名称和样本编号。建议先开启 `audit_only`，查看命中样本和阈值附近的未命中样本，再决定过滤阈值。相似的题目措辞或图像布局也可能造成误报。

**Type 算子类型** filter

**Tags 标签** multimodal, gpu, hf

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|---|---|---|---|
| `eval_datasets` | str, list or dict | null | Reference file, paths or benchmark name to path mapping. 文件路径、路径列表或名称到路径的映射。 |
| `modality` | str | text | Choose text, embedding, image or video. 每次选择一种模态。 |
| `model_path` | str | null | Text or vision encoder. Omit for supplied vectors or pHash alone. 编码器名称或路径。 |
| `embedding_key`, `benchmark_embedding_key` | str | null | Dotted vector fields. Reference defaults to query key. 支持点分隔路径。 |
| `benchmark_id_key` | str | id | Missing IDs use benchmark name and zero-based row number. 缺失时使用评测集名称和从零开始的行号。 |
| `benchmark_text_key`, `benchmark_image_key`, `benchmark_video_key` | str | text, images, videos | Reference fields. Query fields use the standard operator keys. 评测集字段，待测数据使用通用算子字段。 |
| `index_path`, `rebuild_index` | str, bool | null, false | Reuse a saved index or rebuild from sources. 复用索引或重新构建。 |
| `index_dtype` | str | float32 | Store vectors as float32 or float16. 检索时使用单精度。 |
| `similarity_threshold` | float | 0.85 | Cosine scores at or above this value are hits. 余弦相似度达到阈值即命中。 |
| `pooling`, `max_length` | str, int | mean, 512 | Masked mean or cls, with token truncation. 掩码均值或首标记池化及截断长度。 |
| `encode_batch_size`, `block_size` | int | 32, 2048 | Encoder batch and search tile sizes. 编码批大小与检索分块大小。 |
| `max_gpu_index_bytes` | int | 2147483648 | Stage the index on GPU within this budget. Zero streams tiles. 设为零时逐块传输。 |
| `enable_phash_prefilter`, `phash_threshold` | bool, int | true, 6 | Visual Hamming distance at most this value is a hit. 视觉哈希汉明距离上限。 |
| `refine_with_embedding` | bool | false | Verify hash hits with a vision model. 用视觉模型复核。 |
| `image_aggregation`, `video_aggregation` | str | max | max or avg of valid per-image or per-frame nearest scores. 对有效图像或帧的最近邻得分取最大值或均值。 |
| `video_frame_sampling_method`, `video_frame_num` | str, int | uniform, 3 | uniform uses the requested count. all_keyframes extracts every keyframe. 均匀采样指定帧数或提取所有关键帧。 |
| `trust_remote_code`, `audit_only` | bool | false, false | Allow custom model code or retain every row respectively. 允许自定义模型代码、仅审计。 |

Use local JSONL, JSON, TXT (one text per line), their gzip variants or Parquet. For multiple files with the same stem, assign distinct names. Use paths accessible to the worker for media. An existing index takes precedence over input files. Set `rebuild_index: true` when references, encoders or preprocessing change. Missing references without a saved index leave samples untouched except for default stats.

支持本地 JSONL、JSON、TXT（每行一段文本）、对应的 gzip 文件以及 Parquet。同名文件请显式命名，媒体路径需对执行进程可见。已有索引优先，更新评测集、模型或预处理方式后请重建。未配置参考数据或可用索引时保留样本并写入默认统计值。

## 📊 Effect demonstration 效果演示

Save the following single reference as `exam.jsonl`. 将以下参考样本保存到 `exam.jsonl`。

```json
{"id": 7, "v": [1, 0]}
```

```yaml
process:
  - semantic_contamination_filter:
      modality: embedding
      embedding_key: v
      eval_datasets:
        exam: exam.jsonl
      audit_only: true
```

| Input 输入 | Score 得分 | Benchmark 评测集 | ID 编号 | Stage 阶段 | Kept with audit off 关闭审计后保留 |
|---|---:|---|---|---|---|
| `{"v":[2,0]}` | 1.0 | exam | "7" | embedding | No 否 |
| `{"v":[0,1]}` | 0.0 | exam | "7" | none | Yes 是 |
| `{"v":[]}` | 0.0 | "" | "" | none | Yes 是 |

The four fields under `__dj__stats__` use the prefix `semantic_contamination_` and suffixes `score`, `matched_benchmark`, `matched_id`, `match_stage`. Override them with `score_key`, `matched_benchmark_key`, `matched_id_key` and `match_stage_key`. Complete cached stats bypass scoring. Use distinct keys for successive runs or clear old results when changing thresholds. Enable `keep_stats_in_res_ds` to retain these fields in exported rows.

上述四个字段默认带有 `semantic_contamination_` 前缀。已缓存完整统计结果的样本会跳过计算。串联多个算子时请使用不同的字段名，修改阈值后请清除旧结果。开启 `keep_stats_in_res_ds` 可在导出数据中保留统计信息。

For visual inputs, max mode accepts a pHash hit immediately unless refinement is enabled. A miss continues to the configured vision model. With avg and a vision model, every image or frame goes through that model. Hash-only scores use `1 - distance / 64`. Flat images have no usable hash. For averages, the ID identifies the strongest individual match. Only stages `phash` and `embedding` trigger removal.

视觉输入使用 max 且未开启复核时，哈希命中可跳过模型推理，未命中则继续用已配置的模型检索。使用 avg 且配置了模型时，所有图像或帧都会经过模型。纯哈希模式使用 `1 - 汉明距离 / 64`，纯色图像没有有效哈希。平均得分对应的编号来自单项得分最高的参考样本。仅 `phash` 和 `embedding` 阶段会触发过滤。
