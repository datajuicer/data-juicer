# semantic_deduplicator

Remove near-duplicates by comparing text, image or video embeddings. Each run uses one modality or a column of precomputed vectors. Rows stay in input order.

根据向量之间的余弦相似度去除语义重复样本。每次运行选择文本、图像或视频中的一种，也可直接使用已有向量。保留的样本按输入顺序输出。

## Precomputed vectors / 使用已有向量

Save these rows in `samples.jsonl`. The first two vectors point in the same direction. With `keep_method: first`, rows 1 and 3 survive and retain their original vectors.

将以下样本保存到 `samples.jsonl`。前两个向量方向相同，按输入顺序优先保留第一个。输出包括第 1 和第 3 行及其原始向量。

```jsonl
{"id":1,"features":{"vector":[1,0]}}
{"id":2,"features":{"vector":[2,0]}}
{"id":3,"features":{"vector":[0,1]}}
```

```yaml
dataset_path: samples.jsonl
export_path: deduplicated.jsonl
text_keys: []
process:
  - semantic_deduplicator:
      embedding_key: features.vector
      keep_method: first
      eps: 0.05
      accelerator: cpu
```

## Encoding / 生成向量

Omit `embedding_key` to encode the selected field in batches. Install the relevant optional model and media dependencies. CUDA is preferred when available. Set `accelerator: cpu` for CPU execution. Set `batch_size` for encoder batches independently of comparison tiles.

不指定 `embedding_key` 时，算子会批量编码所选字段。需要相应的模型和媒体依赖。优先使用可用的 GPU，也可指定 CPU。编码批量大小与相似度计算的分块大小相互独立。

| Modality / 模态 | Input / 输入 | Defaults / 默认设置 |
|---|---|---|
| `text` | `text` string | `sentence-transformers/all-MiniLM-L6-v2`, `max_length: 512`, masked mean pooling or optional `pooling_method: cls` |
| `image` | `images` paths or `image_bytes` lists | `openai/clip-vit-base-patch32`, bytes take priority per slot |
| `video` | `videos` paths | Same CLIP model, `frame_sampling_method: all_keyframes` or `uniform` with `frame_num: 3` |

```yaml
dataset_path: videos.jsonl
export_path: unique_videos.jsonl
text_keys: []
process:
  - semantic_deduplicator:
      modality: video
      frame_sampling_method: uniform
      frame_num: 3
      batch_size: 8
      num_proc: 1
      keep_method: first
```

Override the encoder with `model_name_or_path` and optional `model_params`. Remote model code is disabled by default. Projected model features take precedence over hidden-state pooling. Images or frames are individually normalized, averaged per row and normalized again. Empty inputs, zero vectors and nonfinite vectors are kept. Valid vectors must have the same dimension. Set `skip_op_error: false` to raise on encoder or decode errors. When enabled, a failed batch is kept without deduplication.

可以指定模型路径和加载参数。图像或视频帧的向量分别归一化，按样本取平均后再次归一化。无有效向量的样本会保留。有效向量的维度必须一致。启用跳过错误时，编码失败的整批样本都会保留。

## Selection and scale / 保留策略与规模

- Drop a row when **any** higher-priority row in its cluster has cosine similarity at least `1 - eps`, even if that earlier row was dropped. The default `eps: 0.05` means 0.95 similarity. Zero allows a rounding tolerance of 0.000001. Calibrate on labeled examples before processing a large corpus.
- `farthest` (default) prefers rows farthest from the centroid. `centroid` prefers the closest. `first` uses input order. `quality_score` requires `quality_score_key`, which supports dotted paths. Higher finite scores win. Missing or nonfinite scores rank last. Input position breaks ties.
- `num_clusters: 1` compares all valid pairs. More spherical k-means clusters (`seed: 42`, `kmeans_max_iter: 20`) reduce work but may miss duplicates in different clusters. Comparison memory is bounded by tiles of `block_size: 2048` per side. The standalone operator still holds embeddings in memory and time is quadratic within a cluster.

若同簇中任一优先级更高的样本达到相似度阈值，当前样本就会被去除，即使前者也被去除。默认优先保留离簇中心最远的样本，也可选择最近、输入靠前或质量分数较高的样本。优先级相同时按输入顺序决定。单簇比较全部有效样本。多簇能减少计算量，但可能漏掉跨簇重复。分块限制了相似度矩阵占用的内存，仍需在内存中保存向量。

[Source / 源码](../../../data_juicer/ops/deduplicator/semantic_deduplicator.py) · [Tests / 测试](../../../tests/ops/deduplicator/test_semantic_deduplicator.py) · [Operators / 算子列表](../../Operators.md)
