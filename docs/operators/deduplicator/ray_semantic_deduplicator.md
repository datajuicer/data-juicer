# ray_semantic_deduplicator

Remove near-duplicates across Ray Data blocks using cosine similarity. Each run uses a vector column or encodes one modality. Input position breaks priority ties. Ray may return blocks in a different order.

使用余弦相似度跨 Ray Data 数据块去重。每次运行读取已有向量，或对一种模态编码。优先级相同时保留输入靠前的样本。Ray 返回的数据块顺序可能改变。

## Precomputed vectors / 使用已有向量

Save these rows in `samples.jsonl`. Rows 1 and 3 survive with their original fields. No encoder is loaded.

将以下样本保存到 `samples.jsonl`。无需加载模型，输出保留第 1 和第 3 行的全部原始字段。

```jsonl
{"id":1,"features":{"vector":[1,0]}}
{"id":2,"features":{"vector":[2,0]}}
{"id":3,"features":{"vector":[0,1]}}
```

```yaml
executor_type: ray
dataset_path: samples.jsonl
export_path: deduplicated.jsonl
text_keys: []
process:
  - ray_semantic_deduplicator:
      embedding_key: features.vector
      accelerator: cpu
      keep_method: first
```

## Encoding and priority / 编码与保留策略

Omit `embedding_key` to use MiniLM for `text` or CLIP for `image` or `video`. The [standalone operator](semantic_deduplicator.md) describes model options, pooling and frame sampling. Missing, zero and nonfinite vectors survive. Valid dimensions must agree. With `skip_op_error: true`, a failed encoder batch survives intact.

省略 `embedding_key` 时，默认使用 MiniLM 编码文本，使用 CLIP 编码图像或视频。模型、池化和视频采帧参数与[单机算子](semantic_deduplicator.md)一致。缺失、全零或非有限向量会保留，有效向量维度必须相同。启用跳过错误后，编码失败的整批样本都会保留。

Drop a row if **any** higher-priority row in its cluster reaches similarity `1 - eps`, even if that row was dropped. The default threshold is 0.95. Zero epsilon allows 0.000001 roundoff. Choose `farthest` (default), `centroid` (closest), `first` or `quality_score` (highest finite value at `quality_score_key`).

若同簇内任一优先级更高的样本达到相似度阈值，即使该样本也已被去除，当前样本仍会被去除。默认阈值为 0.95。默认优先保留离中心最远的样本，也可选择最近、输入靠前或质量分数最高的样本。

## Ray resources and scale / Ray 资源与规模

- In `ray` and `ray_partitioned`, reserve GPU resources for the operator. Each CUDA actor requests `num_gpus` (default one), and fitting multiple centroids requires one whole GPU. Set `accelerator: cpu` for CPU execution. Each invocation compares only its own input partition.
- One cluster compares every valid pair. Increase `num_clusters` to distribute comparisons. Fitting uses at most `centroid_sample_size` (200,000) vectors. Each group must fit on a worker. `max_cluster_size` triggers one extra clustering pass after grouping, without a hard size guarantee. Splits can miss cross-cluster duplicates. `block_size` bounds each similarity tile.
- The driver holds the centroid sample and dropped row IDs. If `work_dir` is set, use shared storage and retain the Parquet files under `.tmp` until lazy results have been consumed.

在 Ray 和分区模式下请预留 GPU。每个 CUDA actor 默认占一张卡，多簇拟合需要一张完整的卡。可指定 CPU 执行。每次调用只比较本次输入内的样本，分区之间不会互相去重。

单簇比较所有有效向量。增加簇数可分散计算，拟合最多使用 20 万个向量（默认值）。单个簇需能装入工作进程内存。超过 `max_cluster_size` 时再聚类一次，无法保证子簇大小，跨簇重复可能漏检。`block_size` 限制相似度矩阵分块大小。驱动进程保存拟合样本及待删除的行号。设置 `work_dir` 时请使用共享存储，待结果读取完毕后再清理 `.tmp` 下的 Parquet 文件。

[Source / 源码](../../../data_juicer/ops/deduplicator/ray_semantic_deduplicator.py) · [Tests / 测试](../../../tests/ops/deduplicator/test_ray_semantic_deduplicator.py) · [Operators / 算子列表](../../Operators.md)
