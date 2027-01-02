# quality_diversity_selector

Select a high-quality, diverse subset using K-Center, Facility Location or D4 in embedding space.
Use existing vectors (Mode A) or compute one vector per row with a Hugging Face encoder (Mode B).
The selector returns the original columns and adds no embeddings or scores.

使用 K-Center、Facility Location 或 D4 在向量空间中选取优质且多样的子集。
可使用已有向量（模式 A），也可用 Hugging Face 模型逐行生成向量（模式 B）。
输出保留原始字段，不额外写入向量或分数。

Type 算子类型: **selector**

Tags 标签: multimodal, gpu, hf, beta

## 🔧 Parameter Configuration 参数配置

| Parameter name 参数名 | Type 类型 | Default 默认值 | Description 说明 |
|---|---|---|---|
| `selection_strategy` | str | `k_center` | k_center, facility_location or d4 / 选择策略 |
| `top_ratio` | float | `None` | fraction to retain, rounded down / 保留比例，向下取整 |
| `topk` | int | `None` | fixed count, exclusive with top_ratio / 保留条数，与 top_ratio 二选一 |
| `embedding_key` | str | `None` | dotted vector field, omit to encode inputs / 向量字段，在线编码时省略 |
| `quality_key` | str | `None` | optional dotted quality field / 可选质量字段 |
| `quality_weight` | float | `0.5` | quality weight from 0 to 1 / 质量权重 |
| `higher_is_better` | bool | `True` | prefer larger scores / 是否偏好高分 |
| `missing_quality_policy` | str | `min` | min, median or drop / 缺失分数处理方式 |
| `invalid_embedding_policy` | str | `tail` | tail, drop or raise / 无效向量处理方式 |
| `modality` | str | `text` | text, image or video / 编码模态 |
| `model_path` | str | `None` | Hugging Face model for encoding / 编码模型路径或名称 |
| `model_params` | dict | `None` | model and processor options / 模型及预处理器参数 |
| `frame_sampling_method` | str | `uniform` | uniform or all_keyframes / 视频采帧方式 |
| `frame_num` | int | `3` | uniform frames per video / 每段视频的均匀采帧数 |
| `num_clusters` | int | `16` | target D4 cluster count / D4 目标簇数 |
| `kmeans_max_iter` | int | `20` | maximum spherical k-means iterations / 球面聚类最大迭代次数 |
| `anchor_size` | int | `None` | facility anchor count, defaults to all / 代表性评估的锚点数，默认全部 |
| `block_size` | int | `2048` | facility tile width and D4 assignment batch size / 相似度分块宽度及聚类批大小 |
| `encode_batch_size` | int | `32` | texts, images or frames per forward pass / 单次编码的文本、图片或帧数 |
| `read_batch_size` | int | `10000` | projected rows per read / 每次读取的行数 |
| `preserve_order` | bool | `True` | restore original input order / 恢复原始输入顺序 |
| `seed` | int | `42` | random seed for initialization and anchor sampling / 初始化与抽取锚点的随机种子 |

Specify exactly one of `topk` and `top_ratio`. The budget is capped at the original row count.
A zero budget preserves the empty schema and skips reads and encoding. Dropping rows can leave fewer than the requested count.
Batch sizes, frame counts, cluster counts, iteration limits and explicit anchor counts must be positive.

`topk` 与 `top_ratio` 必须二选一。预算上限为输入行数。预算为零时保留字段结构，跳过读取与编码。
剔除无效行后结果可能少于预算。各批大小、帧数、簇数、迭代次数和指定的锚点数必须为正整数。

## Mode A · Precomputed embeddings 模式 A · 预计算向量

For a row such as `{"stats":{"embedding":[0.1,0.8],"perplexity":5.4}}`, smaller perplexity is better.
For example, retain a quarter of the input in its original order.

对于上述样本，困惑度越低越好。以下配置按原顺序保留四分之一的数据。

```yaml
process:
  - quality_diversity_selector:
      embedding_key: stats.embedding
      quality_key: stats.perplexity
      higher_is_better: false
      top_ratio: 0.25
      selection_strategy: k_center
```

```python
from data_juicer.ops.selector import QualityDiversitySelector

op = QualityDiversitySelector(
    embedding_key="stats.embedding", quality_key="stats.perplexity",
    higher_is_better=False, top_ratio=0.25, selection_strategy="k_center",
)
subset = op.process(dataset)
```

Vectors must be finite, one-dimensional, equally sized and have L2 norm above `1e-12`.
The first valid vector sets the dimension. `tail` fills spare slots with invalid rows in quality order
(or input order without quality). `drop` excludes them and `raise` reports the first offending row.

向量必须是一维有限数值，长度与首个有效向量一致，且 L2 范数大于 `1e-12`。
`tail` 仅在名额有余时按质量或原顺序补入无效行，`drop` 将其剔除，`raise` 报告首个无效行。

## Mode B · Encode inputs 模式 B · 现场编码

Omit `embedding_key` and supply a compatible encoder and processor. This example uses
a local text model with a tokenizer and a last hidden state. Replace the path with your model directory.

省略 `embedding_key` 并提供匹配的编码器与预处理器。示例使用带分词器且能输出最后一层隐藏状态的本地文本模型，请替换模型目录。

```yaml
process:
  - quality_diversity_selector:
      topk: 500
      modality: text
      model_path: ./models/text-encoder
      selection_strategy: facility_location
      anchor_size: 1024
      encode_batch_size: 16
```

```python
from data_juicer.ops.selector import QualityDiversitySelector

op = QualityDiversitySelector(
    topk=500, modality="text", model_path="./models/text-encoder",
    selection_strategy="facility_location", anchor_size=1024, encode_batch_size=16,
)
subset = op.process(dataset)
```

The default columns are `text`, `images` and `videos`. Set `text_key`, `image_key` or `video_key` to override them.
For images, aligned `image_bytes` entries take precedence over paths. For video, use an image encoder on sampled frames.
Multiple images or frames are averaged per row before L2 normalization. Empty inputs follow the invalid-vector policy.

默认字段为 `text`、`images`、`videos`，可通过对应的 `text_key`、`image_key`、`video_key` 修改。
图片优先读取同位置的 `image_bytes`，视频使用图像编码器处理采样帧。每行多图或多帧向量先取均值再做 L2 归一化。
空输入按无效向量策略处理。

## Strategy and scoring 策略与评分

- **K-Center** favors points far from their closest selected neighbor. Use it to cover outlying regions.
  优先选取距最近已选样本较远的点，适合覆盖边缘区域。
- **Facility Location** greedily increases average positive cosine similarity to the best representative for each anchor.
  Sampling anchors reduces work and changes the objective. 逐步提高各锚点与其最佳代表之间的平均正余弦相似度。抽样锚点可降低计算量，也会改变优化目标。
- **D4** balances quotas across spherical k-means clusters, then favors points far from each centroid.
  用球面聚类均衡分配名额，再优先选取远离簇中心的样本。簇数不保证等于实际语义类别数。

With no `quality_key`, only diversity matters. Otherwise, scalar scores or means of finite sequence elements
are oriented by `higher_is_better` and scaled to [0, 1]. Constant valid scores map to 1. Missing values get
0 (`min`), the normalized median (`median`, 0 if all missing), or are excluded (`drop`).
A weight of 1 ranks valid embeddings by raw quality with missing scores last. Ties follow input order.
Set `preserve_order: false` to see selection priority, followed by any tail rows.

未指定质量字段时仅考虑多样性。指定后按评分方向对标量或序列中有限数值的均值做最小最大归一化。
有效分数相同时均为 1。缺失分数可填 0、填归一化中位数（全部缺失时为 0）或丢弃。
权重为 1 时，有效向量按原始质量排序，缺失分数排在最后，同分保留输入顺序。
设置 `preserve_order: false` 可查看选择优先级，补入行排在末尾。

## Execution and memory 执行与内存

Use the local dataset executor with PyTorch on CPU or CUDA. Ray execution is unsupported.
Only required root columns are read, including sibling fields within the same struct.
All eligible vectors must fit in memory. For N rows, dimension D and tile width B, K-Center uses O(ND + N) space.
Facility Location uses double precision, O(B²) similarity tiles and a coverage vector per anchor set.
With up to 4,096 anchors, the CUDA path also keeps a CPU copy of the anchors and coverage
to check small candidate batches without a GPU round trip.
D4 assigns B rows against the cluster centers at a time. Reduce `block_size` for smaller temporary buffers.

使用本地执行器和 PyTorch，支持 CPU 与 CUDA，暂不支持 Ray。仅读取必要的顶层字段，同一结构中的其他子字段也会读入。
全部候选向量需能放入内存。K-Center 空间复杂度为 O(ND + N)。Facility Location 使用双精度、O(B²) 相似度分块和锚点覆盖向量。
锚点不超过 4,096 个时，CUDA 模式还在 CPU 上保留锚点与覆盖向量，用于计算小批候选的增益，减少设备间通信。
D4 每批为 B 行分配簇。减小 `block_size` 可降低临时内存用量。

## Related operators 相关算子

[Top-K](topk_specified_field_selector.md) · [Random](random_selector.md) · [Image OHEM](image_ohem_selector.md)

## 🔗 related links 相关链接

- [source code 源代码](../../../data_juicer/ops/selector/quality_diversity_selector.py)
- [unit test 单元测试](../../../tests/ops/selector/test_quality_diversity_selector.py)
- [Return operator list 返回算子列表](../../Operators.md)
