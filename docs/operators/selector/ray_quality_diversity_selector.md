# ray_quality_diversity_selector

Select a high-quality, diverse coreset across Ray Data blocks. In `ray_partitioned` mode,
partitions converge before selection so the budget applies once to the entire input.
The result contains only the original columns.

在 Ray 数据块之间全局选取优质且多样的核心集。`ray_partitioned` 模式先合并分区，
再对整个输入应用一次预算。输出仅保留原始字段。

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
| `num_clusters` | int | `16` | target cluster count for all strategies / 所有策略的目标簇数 |
| `kmeans_max_iter` | int | `20` | maximum spherical k-means iterations / 球面聚类最大迭代次数 |
| `centroid_sample_size` | int | `100000` | maximum number of vectors for centroid fitting / 训练质心的向量上限 |
| `anchor_size` | int | `None` | facility anchor count, defaults to all / 代表性评估的锚点数，默认全部 |
| `block_size` | int | `2048` | facility tile width and centroid assignment batch size / 相似度分块宽度及聚类批大小 |
| `encode_batch_size` | int | `32` | texts, images or frames per forward pass / 单次编码的文本、图片或帧数 |
| `preserve_order` | bool | `True` | restore original input order / 恢复原始输入顺序 |
| `seed` | int | `42` | random seed for initialization and anchor sampling / 初始化与抽取锚点的随机种子 |

Set exactly one of `topk` and `top_ratio`. The budget is capped at the input size and
computed before exclusions. A zero budget skips encoding. Supply one finite, nonzero
vector per row with a consistent dimension. Invalid vectors can fill remaining slots
in quality order (`tail`), be excluded (`drop`), or stop the job (`raise`). Different
dimensions among valid vectors raise an error. Dropping rows can leave fewer than
the requested number.

`topk` 与 `top_ratio` 必须二选一。预算按排除样本前的总行数计算，上限为总行数，
预算为零时跳过编码。每行应有一个维度一致、非零且各分量有限的向量。无效向量可以
按质量顺序补足空位（`tail`）、排除（`drop`）或报错（`raise`）。有效向量的维度
不一致会报错。排除样本后，结果可能少于预算。

## Mode A · Precomputed vectors 预计算向量

Use dotted paths for nested fields. With perplexity, smaller values are better.
嵌套字段使用点分路径。困惑度越低越好。

```yaml
executor_type: ray
process:
  - ray_quality_diversity_selector:
      embedding_key: stats.embedding
      quality_key: stats.perplexity
      higher_is_better: false
      top_ratio: 0.2
      selection_strategy: d4
      num_clusters: 64
      num_gpus: 1
```

```python
import ray
from data_juicer.ops.selector import RayQualityDiversitySelector

ds = ray.data.from_items([
    {"id": 0, "v": [1, 0], "q": 1.0},
    {"id": 1, "v": [1, 0], "q": 0.8},
    {"id": 2, "v": [0, 1], "q": 0.7},
])
op = RayQualityDiversitySelector(
    embedding_key="v", quality_key="q", topk=2, num_clusters=1, accelerator="cpu"
)
assert [row["id"] for row in op.run_ray(ds).take_all()] == [0, 2]
```

The first row has the best quality. K-Center then prefers the third row for its
distance from the first. 首行质量最高，K-Center 随后选择与首行距离较远的第三行。

## Mode B · Encode on Ray workers 在 Ray 工作进程上编码

Omit `embedding_key` and set `model_path` to a compatible Hugging Face model
accessible to every actor. Each actor loads the encoder once. For images, aligned
bytes take precedence over paths. Video frames use uniform or keyframe sampling.
Features from multiple images or frames are averaged and L2-normalized per row.

省略 `embedding_key`，将 `model_path` 设为所有工作进程均可访问的 Hugging Face 模型。
每个 Actor 加载一次编码器。图像优先使用位置对应的字节数据，失败后读取路径。
视频支持均匀采帧或提取关键帧。每行多张图像或多帧的特征取均值后做 L2 归一化。

```yaml
executor_type: ray_partitioned
process:
  - ray_quality_diversity_selector:
      topk: 1000
      modality: text
      model_path: sentence-transformers/all-MiniLM-L6-v2
      encode_batch_size: 64
      num_gpus: 1
```

```python
import ray
from data_juicer.ops.selector import RayQualityDiversitySelector

ds = ray.data.from_items([{"text": s} for s in ("rain", "snow", "coffee")])
op = RayQualityDiversitySelector(
    topk=2, modality="text", model_path="sentence-transformers/all-MiniLM-L6-v2",
    num_clusters=1, num_gpus=1,
)
result = op.run_ray(ds).materialize()
```

## Global scoring and scaling 全局评分与扩展

- Quality is optional. Without it, selection uses diversity alone. For a numeric list,
  the score is the mean of finite values. Scores are directed by `higher_is_better`
  and normalized once across all valid scores. Constant scores map to one. Missing
  scores receive zero, the global median, or are dropped. The exact median collects
  one score per valid row on the driver when needed. At weight one, exact raw scores
  rank valid vectors first, with missing scores last and input position breaking ties.
- 质量可选，省略时只考虑多样性。数值列表取有限值的均值。按 `higher_is_better`
  确定方向后，对全局有效分数统一归一化，常数分数映射到一。缺失分数可以填零、
  填全局中位数或丢弃。精确中位数按需汇集所有有效分数到驱动进程。权重为一时，
  有效向量按原始分数精确排序，缺失分数排在最后，同分按输入位置决定。
- A seeded sample trains spherical k-means. The driver collects at most
  `centroid_sample_size` vectors and distributes the budget evenly across nonempty
  clusters up to their capacities. Remaining slots favor higher mean quality, then
  larger clusters and lower cluster IDs. Each worker handles a whole cluster. Skew
  can limit speed and memory capacity. Tune the cluster count and facility anchor
  count accordingly. D4 ranks distance from the fitted centroid together with quality.
  Set `num_clusters=1` for the [standalone kernels](quality_diversity_selector.md).
- 驱动进程按种子采样至多 `centroid_sample_size` 个向量训练球面 K-Means。
  预算在非空簇间均分，以簇容量为上限。余量依次按平均质量、簇大小和较小簇编号分配。
  每个簇由单个工作进程处理，数据倾斜会限制速度和内存容量，可调节簇数和锚点数。
  D4 综合到质心的距离和质量排序。设置 `num_clusters=1` 可使用[单机内核](quality_diversity_selector.md)。
- GPU stages default to one GPU per actor and fall back to CPU when Ray has no GPUs.
  The original rows stay in the object store unless `work_dir` is set. In that case
  use shared storage for `work_dir/.tmp/<job>/<uuid>/anchor`. Keep these Parquet files
  until the lazy result has been consumed. Only selected rows are sorted. With
  `preserve_order=False`, output order is unspecified.
- GPU 阶段默认每个 Actor 使用一张卡，Ray 无 GPU 时回退到 CPU。原始行默认放在对象存储中。
  配置 `work_dir` 时，使用共享存储保存 `work_dir/.tmp/<job>/<uuid>/anchor` 下的 Parquet 文件，
  待惰性结果消费完毕后再清理。仅对选中的行排序，`preserve_order=False` 时不保证输出顺序。

## Related links 相关链接

[Source 源码](../../../data_juicer/ops/selector/ray_quality_diversity_selector.py) ·
[Tests 测试](../../../tests/ops/selector/test_ray_quality_diversity_selector.py) ·
[Overview 总览](../../Operators.md)
