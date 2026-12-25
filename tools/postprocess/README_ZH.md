# 后处理工具

[`tools/postprocess`](.) 中的脚本用于对 Data-Juicer 处理后的数据集进行 token 计数、数据混合、元字段反序列化以及离线统计回归检查等操作。

## 用法

### 为数据集计算token数目

使用 [count_token.py](count_token.py) 计算数据集包含的 token 数目。

```shell
python tools/postprocess/count_token.py        \
    --data_path            <data_path>         \
    --text_keys            <text_keys>         \
    --tokenizer_method     <tokenizer_method>  \
    --num_proc             <num_proc>

# get help
python tools/postprocess/count_token.py --help
```

- `data_path`: 输入数据集的路径。目前只支持 `jsonl` 格式。
- `text_keys`: 单个样本中会被算入 token 数目的字段名称。
- `tokenizer_method`: 使用的 Hugging Face tokenizer 的名称。
- `num_proc`: 计算 token 数目时所用的进程数。

### 将多个数据集以可选的权重混合

使用 [data_mixture.py](data_mixture.py) 将多个数据集混合。

该脚本将从每个数据集中随机选择样本并混合这些样本并导出到新的数据集。

```shell
python tools/postprocess/data_mixture.py        \
    --data_path             <data_path>         \
    --export_path           <export_path>       \
    --export_shard_size     <export_shard_size> \
    --num_proc              <num_proc>

# get help
python tools/postprocess/data_mixture.py  --help
```

- `data_path`: 数据集文件或数据集文件列表或两者的列表。可附加可选权重，权重未设置时默认值为 1.0。
- `export_path`: 用于导出混合数据集的数据集文件名，支持 `json` / `jsonl` / `parquet` 格式。
- `export_shard_size`: 数据集文件大小（以字节为单位）。 如果未设置，混合数据集将仅导出到一个文件中。
- `num_proc`:  加载以及导出数据集使用的进程数量
- 使用 `--max_samples` 时，`--seed` 控制各来源抽取哪些样本。启用打乱时也用它控制输出顺序，默认值为 42。
- `--shard_by_tokens` 逐行写入 JSON，导出路径须以 `.jsonl` 结尾。

- 例，`python tools/postprocess/data_mixture.py  --data_path  <w1> ds.jsonl <w2> ds_dir <w3> ds_file.json`

**注意事项:** 所有数据集必须具有相同的元字段，从而可以使用 [HuggingFace Datasets](https://huggingface.co/docs/datasets/index) 来对齐它们的特征。

#### 使用清单发布按 token 预算切分的数据集

```shell
python tools/postprocess/data_mixture.py --data_path 1 a.jsonl 3 b.jsonl \
    --export_path output/mixed.jsonl --shard_by_tokens --token_budget 500000 --publish_manifest
```

下游任务启动时读取一次 `output/mixed.jsonl.manifest.json`，按 `shards` 数组的顺序加载分片。
数组内的 `path` 相对于清单所在目录，每项还记录行数、token 数、字节数和 SHA-256。空导出对应空数组。
导出完成后，清单会一次性切换到新目录。旧目录保留给仍在读取旧清单的任务，待这些任务结束后再清理。
移动导出结果时，请同时复制清单及它引用的分片。加载示例见 [英文文档](README.md#publish-a-complete-set-of-token-budget-shards)。

### 反序列化 jsonl 文件中的元字段

该工具通常和 [serialize_meta.py](../preprocess/serialize_meta.py) 配合使用，将指定字段反序列化为原始格式。

```shell
python tools/postprocess/deserialize_meta.py           \
    --src_dir           <src_dir>         \
    --target_dir        <target_dir>      \
    --serialized_key    <serialized_key>  \
    --num_proc          <num_proc>

# get help
python tools/postprocess/deserialize_meta.py --help
```
- `src_dir`: 存储原始 jsonl 文件的路径。
- `target_dir`: 保存转换后的 jsonl 文件的路径。
- `serialized_key`: 将被反序列化的字段对应的 key, 默认为“source_info”。.
- `num_proc` (optional): worker 进程数量，默认为 1

**注意事项:** 经过反序列化后原始文件中所有被序列化的字段都会放在`‘serialized_key’`中，这样做是为了保证 data-juicer 处理后生成的字段不会和原有的元字段冲突。

### 比较统计 JSONL 导出

使用 [compare_stats.py](compare_stats.py) 流式比较两个显式指定的 Data-Juicer `*_stats.jsonl` / `.jsonl.gz` 文件，仅在 stdout 输出严格 JSON（覆盖率、有效/缺失/非有限/无效计数与均值对比），不写文件、不输出原始样本。

```shell
python tools/postprocess/compare_stats.py \
    --baseline v1/result_stats.jsonl \
    --candidate v2/result_stats.jsonl \
    --metrics text_len lang_score \
    --max_abs_diff text_len=20 \
    --max_coverage_drop lang_score=0.01

# 查看帮助
python tools/postprocess/compare_stats.py --help
```

- `--baseline` / `--candidate`：一个或多个显式 `.jsonl` / `.jsonl.gz` 文件路径（不接受目录、空路径和 `.zst`）。
- `--metrics`：需要比较的数值统计量名称，支持嵌套点路径（如 `llm_semantic_usage.total_tokens`）及可选 `<stats_field>.` 前缀（如 `__dj__stats__.text_len`）。
- `--stats_field`：统计容器字段，默认 `__dj__stats__`（不回退顶层字段；非字典容器计入 `invalid_count`）；传 `""` 表示直接读取顶层字段。
- 覆盖率固定以各自侧 `total_rows` 为分母（空 `.jsonl` 为 `null`）；不设阈值时仅报告并退出 `0`，缺失与非有限值会拉低覆盖率且不计入 `mean`。
- 可选按指标阈值（可重复 `METRIC=VALUE`）：`--max_abs_diff` 与 `--max_coverage_drop`（差值不可用时按失败处理）。
- 退出码：`0` 表示通过或仅报告，`1` 表示触发阈值失败（仍向 stdout 输出 JSON 报告），`2` 表示参数或输入错误（含 0 字节或损坏的 `.jsonl.gz`）。
