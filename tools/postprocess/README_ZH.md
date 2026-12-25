# 后处理工具

[`tools/postprocess`](.) 中的脚本用于对 Data-Juicer 处理后的数据集进行 token 计数、数据混合、元字段反序列化等操作。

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

##### 只读验收已发布的分片清单

搬迁或复制导出目录后，可以按清单顺序只读核验本地分片（不写入任何文件，也不重算 tokenizer）：

```shell
python tools/postprocess/data_mixture.py --verify_manifest output/mixed.jsonl.manifest.json

# 分片位于另一根目录或需要 JSON 报告时：
python tools/postprocess/data_mixture.py \
    --verify_manifest output/mixed.jsonl.manifest.json \
    --shards_dir /mnt/relocated_root \
    --json
```

验收仅面向符合 v1 规范的本地普通分片，按固定大小分块流式校验路径边界与去重、字节数、SHA-256、`\n` 行数以及顶层 `rows`/`tokens` 汇总一致，不写入文件、不逐行解析 JSON/UTF-8 语法、也不重算 tokenizer（通过返回 `0`，不一致或清单无效返回 `1`，参数错误或网络路径返回 `2`）。Python 接口为 `data_juicer.utils.data_mixture.verify_jsonl_manifest`。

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
