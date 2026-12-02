# 后处理工具

[`tools/postprocess`](.) 中的脚本用于对 Data-Juicer 处理后的数据集进行 token 计数、数据混合、元字段反序列化等操作。

独立分片作业可以通过 [contamination_review.py](contamination_review.py) 共用一份污染复核预算。使用相同的参考数据与打分设置，并在每个作业中按 Parquet 格式通过 `benchmark_contamination_filter.stats_export_path` 导出筛选前的打分数据。按输入顺序传入各作业的输出文件。

如果输入包含较大的媒体或向量字段，可在筛选算子中配置 `stats_export_columns: [id, text]`。评分分片将保留指定列及完整统计字段，筛选后保留的样本仍携带原始业务字段。Ray 导出的 JSON 评分分片也支持选列。下方复核命令的输入为 Parquet 分片。

历史 Parquet 分片若将 `__dj__stats__` 存为 Arrow JSON 扩展类型，也可以直接生成清单、排序和核对参考证据。同一复核队列的分片须使用相同的统计列存储类型。排序按文件中保存的数值进行，入选记录会保留完整统计，包括先前算子写入的字段。启用严格来源检查时，每条记录都须包含相同的打分摘要。

```shell
python tools/postprocess/contamination_review.py \
    --shards scored-000.parquet scored-001.parquet scored-002.parquet \
    --threshold 0.3 --budget 319 --output review.parquet
```

脚本从相同字段及类型的文件中按重叠率、匹配 n-gram 数和输入顺序选取最多 319 条拒绝记录。Parquet 字段路径无歧义时，脚本先读取两个排序字段，再从候选所在行组读取完整记录。自定义统计字段可以通过 `--ratio-key` 和 `--count-key` 指定。

使用 `--group-key language --reserve-group zh 80`，可为顶层语言字段取值为 `zh` 的拒绝记录预留最多 80 个席位。可重复设置其他分组，空余席位按全局排名补齐，最终队列按全局分数排序。分组席位与参考套件席位共用总预算。

使用 `--explain-selection` 可以核对每个复核名额的来由。输出的 `selection_reasons` 列先按参数顺序列出获得席位的套件，再列出获得席位的分组。全局补位只有一项，`kind` 为 `global`，`name` 为空。每一项都记录了类别、名称和获选原始记录的位置。三个从零开始的序号依次是输入分片 `shard`、文件内的 `row_group` 和行组内的 `row`。保存复核队列时同时保留按输入顺序排列的分片清单，方便复查。使用稳定 ID 时，同一 ID 在重跑前后的两个版本可以分别获得不同预留席位，最终共用一个复核名额。

候选队列使用单个 JSONL 参考文件和字符 n-gram 打分时，可运行 `python -m tools.postprocess.contamination_reference_evidence`，传入 `--candidates`、`--reference`、`--ngram-size` 和 `--output`。工具核对原始重叠分数，为每条候选写入最佳单篇重叠率和参考文件中从 1 开始的行号。输出元数据记录参考文件 SHA-256 和归一化设置。默认保持候选顺序，传入 `--budget 319` 可在给定候选集合内按单篇重叠率选出最多 319 条。

若需要验证较小窗口能否得到全量排序结果，先用全局复核多导出一条记录，例如对 638 条候选请求 639 条。再用 `--budget 319 --certify-tail` 核验，最后一条作为未入选记录的上界。当该上界仍可能超过重排后的截止分数时，工具保留既有输出并提示扩大窗口。若已导出全部可复核记录，可直接全量重排。

也可以直接向证据工具按顺序传入 `--shard-manifest`，同时指定 `--threshold`、`--budget` 和 `--candidate-window`。工具一次读取候选、扫描参考库并校验上界，输出元数据记录首次通过校验的前缀长度。使用 `--payload-column` 时需要包含待核验的文本字段。

如果各打分任务写出的分数字段仅顺序不同，可在传入清单时加上 `--union-payload-columns`。输出沿用首个分片的分数字段顺序。

在污染筛选算子中设置 `record_score_provenance: true`，可按当前文本重新打分，并随分数记录实际参考索引和打分配置的摘要。同一流程中的多个污染筛选算子应分别设置重叠率和匹配数的字段名。包含来源字段的分片会逐行校验摘要。设置 `--require-score-provenance` 可要求所有输入分片提供来源。复核阈值单独应用于已导出的分数。

按计划中的评分作业列表，在各分片导出完成后生成复跑清单。清单固定分片顺序，记录每个 Parquet 文件的行数和 SHA-256。

```shell
python tools/postprocess/contamination_review.py \
    --shards scored-000.parquet scored-001.parquet scored-002.parquet \
    --write-shard-manifest scored-run.json
python tools/postprocess/contamination_review.py \
    --shard-manifest scored-run.json \
    --threshold 0.3 --budget 319 --require-score-provenance --output review.parquet
```

同一盘符上的分片路径相对于清单所在目录保存。保持目录结构即可搬迁这批产物。清单模式先读取每个文件校验摘要，再进行排名。文件缺失、内容变化或行数不符时，工具保留已有复核结果。

[Datasets 5.1.0](https://github.com/huggingface/datasets/releases/tag/5.1.0) 为嵌套标量列启用了压缩和字典编码，可减少重复摘要的存储开销。逻辑字段类型和摘要一致时，复核工具可以同时读取普通编码和字典编码的分片。


需要按套件预留名额、合并不同业务列，或复核重跑分片时，可以组合使用以下选项。

```shell
python -m tools.postprocess.contamination_review \
    --shards scored-000.parquet scored-001.parquet scored-001-retry.parquet \
    --threshold 0.3 --budget 319 --require-score-provenance \
    --reserve-suite gsm8k 64 --union-payload-columns --unique-id-key id \
    --output review.parquet
```

- `--reserve-suite NAME COUNT` 按该套件的重叠率和匹配数为拒绝样本预留名额。可指定多个套件，每个套件填一次。评分文件需包含套件明细，自定义字段名可通过 `--suite-breakdown-key` 指定。重叠候选只占一个名额，余量按全局排名补齐。
- `--union-payload-columns` 保留各分片的业务列，缺失值按类型补空。分数结构的字段顺序不同时，类型、可空性和字段元数据一致的结构可按字段名对齐。一个队列使用同一种分数存储类型，同名业务列须具有兼容的 Arrow 类型。
- `--unique-id-key COLUMN` 让同一个非空字符串或整数 ID 在整份队列中只占一个名额。使用分片重跑时保持稳定的 ID。每份候选列表按该 ID 的最高排名记录计算。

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

- 例，`python tools/postprocess/data_mixture.py  --data_path  <w1> ds.jsonl <w2> ds_dir <w3> ds_file.json`

**注意事项:** 所有数据集必须具有相同的元字段，从而可以使用 [HuggingFace Datasets](https://huggingface.co/docs/datasets/index) 来对齐它们的特征。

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
