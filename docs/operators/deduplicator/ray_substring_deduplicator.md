# ray_substring_deduplicator

Finds exact repeated text spans across Ray blocks.

The document with the smallest `order_key` containing a window of
`min_length` Unicode code points owns that window. All occurrences in the
owner are retained. Later occurrences are checked against the original text,
including spaces, case, punctuation and line breaks. The operator merges
overlapping or adjacent matches and preserves every row.

查找 Ray 数据块之间完全相同的重复文本片段。

对于每个长度为 `min_length` 个 Unicode 码点的窗口，包含它且 `order_key`
最小的文档是来源。来源文档中该窗口的所有出现位置均保留。算子逐一核对后续
文档的原文，区分空格、大小写、标点和换行符，合并重叠或相邻的匹配片段并保留全部行。

Type 算子类型: **deduplicator**

Tags 标签: cpu, text, ray

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|--------|------|--------|------|
| `order_key` | str | `"__dj__uid"` | Globally unique, non-null integers or strings. 全局唯一、非空、同为整数或字符串的排序键列。 |
| `min_length` | int | `50` | Minimum match length in code points, at least 1. 最短匹配长度，至少为 1 个码点。 |
| `action` | str | `"audit"` | Keep the text (`audit`) or replace duplicate spans (`rewrite`). 保留原文并记录重复信息，或替换重复片段。 |
| `replacement_separator` | str | `""` | Replacement for each merged span. 每个合并后的片段替换为此字符串。 |
| `audit_field` | Optional[str] | `"substring_dedup_audit"` | Audit column, distinct from text, order and source ID columns. Use `null` to disable it in rewrite mode. 审计列名，须与文本、排序键和来源标识列不同，改写时可设为 `null` 关闭。 |
| `source_id_key` | Optional[str] | `None` | Optional non-null string or integer IDs. May equal `order_key`. 可选的非空来源标识列，值同为字符串或整数，可与排序键共用一列。 |
| `num_partitions` | int | `16` | Fingerprint range partitions, 1 to 256. 指纹范围分区数，范围为 1 到 256。 |
| `hot_key_threshold` | int | `1024` | Use two passes at this many postings per fingerprint, at least 2. 同一指纹的记录数达到此阈值后采用两轮处理，至少为 2。 |
| `hot_key_salts` | int | `4` | Shards for frequent fingerprints, 2 to 64. 高频指纹的分片数，范围为 2 到 64。 |
| `max_memory_bytes` | int | `67108864` | Working budget per verifier in bytes, at least 1024. 每个核验任务的工作内存预算，至少为 1024 字节。 |
| `batch_size` | int | `256` | Rows per output Arrow chunk, at least 1. 每个输出 Arrow 分块的行数，至少为 1。 |
| `num_workers` | Optional[int] | `None` | Concurrent task limit. Defaults to a positive `num_proc` or the cluster CPU count. 并发任务上限，默认取正整数 `num_proc` 或集群 CPU 数。 |
| `temp_dir` | Optional[str] | `None` | Worker-local parent directory for temporary collision files. 工作节点上用于处理指纹冲突的临时文件父目录。 |

## Usage 使用示例

```yaml
executor_type: ray
process:
  - ray_substring_deduplicator:
      order_key: id
      source_id_key: id
      min_length: 7
      action: rewrite
      replacement_separator: "<DUP>"
```

Given `{"id": 20, "text": "Xabc\ndefY"}` followed by
`{"id": 10, "text": "abc\ndef"}`, the first row becomes `"X<DUP>Y"`.
The second row owns the window because its ID is smaller. The input order
is preserved, even if a rewritten text becomes empty.

依次输入 `{"id": 20, "text": "Xabc\ndefY"}` 和
`{"id": 10, "text": "abc\ndef"}` 时，第一行变成 `"X<DUP>Y"`。
第二行的标识更小，因此是该窗口的来源。即使改写后的文本为空，输入行顺序也保持不变。

- `duplicate_spans` uses half-open offsets in the original Python string.
  The first row above has `[[1, 8]]`. `duplicate_char_count` and
  `duplicate_ratio` measure the union of these spans.
  重复区间采用原文中的左闭右开坐标。示例中第一行的区间为 `[[1, 8]]`。
  重复码点数量及占比按区间并集计算。
- `source_doc_indices` lists zero-based ranks after sorting by `order_key`.
  Strings sort lexicographically. In the example the first row has
  `source_doc_indices: [0]` and `source_doc_ids: [10]`.
  `source_references` records `source_doc_idx`, `start` and `end` for each
  source, sorted by start, end and source rank.
  来源行号是按排序键升序排列后从 0 开始的序号，字符串按字典序排列。
  示例中第一行的来源行号为 `[0]`，来源标识为 `[10]`。
  来源记录按来源分别合并区间，再按起点、终点和来源行号排序。
- Only Ray execution is supported. For standalone datasets use
  [substring_deduplicator](substring_deduplicator.md). Frequent fingerprints
  are verified in two passes to find the earliest owner and mark later matches.
  仅支持 Ray 执行。单机数据集请使用
  [substring_deduplicator](substring_deduplicator.md)。高频指纹分两轮核验，先确定最早来源，再标记后续匹配。
- Allow additional memory for Ray's object store, partition sorting, decoded
  slices and output arrays. The driver retains keys, source IDs and routing
  metadata. Each window generates a 16-byte posting. Temporary collision
  files are removed when verification ends.
  Ray 对象存储、分区排序、片段解码和输出数组需要额外内存。驱动进程保留排序键、
  来源标识和路由信息。每个窗口生成一条 16 字节的记录。核验结束后自动清理临时冲突文件。

## 🔗 related links 相关链接

- [source code 源代码](../../../data_juicer/ops/deduplicator/ray_substring_deduplicator.py)
- [unit test 单元测试](../../../tests/ops/deduplicator/test_ray_substring_deduplicator.py)
- [Return operator list 返回算子列表](../../Operators.md)
