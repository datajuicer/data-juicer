# substring_deduplicator

Finds exact repeated text spans across documents.

The first document containing a window of `min_length` Unicode code points
owns that window. Repeating a window within its first document leaves all its
occurrences intact. In later documents the operator verifies each candidate
against the original text, then merges overlapping or adjacent matches.
Case, spaces, punctuation and line breaks are significant.

查找跨文档完全相同的重复文本片段。

按输入顺序，首次包含某个长度为 `min_length` 的窗口的文档是该窗口的来源。
窗口长度以 Unicode 码点计。在来源文档中多次出现的同一窗口全部保留。
对后续文档，算子会逐一核对原文，并合并重叠或相邻的匹配片段。
匹配时区分大小写，保留空格、标点和换行符的差异。

Type 算子类型: **deduplicator**

Tags 标签: cpu, text

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|--------|------|--------|------|
| `min_length` | int | `50` | Minimum match length in code points, at least 1. 最短匹配长度，至少为 1 个码点。 |
| `action` | str | `"audit"` | Keep the original text (`audit`) or replace duplicate spans (`rewrite`). 保留原文并记录重复信息，或替换重复片段。 |
| `replacement_separator` | str | `""` | Replacement for each merged span in rewrite mode. 改写时每个合并后的片段替换为此字符串。 |
| `audit_field` | Optional[str] | `"substring_dedup_audit"` | Audit column name. Set to `null` to omit it in rewrite mode. 审计列名，改写模式下可设为 `null` 关闭。 |
| `source_id_key` | Optional[str] | `None` | Optional column of non-null IDs, all strings or all integers. 可选来源标识列，值须非空且同为字符串或整数。 |
| `max_memory_bytes` | int | `67108864` | Posting buffer budget in bytes, at least 1024. 索引记录缓冲区的字节预算，至少为 1024。 |
| `num_spill_partitions` | int | `64` | Number of disk partitions, from 1 to 256. 磁盘分区数，范围为 1 到 256。 |
| `temp_dir` | Optional[str] | `None` | Parent directory for spill files. Defaults to the system temporary directory. 临时文件的父目录，默认使用系统临时目录。 |

## Usage 使用示例

```yaml
process:
  - substring_deduplicator:
      min_length: 7
      action: rewrite
      replacement_separator: "<DUP>"
```

For input rows `"abc\ndef"` and `"Xabc\ndefY"`, the first row stays unchanged
and the second becomes `"X<DUP>Y"`. The default `audit` mode preserves both
texts. Both modes keep every row, even if the rewritten text is empty.

输入两行 `"abc\ndef"` 和 `"Xabc\ndefY"` 时，第一行保持原样，
第二行变成 `"X<DUP>Y"`。默认的 `audit` 模式保留两行原文。
两种模式都保留全部行，即使改写后的文本为空。

- `duplicate_spans` contains half-open ranges `[start, end)` in the original
  Python string. The example yields `[[1, 8]]` in row 1. `duplicate_char_count`
  and `duplicate_ratio` measure the union, counting each code point once.
  原文中的重复区间采用左闭右开坐标。示例中第 1 行的区间为 `[[1, 8]]`。
  重复码点数量和占比按区间并集计算，每个码点只统计一次。
- `source_doc_indices` lists zero-based source rows in ascending order.
  `source_references` records `source_doc_idx`, `start` and `end` in the
  later document, merging spans separately for each source. When configured,
  `source_doc_ids` follows the same order as the indices.
  来源行号从 0 开始，按升序排列。每条来源记录包含来源行号及重复片段在后续文档中的起止位置。
  各来源独立合并区间。可选的来源标识与来源行号一一对应。
- Only standalone (`default`) execution is supported. Each window uses a
  16-byte posting. Larger indexes spill to temporary files that are removed
  after processing. Allow additional memory for sorting, decoded strings,
  the dataset and output columns.
  仅支持单机执行。每个窗口的索引记录占 16 字节。超出预算后使用临时文件，处理结束后自动清理。
  排序、字符串解码、数据集和输出列需要额外内存。

## 🔗 related links 相关链接

- [source code 源代码](../../../data_juicer/ops/deduplicator/substring_deduplicator.py)
- [unit test 单元测试](../../../tests/ops/deduplicator/test_substring_deduplicator.py)
- [Return operator list 返回算子列表](../../Operators.md)
