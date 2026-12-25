# group_split_mapper

Keep related rows in one dataset split. For example, split by the source ID
so that an evaluation passage cannot have a sibling chunk in training.

按来源 ID 为样本分配训练集、验证集或测试集。同一篇文档的片段会分到同一个集合。

## Example

Input JSONL with two chunks from one document:

```json
{"document_id": 0, "text": "First paragraph"}
{"document_id": 0, "text": "Second paragraph"}
{"document_id": 3, "text": "Another document"}
```

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
process:
  - group_split_mapper:
      group_key: document_id
      validation_ratio: 0.25
      test_ratio: 0.25
      seed: 42
```

The output keeps all rows in order and adds a `split` column with values
`test`, `test` and `train`. Append the following step to select a single split:

```yaml
  - specified_field_filter:
      field_key: split
      target_value: [train]
```

## Choosing a key

Use a stable, top-level, non-blank string or integer shared by all related rows.
Integer `3` and string `"3"` have the same assignment. Whitespace in a valid ID
is significant. Missing IDs raise an error. Set `output_key` to another name
if the dataset already contains a `split` column you need to preserve.

Keep the seed and ratios fixed across shards and future appends. The default
validation and test ratios are each 0.1. Fractions apply to groups in
expectation. Unequal group sizes can result in very different row fractions.
Different IDs can still contain duplicate content.
