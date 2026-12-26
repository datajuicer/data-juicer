# stratified_field_selector

Draw a reproducible subset with a fixed sample budget while retaining the
language, source or domain mix of the input.

按字段进行分层抽样，保留原有分布，也可为样本较少的类别设置最低保留量。

## Example

For 1,000 rows with `meta.lang` counts of 600 English, 300 Chinese, 90 French
and 10 Swahili, a proportional draw of 100 rows keeps 60, 30, 9 and 1 rows.
To keep at least two from each language, run:

```yaml
dataset_path: corpus.jsonl
export_path: sample.jsonl
process:
  - stratified_field_selector:
      field_key: meta.lang
      select_num: 100
      min_per_stratum: 2
      seed: 7
```

The result contains 59, 30, 9 and 2 rows in input order. Changing the seed
changes which rows are drawn within each language. The same input order,
parameters and seed reproduce the selection. No row is sampled twice.

## Parameters

- Use a scalar field or a list such as `[meta.lang, source]` to group by
  combinations. A literal column name wins over a nested path. Null and
  empty strings form separate groups. Lists and objects are not group keys.
- Set `select_num` for an absolute limit or `select_ratio` for a fraction
  rounded down. If both are given, the smaller budget applies.
- With `min_per_stratum` (default 0), groups under their minimum receive up
  to the available rows before the remaining budget is redistributed.
  Impossible minimums raise an error. Ties in proportional rounding go to
  the first group encountered.

This selector operates on rows in a local dataset. Separate related examples
before sampling if a training/evaluation boundary must be preserved.
