# lance_hydrate_mapper

Fetch additional Lance columns for surviving rows by row ID. The default executor can filter lightweight columns first, then read images, embeddings or other large fields only for the selected rows. Install the optional `pylance` package to use this mapper.

按行 ID 从 Lance 数据集中读取保留样本的其他列。默认执行器可先用轻量列筛选样本，再读取入选样本的图片、向量等大字段。使用前请安装可选依赖 `pylance`。

## Example 示例

```yaml
dataset:
  configs:
    - type: lance
      path: /data/source.lance
      columns: [id, text]
      keep_row_id: true
      version: 1
process:
  - text_length_filter:
      min_len: 5
  - lance_hydrate_mapper:
      dataset_path: /data/source.lance
      columns: [image_bytes, embedding]
      version: 1
export_path: /data/selected.lance
```

If `_lance_source` identifies a different dataset from `dataset_path`, the mapper raises `ValueError` before opening the target, even with an explicit `version`.

如果 `_lance_source` 中的已知路径与 `dataset_path` 指向不同的数据集，即使显式指定了 `version`，算子也会在打开目标数据集前抛出 `ValueError`。

**Pin the same version at both steps** when the source may change. In Python, use `formatter.resolved_version` after loading. If you omit `version`, the mapper uses the matching dataset's `_lance_source` metadata when available and otherwise opens the latest snapshot. Operations such as `select()` and `map()` can discard this metadata. A row ID belongs to its source snapshot. Reusing it after a rewrite may retrieve the wrong row even when the lookup succeeds.

**源数据可能变化时，请在加载和回填时指定同一版本。** 在 Python 中可使用加载后的 `formatter.resolved_version`。未指定版本时，算子优先使用同一数据集的 `_lance_source` 元数据，缺失时读取最新快照。`select()` 和 `map()` 等操作可能丢弃元数据。数据重写后，即使行 ID 查询成功，也可能返回错误的样本。

## Parameters 参数

| Name | Default | Meaning |
|---|---|---|
| `dataset_path` | Required | Original Lance directory or object store URI. |
| `columns` | Required | Unique source field names to append in order. |
| `version` | Inherited or latest | Positive integer identifying the source snapshot. |
| `storage_options` | None | Storage configuration for opening the source. Supply it separately for each stage. |
| `row_id_column` | `__dj__lance_row_id__` | Set this to the same name used for the scan. |
| `batch_size` | 256 | Maximum rows per batch. Repeated IDs within a batch are fetched once, preserving output order and multiplicity. |
| `drop_row_id` | `true` | Set to `false` to keep the ID and source metadata for another hydration stage. |
| `overwrite_existing` | `false` | Allow replacing existing fields at their original positions. |
| `media_path_anchor` | Lance directory | Local base for relative paths in image, audio and video string lists. |

Call `run(dataset)` in Python. Nonempty results use memory-mapped Arrow files in `HF_DATASETS_CACHE/lance_cache`. Keep those files while the dataset is in use.

[Source 源码](../../../data_juicer/ops/mapper/lance_hydrate_mapper.py) · [Tests 测试](../../../tests/ops/mapper/test_lance_hydrate_mapper.py)
