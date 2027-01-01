# Dataset Configuration

This guide covers how to configure input datasets in your Data-Juicer recipe. You will learn how to point at local files, remote Hugging Face or arXiv datasets, mix multiple sources, validate data, and handle edge cases.

## Supported dataset formats

Data-Juicer auto-detects file formats for local files. Supported formats include `parquet`, `jsonl`, `json`, `csv`, `tsv`, `txt`, and `jsonl.gz`.

### Local dataset

Point at a file or directory on your local filesystem. The `format` field is optional — Data-Juicer detects it from the file extension.

```yaml
dataset:
  configs:
    - type: local
      path: path/to/your/local/dataset.json
      format: json    # optional
```

```yaml
dataset:
  configs:
    - type: local
      path: path/to/your/local/dataset.parquet
      format: parquet
```

See [local_json.yaml](https://github.com/datajuicer/data-juicer-hub/blob/main/dataset_config/local_json.yaml) for a complete example.

For datasets without a text column, such as video-only or robot episode data, set `text_keys: []` at the top level of the recipe to skip text-column validation during loading. Operators that need text can still set their own `text_key`.

### Remote Hugging Face dataset

Load any dataset from the Hugging Face Hub. Set `type` to `remote` and `source` to `huggingface`.

```yaml
dataset:
  configs:
    - type: 'remote'
      source: 'huggingface'
      path: "HuggingFaceFW/fineweb"
      name: "CC-MAIN-2024-10"   # optional: dataset config name
      split: "train"             # optional: which split to load
      limit: 1000                # optional: cap the number of samples
```

See [remote_huggingface.yaml](https://github.com/datajuicer/data-juicer-hub/blob/main/dataset_config/remote_huggingface.yaml) for a complete example.

### S3 dataset

Load a JSON, JSONL, CSV, text, or Parquet file from Amazon S3 or an S3-compatible object storage service (for example, Backblaze B2, Cloudflare R2, or MinIO). Set `type` to `remote` and `source` to `s3`. The default executor reads through s3fs and the Ray executor reads through PyArrow.

```yaml
dataset:
  configs:
    - type: 'remote'
      source: 's3'
      path: 's3://my-bucket/path/to/dataset.jsonl'
      aws_region: 'example-region'                                # optional: used by the Ray executor
      endpoint_url: 'https://s3.example-region.example.com'       # optional: set for S3-compatible storage
```

Provide credentials through the `AWS_ACCESS_KEY_ID` and `AWS_SECRET_ACCESS_KEY` environment variables (plus `AWS_SESSION_TOKEN` for temporary credentials), or through `aws_access_key_id` and `aws_secret_access_key` in the dataset config. Environment variables take precedence, including `AWS_REGION` / `AWS_DEFAULT_REGION` over `aws_region`. With the default executor, set the region through `AWS_DEFAULT_REGION`, since it does not use `aws_region`. To write results back to S3 or S3-compatible storage, see [S3 Export](Export.md#s3-export). To download or upload individual files referenced in samples, use the `s3_download_file_mapper` and `s3_upload_file_mapper` operators, which accept the same `endpoint_url` and `aws_region` options.

### arXiv data

For arXiv papers, use the [preprocessing tools](../tools/preprocess/README.md) to download and convert arXiv tar archives into JSONL format that Data-Juicer can process directly.

### Other formats

For the full list of supported formats and loading strategies, see [load_strategy.py](https://github.com/datajuicer/data-juicer/blob/main/data_juicer/core/data/load_strategy.py).

---

## Data mixture

The default executor combines sources listed in `dataset.configs` in two ways:

- With `dataset.max_sample_num`: allocate the total sample budget by source weight, then sample and combine the results. An allocation larger than a source is filled by repeating samples.
- With `dataset.max_sample_num` omitted: concatenate all rows from each source.

When local sources have differing but compatible schemas, the default executor aligns them before concatenation using PyArrow permissive schema unification (matching Ray loading): compatible numeric promotions (such as `int64` + `float64` or `list<int32>` + `list<float32>`), Arrow string/binary width differences (`string` + `large_string`, `binary` + `large_binary`, `list` + `large_list`), all-null scalar columns and nested all-null struct fields (including `Value("null")` and all-missing CSV columns), struct field unions, and optional columns while preserving compatible HuggingFace semantic features (such as `ClassLabel`). Arrow safe casts can reject integers outside the exact range of the promoted floating-point type. Incompatible or ambiguous types (such as non-null numeric or IEEE `NaN` vs. string, `bool` vs. `int`, `string` vs. `binary`, `datasets.Json` vs. `struct`/string, empty typed lists vs. incompatible list elements, or conflicting `ClassLabel` definitions) raise a `ValueError` instead of silently converting or dropping values.

The Ray executor loads a single source through this configuration.

```yaml
dataset:
  max_sample_num: 10000    # total samples allocated by source weight
  configs:
    - type: 'local'
      weight: 1.0
      path: 'path/to/json/file'
    - type: 'local'
      weight: 1.0
      path: 'path/to/csv/file'
```

See [mixture.yaml](https://github.com/datajuicer/data-juicer-hub/blob/main/dataset_config/mixture.yaml) for a complete example.

---

## Data validation

Validate your dataset before processing by adding `validators` to your recipe. Each validator checks a specific aspect of the data.

```yaml
dataset:
  configs:
    - type: local
      path: path/to/data.json

validators:
  - type: swift_messages
    min_turns: 2
    max_turns: 20
    sample_size: 1000
  - type: required_fields
    required_fields:
      - "text"
      - "metadata"
      - "language"
    field_types:
      text: "str"
      metadata: "dict"
      language: "str"
```

See [data_validator.py](https://github.com/datajuicer/data-juicer/blob/main/data_juicer/core/data/data_validator.py) for the full list of supported validators.

## Reader Options

For local processing and analysis, use `load_dataset_kwargs` to choose format options. For example, load selected columns from Parquet:

```yaml
load_dataset_kwargs:
  columns: ['text', 'meta']
```

For a tab-separated CSV file, use `load_dataset_kwargs: {delimiter: "\t"}` instead. Choose options that match your input format.

### Loading Workers

`np` sets the default number of workers for both loading and processing. To use fewer workers for loading:

```yaml
np: 16
load_dataset_kwargs:
  num_proc: 4
```

This loads with 4 workers and processes with a default of 16. In Python, an explicit `DatasetBuilder.load_dataset(num_proc=...)` argument takes precedence over these settings.

### Ray Input

For `ray`, `ray_partitioned`, and RayAnalyzer, use `override_num_blocks` to set the requested number of input blocks. For large JSON records, increase `block_size`:

```yaml
read_options:
  block_size: 268435456  # 256 MiB
override_num_blocks: 64
```

`read_options` accepts PyArrow JSON reader options. Leave it empty to use the defaults. Ray distributes loading across the cluster; `load_dataset_kwargs.num_proc` controls local loading only.

---

## Troubleshooting

### JSONL per-line fault tolerance

For local processing and analysis, set `load_jsonl_lenient: true` in your recipe to skip lines with invalid UTF-8 or malformed JSON and process the remaining data:

```yaml
load_jsonl_lenient: true
```

You can also enable this option for one command:

```bash
DATA_JUICER_JSONL_LENIENT=1 dj-process --config path/to/config.yaml
```

> **Note:** Only `.jsonl` / `.jsonl.gz` / `.jsonl.zst` shards are read. Other files in the same directory (e.g. `.json`) are skipped with a warning. Search logs for `[lenient jsonl]` to see which lines were skipped.

### `Value is too big!` error

When loading local JSONL, HuggingFace `datasets` may parse with `ujson`, which cannot handle very large integers. If you see `ValueError: Value is too big!`:

| Fix | How |
| --- | --- |
| **Use stdlib json** (recommended) | `DATA_JUICER_USE_STDLIB_JSON=1 dj-process --config path/to/config.yaml` |
| **Export as strings** | Quote the problematic numeric fields in your JSON source. |
| **Switch to Parquet** | Parquet uses Arrow, which avoids this code path entirely. |

---

## Legacy `dataset_path` configuration

The `dataset_path` key is the original, simpler way to specify input. It works but lacks the flexibility of the `dataset.configs` approach above.

```yaml
# YAML
dataset_path: path/to/your/dataset.json
```

```bash
# CLI
dj-process --dataset_path path/to/your/dataset.json

# CLI with mixture weights
dj-process --dataset_path "0.5 path/to/dataset1.json 0.5 path/to/dataset2.json"
```

---

## What's next

- [Processing Data](ProcessData.md) — learn how to run pipelines and chain operators.
- [Operator Schemas](Operators.md) — understand the operator types available for your data.
- [Export Guide](Export.md) — control the output format and path.
