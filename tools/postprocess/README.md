# Postprocess tools

The scripts in [`tools/postprocess`](.) are used for additional processing of your processed dataset using Data-Juicer, such as token counting, data mixing, and meta-field deserialization.

## Usage

### Count tokens for datasets

Use [count_token.py](count_token.py) to count tokens for datasets.

```shell
python tools/postprocess/count_token.py        \
    --data_path            <data_path>         \
    --text_keys            <text_keys>         \
    --tokenizer_method     <tokenizer_method>  \
    --num_proc             <num_proc>

# get help
python tools/postprocess/count_token.py --help
```

- `data_path`: path to the input dataset. Only support `jsonl` now.
- `text_keys`: field keys that will be considered into token counts.
- `tokenizer_method`: name of the Hugging Face tokenizer.
- `num_proc`: number of processes to count tokens.

### Mix multiple datasets with optional weights

Use [data_mixture.py](data_mixture.py) to mix multiple datasets.

This script will randomly select samples from every dataset and mix these samples and export to a new_dataset.


```shell
python tools/postprocess/data_mixture.py        \
    --data_path             <data_path>         \
    --export_path           <export_path>       \
    --export_shard_size     <export_shard_size> \
    --num_proc              <num_proc>

# get help
python tools/postprocess/data_mixture.py  --help
```

- `data_path`: a dataset file or a list of dataset files or a list of both them, optional weights, if not set, 1.0 as default.
- `export_path`: a dataset file name for exporting mixed dataset, support `json` / `jsonl` / `parquet`.
- `export_shard_size`:  dataset file size in Byte. If not set, mixed dataset will be exported into only one file.
- `num_proc`:  process num to load and export datasets.
- `max_samples`: positive total sample count. When provided, weights allocate this
  count across datasets; a source is sampled with repetition if its allocation
  exceeds its size. Without this option, all rows are concatenated and weights
  do not change the source sizes.
- `--seed` controls which rows each source contributes to `--max_samples` and
  the output order when shuffling. The default is 42.
- `--shard_by_tokens` writes newline-delimited records and requires a `.jsonl` export path.

For example, `--data_path 1 a.jsonl 3 b.jsonl --max_samples 1000` exports
250 samples from `a.jsonl` and 750 from `b.jsonl`. Quote paths containing spaces.

- e.g., `python tools/postprocess/data_mixture.py  --data_path  <w1> ds.jsonl <w2> ds_dir <w3> ds_file.json`

**Note:** All datasets must have the same meta field, so we can use [HuggingFace Datasets](https://huggingface.co/docs/datasets/index) to align their features.

#### Publish a complete set of token-budget shards

```shell
python tools/postprocess/data_mixture.py --data_path 1 a.jsonl 3 b.jsonl \
    --export_path output/mixed.jsonl --shard_by_tokens --token_budget 500000 --publish_manifest
```

Read `output/mixed.jsonl.manifest.json` once at the start of a job. Its `shards`
array lists paths relative to the manifest in training order, along with each
shard's row count, token count, byte size and SHA-256 checksum. An empty export
has an empty `shards` array.

```python
import json
from pathlib import Path

from datasets import Dataset, load_dataset

path = Path("output/mixed.jsonl.manifest.json")
manifest = json.loads(path.read_text(encoding="utf-8"))
files = [str(path.parent / shard["path"]) for shard in manifest["shards"]]
dataset = load_dataset("json", data_files=files, split="train") if files else Dataset.from_list([])
```

The manifest switches atomically after the entire new shard set is written to
a separate directory. Previous directories remain available to readers that
already opened an older manifest. Retire them only after their readers finish.
Keep the manifest and its referenced directories together when moving an export.

##### Verify a published shard manifest read-only

After copying or moving a published export, verify its shards in manifest order
without writing any files or recomputing token counts:

```shell
python tools/postprocess/data_mixture.py --verify_manifest output/mixed.jsonl.manifest.json

# Check shards relocated under another base directory or emit machine-readable JSON
python tools/postprocess/data_mixture.py \
    --verify_manifest output/mixed.jsonl.manifest.json \
    --shards_dir /mnt/relocated_root \
    --json
```

The verifier accepts local regular shard files matching manifest v1 and streams
each shard in fixed-size chunks to check path containment, uniqueness, byte
size, SHA-256 checksum, `\n` line count, and top-level `rows`/`tokens`
summaries without writing files, parsing per-line JSON/UTF-8 syntax, or
recomputing token counts (exits `0` when consistent, `1` on any mismatch or
invalid manifest, and `2` for invalid arguments or remote paths). The same
check is available programmatically via
`data_juicer.utils.data_mixture.verify_jsonl_manifest`.

### Deserialize meta fields in jsonl file

This tool is usually used with [serialize_meta.py](../preprocess/serialize_meta.py) to deserialize the specified field into the original format.


```shell
python tools/postprocess/deserialize_meta.py           \
    --src_dir           <src_dir>         \
    --target_dir        <target_dir>      \
    --serialized_key    <serialized_key>  \
    --num_proc          <num_proc>

# get help
python tools/postprocess/deserialize_meta.py --help
```
- `src_dir`: path to store jsonl files.
- `target_dir`: path to save the converted jsonl files.
- `serialized_key`: the key corresponding to the field that will be deserialized. Default it's 'source_info'.
- `num_proc` (optional): number of process workers. Default it's 1.

**Note:** After deserialization, all serialized fields in the original file will be placed in `'serialized_key'`, this is to ensure that the fields generated after data-juicer processing will not conflict with the original meta fields.
