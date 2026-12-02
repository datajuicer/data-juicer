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

For example, `--data_path 1 a.jsonl 3 b.jsonl --max_samples 1000` exports
250 samples from `a.jsonl` and 750 from `b.jsonl`. Quote paths containing spaces.

- e.g., `python tools/postprocess/data_mixture.py  --data_path  <w1> ds.jsonl <w2> ds_dir <w3> ds_file.json`

**Note:** All datasets must have the same meta field, so we can use [HuggingFace Datasets](https://huggingface.co/docs/datasets/index) to align their features.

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

### Build one contamination review queue from independently scored shards

Use [contamination_review.py](contamination_review.py) to allocate one review budget across several completed Data-Juicer jobs. For each shard, configure `benchmark_contamination_filter.stats_export_path` to export the scored rows before filtering. Use Parquet as the recipe's export format, and give each job a distinct scored output path. Score all shards with the same reference and operator settings.

For jobs with large media or embedding fields, set `stats_export_columns: [id, text]` on the filter to write those fields and the complete score struct. Include any IDs or other fields needed for review. The pipeline's retained dataset keeps its original payload. Ray applies the same projection when writing its JSON score shards. The review command below takes Parquet shards.

The manifest, ranking, and reference-evidence commands also accept historical Parquet files that store `__dj__stats__` as an Arrow JSON extension. Use one score storage type across the shards of a queue. Ranking uses the numbers stored in the file and retains each selected row's complete statistics, including fields written by earlier operators. Strict provenance checks require the same recorded digest on every row.

For a review of the rows rejected by a standalone Data-Juicer run, use
`--json-score-decoder datasets` with the same Datasets and pandas versions as
the scoring job. In some versions, Datasets reads the stored JSON number
`0.3` as `0.30000000000000004`, which exceeds a threshold of `0.3`. The
default `stdlib` decoder reads it as equal to that threshold. The selected
decoder applies to the overall score and suite scores. Typed Arrow columns
use their native values in either mode. If Datasets decodes a ratio as null,
the command reports the affected row. Ranked integer ratios must be exactly
representable as doubles in this mode.

Record the decoder alongside the threshold and budget when replaying a queue.
The same shard manifest works for either decoder. Review output preserves
the stored JSON. The reference-evidence tool verifies pooled scores against
the reference using stored numbers; use its manifest mode when certifying
a bounded shortlist.

```shell
python tools/postprocess/contamination_review.py \
    --shards scored-000.parquet scored-001.parquet scored-002.parquet \
    --threshold 0.3 --budget 319 --output review.parquet
```

List the immutable scored files in the intended input order. They should have the same columns and types. By default, the queue contains up to `--budget` complete rejected rows, ordered by descending overlap ratio, descending matching n-gram count, then input position. Missing matching counts rank as zero, and NaN overlap ratios rank after numeric ratios. Use `--ratio-key` and `--count-key` for custom stats names. The selector projects the ranking fields where their Parquet paths are unambiguous and reads the requested payload from the row groups containing the selected candidates.

Set `record_score_provenance: true` on the contamination filter to recompute scores from the current text and include a digest of the effective reference index and scoring settings. Give multiple contamination filters distinct ratio and count keys. The queue builder validates the digest on every row when the provenance field is present. Add `--require-score-provenance` to require provenance on input shards. The review threshold remains a separate queue setting applied to the exported scores.

For a repeatable review, generate a manifest from the planned list of score jobs once all their exports are available. The manifest records the files in input order, with the Parquet row count and SHA-256 for each file.

```shell
python tools/postprocess/contamination_review.py \
    --shards scored-000.parquet scored-001.parquet scored-002.parquet \
    --write-shard-manifest scored-run.json
python tools/postprocess/contamination_review.py \
    --shard-manifest scored-run.json \
    --threshold 0.3 --budget 319 --require-score-provenance --output review.parquet
```

Paths on the same drive are relative to the manifest directory. Keep the same directory layout to move the run. If each scoring job has its own manifest, pass their paths to `--shard-manifest` in job order to share one budget. Manifest review reads each file to verify its checksum before ranking, and preserves any existing queue if a file is missing, changed, or has a different row count. The manifest pins the exported files, while score provenance checks which reference and settings produced their scores.

Use `--group-key language --reserve-group zh 80` to reserve up to 80 slots for flagged records whose top-level `language` field equals `zh`. Repeat `--reserve-group VALUE COUNT` for other values of the same column. The queue fills unused slots from the global ranking and presents the selected records in global score order. Group and suite reservations share the same overall budget.

Add `--explain-selection` to audit how that budget was spent. Each output row gains a `selection_reasons` list with its winning suites in request order, followed by its winning groups. A global fill has a single `global` entry with a null `name`. Each entry records `kind`, `name`, and the zero-based location of the winning occurrence (`shard` in the supplied input order, `row_group` within that file, and `row` within the group). Keep the ordered input manifests with the queue to look up the scored records. With stable IDs, separate occurrences of the same ID can win different reservations and share one review slot.

For a shortlist scored against one JSONL reference with character n-grams, record the best matching reference line for each candidate.

```bash
python -m tools.postprocess.contamination_reference_evidence \
  --candidates shortlist.parquet --reference benchmark.jsonl --ngram-size 13 \
  --output shortlist-with-evidence.parquet
```

The command verifies pooled overlap using the supplied strings and scoring settings, then adds the best single-reference overlap and a one-based JSONL line number. Reference SHA-256 and normalization settings are stored in the output metadata. Keep the text and score columns in the shortlist. By default the command preserves shortlist order. Add `--budget 319` to choose up to 319 rows from a larger shortlist by single-reference overlap.

For an exact queue from a bounded window, export a global shortlist with one extra row. For example, use a pooled review budget of 639 for a 638-row window. Then pass `--budget 319 --certify-tail` to evidence generation. The last row supplies an upper bound for excluded rows. If that bound can outrank the reranked cutoff, the command preserves the existing output and reports that the window needs to grow. When the global review returns all eligible rows, rerank that complete list directly.

The evidence tool can also read ordered score manifests directly and do both steps in one process.

```bash
python -m tools.postprocess.contamination_reference_evidence \
  --shard-manifest job-0/manifest.json job-1/manifest.json \
  --reference benchmark.jsonl --ngram-size 13 --threshold 0.3 \
  --budget 319 --candidate-window 2552 --unique-id-key id \
  --require-score-provenance --payload-column id --payload-column text \
  --output review-with-evidence.parquet
```

This path selects the pooled window, verifies scores during one reference scan, then finds the first prefix whose next pooled row certifies the final queue. The output metadata records the certified prefix length. If the supplied window contains every eligible row, the tool can rerank the complete set directly. Increase `--candidate-window` if no prefix can be certified.

When scoring jobs used different orders for the same score fields, pass `--union-payload-columns` with their manifests. The output uses the first shard's score field order.

Parquet writers may use different physical encodings for the same digest field. [Datasets 5.1.0](https://github.com/huggingface/datasets/releases/tag/5.1.0) added compression and dictionary encoding for nested scalar columns, reducing the cost of storing a repeated digest. The queue can read plain and dictionary-encoded shards together when their logical schemas and digests match.

For multi-suite scores, heterogeneous payloads, or overlapping retries, combine the review options as needed.

```shell
python -m tools.postprocess.contamination_review \
    --shards scored-000.parquet scored-001.parquet scored-001-retry.parquet \
    --threshold 0.3 --budget 319 --require-score-provenance \
    --reserve-suite gsm8k 64 --union-payload-columns --unique-id-key id \
    --payload-column id --payload-column text \
    --output review.parquet
```

- `--reserve-suite NAME COUNT` uses the named suite's overlap ratio and matching count to reserve places for rejected records. Supply this option once per desired suite. The scoring recipe must export a named suite breakdown. Use `--suite-breakdown-key` for a customized field name. Shared candidates take one slot, and global ranking fills unused places.
- `--union-payload-columns` preserves optional payload columns and fills absent values with typed nulls. It aligns reordered score struct fields by name when their Arrow types, nullability, and field metadata agree. A queue uses one score storage type, and payload columns with the same name must have compatible Arrow types.
- `--unique-id-key COLUMN` makes each stable non-null string or integer ID eligible for one review slot across all files. Use an ID that stays the same when a shard is retried. Each shortlist uses the best-ranked occurrence of that ID.
- `--payload-column NAME` limits output to the requested top-level columns and the complete score struct. Repeat it to keep multiple columns. This leaves ranking, ID deduplication, and provenance validation intact. The second pass skips other payload columns when their Parquet paths are unambiguous. If you use ID deduplication and want the ID in the output, include it in the projection.
