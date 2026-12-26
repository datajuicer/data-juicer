# Audit overlap across dataset splits

Use this check after splitting a dataset or before distributing an evaluation set.
Supply one or more JSONL or gzip-compressed JSONL shards per split. Reuse the
same name for additional shards.

```bash
python tools/audit_split_overlap.py --key source_id \
  --split train train-01.jsonl --split train train-02.jsonl.gz \
  --split dev dev.jsonl --split test test.jsonl \
  --max-examples 3 --fail-on-overlap
```

For example, if train contains IDs `a, a, b` and dev contains `a, c`, the pair
reports one shared ID and three affected rows:

```json
{
  "shared": 1,
  "affected_rows": {"train": 2, "dev": 1},
  "examples": [
    {"train": {"file": "train-01.jsonl", "line": 1}, "dev": {"file": "dev.jsonl", "line": 1}}
  ]
}
```

- Each pair counts distinct shared values once. A value in three splits
  contributes to three pairs. Duplicates within one split alone do not trigger a match.
- Examples show the first occurrence in each split, ordered by input shard
  and one-based physical line in the first split. Blank lines are skipped.
  Use `--max-examples 0` for totals only. Reports omit the matched values.
- Choose a top-level string or integer key. Integer 1 matches string "1".
  Missing, blank or invalid keys stop the audit. For exact prompt overlap,
  set `--key question`. Add `--normalize-whitespace` to trim and collapse
  runs of whitespace. Case, punctuation and wording remain significant.
- The index stores distinct keys and locations in a temporary SQLite database
  on the local machine. Allow temporary storage for the indexed text. Long
  text columns can use substantially more space than short document IDs.
- The command prints JSON to stdout and normally exits 0. With
  `--fail-on-overlap`, any shared value gives exit status 1. Invalid input
  or usage gives exit status 2.
