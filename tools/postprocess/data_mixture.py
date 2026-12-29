import argparse
import math
import random
import re
import shlex
from itertools import repeat
from pathlib import Path

import numpy as np
import pyarrow as pa

from data_juicer.core.data.dataset_builder import DatasetBuilder, rewrite_cli_datapath
from data_juicer.core.exporter import Exporter
from data_juicer.utils.data_mixture import (
    build_token_counter,
    quality_weighted_indices,
    shard_manifest_path,
    write_streamed_jsonl_shards,
)

MIXTURE_BATCH_ROWS = 1024
MIXTURE_GATHER_ROWS = 65536
MIXTURE_GATHER_BYTES = 64 * 1024**2


def parse_args():
    """Parse all arguments."""
    parser = argparse.ArgumentParser(description="Mix multiple datasets Arguments")
    parser.add_argument(
        "--data_path",
        nargs="+",
        required=True,
        help="Path to datasets. Accepted format:"
        "1) a single data path, 2) multiple datasets in the"
        "form: dataset1-weight dataset1-path dataset2-weight "
        "dataset2-path ...",
    )

    parser.add_argument(
        "--export_path",
        default="mixed.jsonl",
        help="Path to save the mixed dataset. " "Supported suffixes include " '["jsonl", "json", "parquet"]',
    )

    parser.add_argument(
        "--export_shard_size",
        type=int,
        default=0,
        help="Shard size of exported dataset in Byte. In "
        "default, it's 0, which means export the whole "
        "dataset into only one file. If it's set a "
        "positive number, the exported dataset will be "
        "split into several dataset shards, and the max "
        "size of each shard won't larger than the "
        "export_shard_size",
    )

    parser.add_argument("--max_samples", type=int, default=None, help="Number of samples of mixed dataset.")

    parser.add_argument("--num_proc", type=int, default=4, help="Number of processes to process dataset.")

    parser.add_argument(
        "--shuffle",
        action="store_true",
        help="Globally shuffle the mixed rows before exporting (seeded by --seed).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed for per-source sampling and global ordering.")
    parser.add_argument(
        "--shard_by_tokens",
        action="store_true",
        help="Write .jsonl shards bounded by --token_budget instead of --export_shard_size bytes.",
    )
    parser.add_argument(
        "--token_budget",
        type=int,
        default=None,
        help="Maximum tokens per shard when --shard_by_tokens is set. "
        "A single row larger than the budget is allowed to exceed it.",
    )
    parser.add_argument(
        "--publish_manifest",
        action="store_true",
        help="Publish token-budget JSONL shards through an atomic <export_path>.manifest.json.",
    )
    parser.add_argument(
        "--tokenizer",
        default="whitespace",
        help="Token counter: 'whitespace' (default, no model), 'tiktoken', " "or a Hugging Face tokenizer name.",
    )
    parser.add_argument(
        "--text_field",
        default="text",
        help="Field used for token counting (default: text).",
    )
    parser.add_argument(
        "--quality_field",
        default=None,
        help="Optional numeric field; rows are ordered with weights (1 + quality) ** --quality_weight.",
    )
    parser.add_argument(
        "--quality_weight",
        type=float,
        default=0.0,
        help="Exponent for quality-aware sampling. 0 disables the quality weighting.",
    )

    args = parser.parse_args()
    if args.max_samples is not None and args.max_samples <= 0:
        parser.error("--max_samples must be a positive integer")
    if args.shard_by_tokens and (args.token_budget is None or args.token_budget <= 0):
        parser.error("--shard_by_tokens requires a positive --token_budget")
    if args.publish_manifest and not args.shard_by_tokens:
        parser.error("--publish_manifest requires --shard_by_tokens and a .jsonl export path")
    if args.shard_by_tokens and re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", args.export_path):
        parser.error("--shard_by_tokens requires a local .jsonl export path")
    if args.shard_by_tokens and Path(args.export_path).suffix.lower() != ".jsonl":
        parser.error("--shard_by_tokens requires a .jsonl export path")
    if not math.isfinite(args.quality_weight) or args.quality_weight < 0:
        parser.error("--quality_weight must be finite and >= 0")

    return args


def _order_dataset(dataset, args):
    if args.quality_field:
        if args.quality_field in dataset.column_names:
            quality = dataset.select_columns(args.quality_field)
            values = (row[args.quality_field] for row in _iter_rows(quality))
        else:
            values = repeat(None, len(dataset))
        order = quality_weighted_indices(values, args.quality_weight, args.seed)
    elif args.shuffle:
        order = list(range(len(dataset)))
    else:
        return dataset
    if args.shuffle:
        random.Random(args.seed).shuffle(order)
    return dataset.select(order)


def _iter_rows(dataset):
    """Read raw Arrow rows in logical order, as Dataset.to_list() does."""
    table = dataset.data.table
    if dataset._indices is None:
        for batch in table.to_reader(max_chunksize=MIXTURE_BATCH_ROWS):
            yield from batch.to_pylist()
        return

    # A Dataset selection stores physical indices into the unchanged Arrow data.
    # Group each output window by its source batch to avoid taking one row at a
    # time or copying all the source chunks for each window.
    batches = table.to_batches()
    offsets = np.cumsum([0, *(len(batch) for batch in batches)])
    indices = dataset._indices.column(0)
    # Scale the window down for wider records to limit temporary payload copies.
    mean_row_bytes = max(1, table.nbytes // max(1, table.num_rows))
    gather_rows = min(MIXTURE_GATHER_ROWS, max(1, MIXTURE_GATHER_BYTES // mean_row_bytes))
    for start in range(0, len(indices), gather_rows):
        positions = indices.slice(start, gather_rows).to_numpy().astype(np.int64, copy=False)
        sources = np.searchsorted(offsets[1:], positions, side="right")
        grouped = np.argsort(sources, kind="stable")
        cuts = np.flatnonzero(np.diff(sources[grouped])) + 1
        rows = [None] * len(positions)
        for group in np.split(grouped, cuts):
            source = sources[group[0]]
            taken = batches[source].take(pa.array(positions[group] - offsets[source]))
            for output_index, row in zip(group, taken.to_pylist(), strict=True):
                rows[output_index] = row
        yield from rows


def run_mixture():
    """
    Mix multiple datasets into one dataset.

    `data_path` with optional weight(1.0 as default), e.g.
        1) a single data path
        2) multiple datasets in the format: <w1> dataset1-path
           <w2> dataset1-file  <w3> dataset3-path ...

    When `--shard_by_tokens` is set the tool writes JSONL shards bounded by
    `--token_budget`; otherwise it keeps the legacy byte-sharded Exporter path.
    """
    args = parse_args()
    data_path = shlex.join(args.data_path)
    args.dataset = rewrite_cli_datapath(data_path, max_sample_num=args.max_samples)
    if args.shard_by_tokens:
        args.text_keys = [args.text_field]
    # random.Random accepts signed integer seeds by magnitude, while NumPy requires a nonnegative seed.
    dataset_builder = DatasetBuilder(args, sample_seed=abs(args.seed))
    dataset = dataset_builder.load_dataset(num_proc=args.num_proc, validate_unsampled_sources=args.shard_by_tokens)
    dataset = _order_dataset(dataset, args)

    if not args.shard_by_tokens:
        exporter = Exporter(
            export_path=args.export_path,
            export_shard_size=args.export_shard_size,
            num_proc=args.num_proc,
            export_stats=False,
        )
        exporter.export(dataset)
        return

    written, count, tokens = write_streamed_jsonl_shards(
        (Exporter._row_to_json_serializable(row) for row in _iter_rows(dataset)),
        args.export_path,
        budget=args.token_budget,
        token_counter=build_token_counter(args.tokenizer),
        text_field=args.text_field,
        publish_manifest=args.publish_manifest,
    )
    print(f"wrote {len(written)} shard(s), {count} rows, {tokens} tokens (budget {args.token_budget}/shard)")
    if args.publish_manifest:
        print(f"published {shard_manifest_path(Path(args.export_path))}")


if __name__ == "__main__":
    run_mixture()
