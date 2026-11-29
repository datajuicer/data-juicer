"""Select a global contamination review queue from scored Parquet shards."""

import argparse
import heapq
import math
import os
import tempfile
from bisect import bisect_left
from collections import defaultdict
from pathlib import Path
from typing import NamedTuple

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys


class Candidate(NamedTuple):
    ratio: float
    count: int
    shard: int
    row_group: int
    row: int

    def priority(self):
        ratio = -math.inf if math.isnan(self.ratio) else self.ratio
        return ratio, self.count, -self.shard, -self.row_group, -self.row


def _shortlist_batch(rejected, scores, counts, budget):
    if len(rejected) <= budget:
        return rejected, scores, counts

    # Each batch can contribute at most budget rows to the global top-k.
    # The row offset breaks ties before Arrow discards the other candidates.
    ordered_scores = pc.if_else(pc.is_nan(scores), -math.inf, scores)
    keys = pa.table({"score": ordered_scores, "count": counts, "row": rejected})
    positions = pc.select_k_unstable(
        keys, k=budget, sort_keys=[("score", "descending"), ("count", "descending"), ("row", "ascending")]
    )
    return pc.take(rejected, positions), pc.take(scores, positions), pc.take(counts, positions)


def _scan_scores(shards, schema, ratio_key, count_key, threshold, batch_size, budget):
    stats_index = schema.get_field_index(Fields.stats)
    if stats_index < 0 or not pa.types.is_struct(schema[stats_index].type):
        raise ValueError(f"expected a {Fields.stats!r} struct in scored Parquet shards")
    stats_type = schema[stats_index].type
    ratio_index = stats_type.get_field_index(ratio_key)
    if ratio_index < 0 or not pa.types.is_floating(stats_type[ratio_index].type):
        raise ValueError(f"expected a floating-point contamination field {ratio_key!r}")
    count_index = stats_type.get_field_index(count_key)
    if count_index >= 0 and not pa.types.is_integer(stats_type[count_index].type):
        raise ValueError(f"expected an integer matching n-gram count field {count_key!r}")

    rank_keys = [ratio_key, count_key] if count_index >= 0 else [ratio_key]
    columns = [f"{Fields.stats}.{key}" for key in rank_keys]
    # Parquet joins path components with dots. A literal dotted field can
    # collide with a nested path, so use the whole struct for ambiguous names.
    if any("." in key for key in rank_keys) or any(path in schema.names for path in columns):
        columns = [Fields.stats]

    for shard, path in enumerate(shards):
        with pq.ParquetFile(path) as source:
            if not source.schema_arrow.equals(schema, check_metadata=False):
                raise ValueError(f"scored shard schema differs from the first shard: {path}")
            for group in range(source.num_row_groups):
                offset = 0
                for batch in source.iter_batches(batch_size, row_groups=[group], columns=columns):
                    stats = batch.column(Fields.stats)
                    ratios = pc.struct_field(stats, [ratio_key])
                    if ratios.null_count:
                        raise ValueError(f"missing contamination ratio in {path}, row group {group}")
                    # Match the filter predicate, including rejected NaN ratios.
                    rejected = pc.indices_nonzero(pc.invert(pc.less_equal(ratios, threshold)))
                    scores = pc.take(ratios, rejected)
                    if count_index < 0:
                        counts = pa.repeat(0, len(rejected))
                    else:
                        counts = pc.fill_null(pc.take(pc.struct_field(stats, [count_key]), rejected), 0)
                    rejected, scores, counts = _shortlist_batch(rejected, scores, counts, budget)
                    for row, ratio, count in zip(
                        rejected.to_pylist(), scores.to_pylist(), counts.to_pylist(), strict=True
                    ):
                        yield Candidate(ratio, count, shard, group, offset + row)
                    offset += batch.num_rows


def _load_candidates(shards, schema, candidates, batch_size):
    by_file = defaultdict(lambda: defaultdict(list))
    for rank, item in enumerate(candidates):
        by_file[item.shard][item.row_group].append((item.row, rank))

    batches = []
    ranks = []
    for shard, groups in by_file.items():
        with pq.ParquetFile(shards[shard]) as source:
            for group, locations in groups.items():
                locations.sort()
                offsets, row_ranks = zip(*locations, strict=True)
                position = 0
                start = 0
                for batch in source.iter_batches(batch_size, row_groups=[group]):
                    end = start + batch.num_rows
                    stop = bisect_left(offsets, end, lo=position)
                    if stop > position:
                        indices = [offset - start for offset in offsets[position:stop]]
                        batches.append(batch.take(pa.array(indices, type=pa.int64())))
                        ranks.extend(row_ranks[position:stop])
                        position = stop
                        if position == len(offsets):
                            break
                    start = end
                if position != len(offsets):
                    raise ValueError(f"scored shard changed during selection: {shards[shard]}, row group {group}")

    selected = pa.Table.from_batches(batches, schema=schema)
    return selected.take(pc.sort_indices(pa.array(ranks, type=pa.int64())))


def _file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


def build_review_queue(
    shards,
    output,
    *,
    budget,
    threshold,
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    batch_size=2048,
):
    """Write the highest-priority rejected rows to one Parquet review queue."""
    shards = [Path(shard).resolve() for shard in shards]
    output = Path(output).resolve()
    if not shards or len(set(shards)) != len(shards):
        raise ValueError("provide each scored shard path exactly once")
    if output in shards:
        raise ValueError("review output must be distinct from the scored shards")
    if budget <= 0 or batch_size <= 0 or math.isnan(threshold) or threshold < 0:
        raise ValueError("use a positive budget and batch size and a non-negative threshold")

    versions = [_file_version(shard) for shard in shards]
    with pq.ParquetFile(shards[0]) as first:
        schema = first.schema_arrow
    rejected = _scan_scores(shards, schema, ratio_key, count_key, threshold, batch_size, budget)
    candidates = heapq.nlargest(budget, rejected, key=Candidate.priority)
    queue = _load_candidates(shards, schema, candidates, batch_size)
    for shard, version in zip(shards, versions, strict=True):
        if _file_version(shard) != version:
            raise ValueError(f"scored shard changed during selection: {shard}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".parquet", delete=False) as file:
        temporary = Path(file.name)
    try:
        pq.write_table(queue, temporary)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return queue.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", nargs="+", type=Path, required=True, help="Scored Parquet files in input order")
    parser.add_argument("--output", type=Path, required=True, help="Parquet review queue")
    parser.add_argument("--budget", type=int, required=True, help="Shared review budget across all shards")
    parser.add_argument("--threshold", type=float, required=True, help="Overlap threshold used when scoring the shards")
    parser.add_argument("--ratio-key", default=StatsKeys.contamination_ratio)
    parser.add_argument("--count-key", default=StatsKeys.contamination_ngram_count)
    parser.add_argument("--batch-size", type=int, default=2048)
    args = parser.parse_args()
    try:
        rows = build_review_queue(**vars(args))
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    print(f"Wrote {rows} review records to {args.output}")


if __name__ == "__main__":
    main()
