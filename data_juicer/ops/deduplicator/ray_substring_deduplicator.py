"""Distributed exact Unicode window matching with deterministic document ownership."""

import os
import struct
import tempfile
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from itertools import islice
from pathlib import Path
from time import perf_counter
from typing import Optional

import numpy as np
import pyarrow as pa

from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Deduplicator
from ._substring_span_index import (
    INTERVAL_DTYPE,
    RECORD_DTYPE,
    build_audit_record,
    compact_attributed_intervals,
    compute_rolling_fingerprints,
    merge_intervals,
    range_partition_ids,
    rewrite_text_from_spans,
    secondary_substring_hash,
)
from .substring_deduplicator import _audit_type

OP_NAME = "ray_substring_deduplicator"
ray = LazyLoader("ray")


def _tasks(function, jobs, workers, *, metadata=True):
    """Submit bounded (return count, arguments) jobs. Only fetch the last, metadata return."""
    remote = ray.remote(function)
    pending = {}
    results = []

    def collect():
        ready, _ = ray.wait(list(pending), num_returns=1, fetch_local=False)
        ref = ready[0]
        index, refs = pending.pop(ref)
        results[index] = (refs[:-1], ray.get(ref)) if metadata else ref

    try:
        for count, args in jobs:
            if len(pending) >= workers:
                collect()
            refs = remote.options(num_returns=count, max_retries=1, retry_exceptions=[RuntimeError]).remote(*args)
            if count == 1:
                refs = [refs]
            pending[refs[-1]] = len(results), refs
            results.append(None)
        while pending:
            collect()
    finally:
        # Let other in-flight verifiers close their spill files on a failed stage.
        if pending:
            ray.wait(list(pending), num_returns=len(pending), fetch_local=False)
    return results


def _column(block, name, *, text=False):
    if name not in block.column_names:
        raise ValueError(f"Missing column {name!r}")
    column = block.column(name)
    dtype = column.type
    if column.null_count:
        raise ValueError(f"Column {name!r} must be non-null")
    if pa.types.is_string(dtype) or pa.types.is_large_string(dtype):
        return column, "string"
    if not text and pa.types.is_integer(dtype):
        return column, "integer"
    expected = "strings" if text else "uniformly strings or integers"
    raise ValueError(f"Column {name!r} must contain {expected}")


def _inspect_block(block, index, text_key, order_key, source_id_key):
    texts, _ = _column(block, text_key, text=True)
    if any(len(text.as_py()) >= 1 << 32 for text in texts):
        raise ValueError("Document length must be below 2**32 code points")
    order, family = _column(block, order_key)
    keys = order.to_pylist()
    if len(set(keys)) != len(keys):
        raise ValueError(f"Duplicate order_key {order_key!r}")
    if source_id_key is None:
        return index, len(block), family, keys, None, None, None
    ids, id_family = _column(block, source_id_key)
    return index, len(block), family, keys, id_family, ids.to_pylist(), ids.type


def _rank_documents(blocks):
    for field, name in ((2, "order_key"), (4, "source_id_key")):
        if len({block[field] for block in blocks if block[1]}) > 1:
            raise ValueError(f"Inconsistent {name} types across blocks")
    total = sum(block[1] for block in blocks)
    if max(total, len(blocks)) > 1 << 32:
        raise ValueError("Document and block indices must fit in uint32")
    ordered = sorted((key, b, row) for b, _, _, keys, *_ in blocks for row, key in enumerate(keys))
    ranks = [np.empty(block[1], dtype=np.uint32) for block in blocks]
    locations = np.empty((total, 2), dtype=np.uint32)
    for doc, (key, b, row) in enumerate(ordered):
        if doc and key == ordered[doc - 1][0]:
            raise ValueError("Duplicate order_key across blocks")
        ranks[b][row] = doc
        locations[doc] = b, row
    types = {block[6] for block in blocks if block[1]} or {blocks[0][6]}
    dtype = next(iter(types))
    ids = None
    if dtype is not None:
        ids = [blocks[b][5][row] for _, b, row in ordered]
        if len(types) > 1:
            if isinstance(ids[0], str):
                dtype = pa.large_string()
            elif max(ids) < 1 << 63:
                dtype = pa.int64()
            elif min(ids) >= 0:
                dtype = pa.uint64()
            else:
                raise ValueError("Source IDs must fit a common Arrow integer type")
    return ranks, locations, ids, dtype


def _rank_text_keys(*metadata):
    """Keep even the ordering metadata remote if the text itself is used as a key."""
    ranks, locations, ids, dtype = _rank_documents(metadata)
    return (*ranks, locations, ids, (len(locations), dtype))


def _extract_partitioned_postings(block, ranks, text_key, k, partitions, mask):
    chunks = []
    for doc, value in zip(ranks, block.column(text_key)):
        fps = compute_rolling_fingerprints(value.as_py(), k, fingerprint_mask=mask)
        chunk = np.empty(len(fps), dtype=RECORD_DTYPE)
        chunk["fp"], chunk["doc_idx"], chunk["offset"] = fps, doc, np.arange(len(fps), dtype=np.uint32)
        chunks.append(chunk)
    rows = np.concatenate(chunks) if chunks else np.empty(0, dtype=RECORD_DTYPE)
    buckets = range_partition_ids(rows["fp"], partitions).astype(np.uint8)
    ordered = rows[np.argsort(buckets, kind="stable")]
    cuts = np.bincount(buckets, minlength=partitions).cumsum()[:-1]
    return (*np.split(ordered, cuts), (len(rows), rows.nbytes))


def _slice_requests(rows, locations, k):
    """Union equal-width windows per document before sending any slice requests."""
    if not len(rows):
        return {}
    ordered = rows[np.lexsort((rows["offset"], rows["doc_idx"]))]
    docs, offsets = ordered["doc_idx"], ordered["offset"]
    new = (docs[1:] != docs[:-1]) | (offsets[1:] > offsets[:-1] + k)
    cuts = np.flatnonzero(new) + 1
    spans = np.empty(len(cuts) + 1, dtype=INTERVAL_DTYPE)
    spans["doc_idx"] = docs[np.r_[0, cuts]]
    spans["start"] = offsets[np.r_[0, cuts]]
    spans["end"] = offsets[np.r_[cuts, len(rows)] - 1] + k
    spans["owner_doc_idx"] = 0
    return _by_block(spans, locations)


def _by_block(intervals, locations):
    if not len(intervals):
        return {}
    blocks = locations[intervals["doc_idx"], 0]
    order = np.argsort(blocks, kind="stable")
    blocks = blocks[order]
    cuts = np.flatnonzero(blocks[1:] != blocks[:-1]) + 1
    return dict(zip(blocks[np.r_[0, cuts]].tolist(), np.split(intervals[order], cuts)))


def _partition_filter_and_split(threshold, salts, locations, k, *parts):
    rows = np.concatenate(parts)
    rows = rows[np.lexsort((rows["offset"], rows["doc_idx"], rows["fp"]))]
    fp, docs = rows["fp"], rows["doc_idx"]
    repeated = fp[1:] == fp[:-1]
    starts = np.flatnonzero(repeated & ~np.r_[False, repeated[:-1]])
    stops = np.flatnonzero(repeated & ~np.r_[repeated[1:], False]) + 2
    multi = docs[starts] != docs[stops - 1]
    starts, stops = starts[multi], stops[multi]
    hot = stops - starts >= threshold
    # Mark whole ranges with a difference array, including adjacent groups.
    edges = np.zeros(len(rows) + 1, dtype=np.int8)
    kinds = np.where(hot, 2, 1).astype(np.int8)
    edges[starts] += kinds
    edges[stops] -= kinds
    labels = edges[:-1].cumsum(dtype=np.int8)
    normal, hot_rows = rows[labels == 1], rows[labels == 2]
    # Round-robin over all retained hot groups balances both individual
    # fingerprints and the partition, even for skewed document frequencies.
    outputs = [normal, *(np.ascontiguousarray(hot_rows[i::salts]) for i in range(salts))]
    requests = [_slice_requests(output, locations, k) for output in outputs]
    return (*outputs, (requests, (len(normal), len(hot_rows), int(hot.sum()))))


def _reduce_doc_intervals(interval_arrays):
    """Replaying any subset of a block's interval outputs leaves the result unchanged."""
    if not interval_arrays:
        return np.empty(0, dtype=INTERVAL_DTYPE)
    return compact_attributed_intervals(np.concatenate(interval_arrays))


def _fetch_block_slices(block, locations, text_key, requests_by_consumer):
    column = block.column(text_key)
    bundles = []
    size = 0
    for requests in requests_by_consumer:
        # A salt can receive windows from several fingerprint ranges.
        spans = requests[0] if len(requests) == 1 else _reduce_doc_intervals(requests)
        bundle = {}
        for doc, start, end, _ in struct.iter_unpack("<IIII", spans):
            if doc not in bundle:
                text = column[int(locations[doc, 1])].as_py()
                bundle[doc] = ([], [])
            piece = text[start:end]
            size += len(piece.encode("utf-8"))
            bundle[doc][0].append(start)
            bundle[doc][1].append(piece)
        bundles.append(bundle)
    return (*bundles, size)


def _windows(parts, slices, k):
    by_doc = {doc: spans for bundle in slices for doc, spans in bundle.items()}
    for rows in parts:
        for fp, doc, offset in struct.iter_unpack("<QII", rows):
            starts, pieces = by_doc[doc]
            i = bisect_right(starts, offset) - 1
            pos = offset - starts[i]
            yield fp, doc, offset, pieces[i][pos : pos + k]


def _normal_marks(windows, k, budget, scratch, slices, stats):
    """Defer only unseen strings. Each spill preserves document order within every string."""
    pending = []
    current = None
    while True:
        with ExitStack() as stack:
            files = {}
            for fp, doc, start, sub in windows:
                if fp != current:
                    current, owners, used = fp, {}, 0
                owner = owners.get(sub)
                if owner is not None:
                    if doc > owner:
                        yield doc, start, start + k, owner
                elif not owners or used + 4 * k + 96 <= budget:
                    owners[sub] = doc
                    used += 4 * k + 96
                else:
                    # Always admit at least one key, even if every secondary hash collides.
                    salt = struct.pack("<Q", stats["collision_spills"])
                    bucket = secondary_substring_hash(sub, salt) % 16
                    if bucket not in files:
                        path = Path(scratch) / f"{stats['collision_spills']}-{bucket}"
                        files[bucket] = stack.enter_context(path.open("wb"))
                        pending.append(path)
                    files[bucket].write(struct.pack("<QII", fp, doc, start))
        if not pending:
            return
        stats["collision_spills"] += 1
        current = None
        windows = _windows(_read_spill(pending.pop(), budget), slices, k)


def _read_spill(path, budget):
    with path.open("rb") as stream:
        while chunk := stream.read(budget // 16 * 16):
            yield chunk
    path.unlink()


def _route_marks(marks, locations, destinations, memory, stats):
    # Bound the pending buffer, compacting attributed intervals before the shuffle.
    limit = max(64, memory // 32)
    chunks = []
    while True:
        batch = np.fromiter(islice(marks, limit), dtype=INTERVAL_DTYPE)
        if not len(batch):
            break
        chunks.append(compact_attributed_intervals(batch))
    intervals = chunks[0] if len(chunks) == 1 else _reduce_doc_intervals(chunks)
    grouped = _by_block(intervals, locations)
    empty = np.empty(0, dtype=INTERVAL_DTYPE)
    return (*(grouped.get(b, empty) for b in destinations), (intervals.nbytes, stats))


def _verify_normal_partition(rows, k, memory, temp_dir, locations, destinations, *slices):
    stats = {"collision_spills": 0}
    with tempfile.TemporaryDirectory(dir=temp_dir, prefix="dj_ray_substring_") as scratch:
        marks = _normal_marks(_windows([rows], slices, k), k, max(4096, memory // 4), scratch, slices, stats)
        return _route_marks(marks, locations, destinations, memory, stats)


def _overflow_rule(bounds, sub, depth):
    """Split the same way on every shard, even under repeated secondary collisions."""
    if depth < 4:
        return (None, depth, 8)
    # A differing bit guarantees progress even if the secondary hash is constant.
    other = next(iter(bounds))[1]
    index = next(i for i, (a, b) in enumerate(zip(sub, other)) if a != b)
    mask = (ord(sub[index]) ^ ord(other[index])).bit_length() - 1
    return (index, mask, 2)


def _in_bucket(sub, path):
    for (index, salt, count), target in path:
        if index is None:
            bucket = secondary_substring_hash(sub, struct.pack("<Q", salt)) % count
        else:
            bucket = (ord(sub[index]) >> salt) & 1
        if bucket != target:
            return False
    return True


def _hot_pass1_local_min(k, budget, path, num_parts, *inputs):
    bounds = {}
    for fp, doc, _, sub in _windows(inputs[:num_parts], inputs[num_parts:], k):
        if path and not _in_bucket(sub, path):
            continue
        key = (fp, sub)
        if key in bounds:
            low, high = bounds[key]
            bounds[key] = min(doc, low), max(doc, high)
        elif bounds and (len(bounds) + 1) * (4 * k + 160) > budget:
            return {}, _overflow_rule(bounds, sub, len(path))
        else:
            bounds[key] = doc, doc
    return bounds, None


def _merge_hot_bounds(k, budget, depth, *shards):
    # Return the winner map as a Ray task result. It stays in the object store
    # even when a hot window happens to cover an entire input document.
    bounds = {}
    for shard in shards:
        for key, (low, high) in shard.items():
            if key in bounds:
                lo, hi = bounds[key]
                bounds[key] = min(low, lo), max(high, hi)
            elif bounds and (len(bounds) + 1) * (4 * k + 160) > budget:
                return {}, (_overflow_rule(bounds, key[1], depth), False)
            else:
                bounds[key] = low, high
    winners = {key: low for key, (low, high) in bounds.items() if high > low}
    return winners, (None, bool(winners))


def _hot_pass2_mark(winners, k, memory, locations, destinations, num_parts, *inputs):
    def marks():
        for fp, doc, start, sub in _windows(inputs[:num_parts], inputs[num_parts:], k):
            owner = winners.get((fp, sub))
            if owner is not None and doc > owner:
                yield doc, start, start + k, owner

    return _route_marks(marks(), locations, destinations, memory, {})


def _apply_block_intervals(
    block, ranks, interval_arrays, text_key, action, separator, audit_field, source_id_key, ids, id_type, batch_size
):
    intervals = _reduce_doc_intervals(interval_arrays)
    refs = defaultdict(list)
    for doc, start, end, owner in struct.iter_unpack("<IIII", intervals):
        refs[doc].append((owner, start, end))
    lookup = ids.__getitem__ if source_id_key is not None else None
    text_column = block.column(text_key)
    audit_type = _audit_type(id_type)
    audit_chunks, text_chunks = [], []
    for first in range(0, len(block), batch_size):
        audits, texts = [], []
        for row in range(first, min(first + batch_size, len(block))):
            text = text_column[row].as_py()
            attributed = refs.get(int(ranks[row]), [])
            attributed.sort(key=lambda item: (item[1], item[2], item[0]))
            if audit_field is not None:
                audits.append(build_audit_record(len(text), attributed, lookup))
            if action == "rewrite":
                spans = audits[-1]["duplicate_spans"] if audits else merge_intervals([(s, e) for _, s, e in attributed])
                texts.append(rewrite_text_from_spans(text, spans, separator))
        if audits:
            audit_chunks.append(pa.array(audits, type=audit_type))
        if texts:
            text_chunks.append(pa.array(texts, type=text_column.type))
    if action == "rewrite":
        block = block.set_column(
            block.schema.get_field_index(text_key),
            block.schema.field(text_key),
            pa.chunked_array(text_chunks, type=text_column.type),
        )
    if audit_field is not None:
        if audit_field in block.column_names:
            block = block.drop_columns([audit_field])
        block = block.append_column(audit_field, pa.chunked_array(audit_chunks, type=audit_type))
    return block


def _join(block, ranks, config, ids, *intervals):
    text_key, action, separator, audit, source_key, dtype, batch_size = config
    return _apply_block_intervals(
        block, ranks, intervals, text_key, action, separator, audit, source_key, ids, dtype, batch_size
    )


@contextmanager
def _timed(stats, name):
    start = perf_counter()
    try:
        yield
    finally:
        stats["stage_timings_s"][name] += perf_counter() - start


class _Execution:
    """Per-run routing state on the driver. Payloads stay behind Ray object references."""

    def __init__(self, op, workers, stats):
        self.op = op
        self.workers = workers
        self.stats = stats
        self.postings = defaultdict(list)
        self.requests = defaultdict(lambda: defaultdict(list))
        self.slices = defaultdict(dict)
        self.intervals = defaultdict(list)

    def run(self, dataset):
        op = self.op
        with _timed(self.stats, "inspect"):
            self.blocks = dataset.to_arrow_refs()
            if not self.blocks:
                schema = dataset.schema()
                schema = getattr(schema, "base_schema", schema)
                if not isinstance(schema, pa.Schema):
                    raise ValueError("An empty Ray dataset requires an Arrow schema")
                self.blocks = [ray.put(schema.empty_table())]
            jobs = ((1, (block, i, op.text_key, op.order_key, op.source_id_key)) for i, block in enumerate(self.blocks))
            if op.text_key in (op.order_key, op.source_id_key):
                refs = _tasks(_inspect_block, jobs, self.workers, metadata=False)
                (ranked,) = _tasks(_rank_text_keys, [(len(refs) + 3, refs)], self.workers)
                (*self.ranks, self.locations, source_ids), (self.stats["total_docs"], dtype) = ranked
            else:
                metadata = [info for _, info in _tasks(_inspect_block, jobs, self.workers)]
                ranks, locations, ids, dtype = _rank_documents(metadata)
                self.stats["total_docs"] = len(locations)
                self.locations = ray.put(locations)
                source_ids = ray.put(ids) if ids is not None else None
                self.ranks = [ray.put(rank) for rank in ranks]
        if self.stats["total_docs"] > 1:
            self._scatter()
            self._fetch()
            self._verify()
        with _timed(self.stats, "join_apply"):
            config = (
                op.text_key,
                op.action,
                op.replacement_separator,
                op.audit_field,
                op.source_id_key,
                dtype,
                op.batch_size,
            )
            jobs = (
                (1, (block, self.ranks[b], config, source_ids, *self.intervals[b]))
                for b, block in enumerate(self.blocks)
            )
            return ray.data.from_arrow_refs(_tasks(_join, jobs, self.workers, metadata=False))

    def _scatter(self):
        op = self.op
        p, salts = op.num_partitions, op.hot_key_salts
        with _timed(self.stats, "extract"):
            jobs = (
                (p + 1, (block, rank, op.text_key, op.min_length, p, op._fingerprint_mask))
                for block, rank in zip(self.blocks, self.ranks)
            )
            parts = _tasks(_extract_partitioned_postings, jobs, self.workers)
            for _, (count, size) in parts:
                self.stats["total_postings"] += count
                self.stats["shuffle_posting_bytes"] += size
        with _timed(self.stats, "partition_split"):
            jobs = (
                (salts + 2, (op.hot_key_threshold, salts, self.locations, op.min_length, *refs))
                for refs in zip(*(refs for refs, _ in parts))
            )
            for partition, (refs, (requests, counts)) in enumerate(
                _tasks(_partition_filter_and_split, jobs, self.workers)
            ):
                for key, value in zip(("normal_postings", "hot_postings", "hot_fingerprints"), counts):
                    self.stats[key] += value
                for i, (ref, spans) in enumerate(zip(refs, requests)):
                    if spans:
                        # Each normal range has its own consumer. A salt spans all ranges.
                        consumer = partition if i == 0 else p + i - 1
                        self.postings[consumer].append(ref)
                        for block, windows in spans.items():
                            self.requests[block][consumer].append(windows)
            self.stats["candidate_postings"] = self.stats["normal_postings"] + self.stats["hot_postings"]

    def _fetch(self):
        with _timed(self.stats, "slice_fetch"):
            jobs = (
                (len(requests) + 1, (self.blocks[b], self.locations, self.op.text_key, list(requests.values())))
                for b, requests in self.requests.items()
            )
            for (block, requests), (refs, size) in zip(
                self.requests.items(), _tasks(_fetch_block_slices, jobs, self.workers)
            ):
                self.stats["shuffle_slice_bytes"] += size
                for consumer, ref in zip(requests, refs):
                    self.slices[consumer][block] = ref
            self.requests.clear()

    def _collect_marks(self, function, consumers, args):
        destinations = [list(self.slices[i]) for i in consumers]
        jobs = ((len(blocks) + 1, args(i, blocks)) for i, blocks in zip(consumers, destinations))
        for blocks, (refs, (size, extra)) in zip(destinations, _tasks(function, jobs, self.workers)):
            self.stats["shuffle_interval_bytes"] += size
            self.stats["collision_spills"] += extra.get("collision_spills", 0)
            for b, ref in zip(blocks, refs):
                self.intervals[b].append(ref)

    def _verify(self):
        op = self.op
        k, memory = op.min_length, op.max_memory_bytes
        normal = [i for i in self.postings if i < op.num_partitions]
        with _timed(self.stats, "verify_normal"):
            self._collect_marks(
                _verify_normal_partition,
                normal,
                lambda i, blocks: (
                    self.postings[i][0],
                    k,
                    memory,
                    op.temp_dir,
                    self.locations,
                    blocks,
                    *self.slices[i].values(),
                ),
            )
        if not self.stats["hot_postings"]:
            return
        self.stats["hot_key_passes_triggered"] += 1
        salts = [i for i in self.postings if i >= op.num_partitions]
        inputs = {i: (len(self.postings[i]), *self.postings[i], *self.slices[i].values()) for i in salts}
        budget = max(4096, memory // 4)
        paths = [()]
        while paths:
            path = paths.pop()
            with _timed(self.stats, "verify_hot_pass1"):
                jobs = ((2, (k, budget, path, *inputs[i])) for i in salts)
                local = _tasks(_hot_pass1_local_min, jobs, self.workers)
                rule = next((rule for _, rule in local if rule is not None), None)
                if rule is None:
                    args = (k, budget, len(path), *(refs[0] for refs, _ in local))
                    (([winners], (rule, has_winners)),) = _tasks(_merge_hot_bounds, [(2, args)], self.workers)
                if rule is not None:
                    self.stats["hot_bucket_splits"] += 1
                    paths.extend(path + ((rule, target),) for target in range(rule[2]))
                    continue
            if has_winners:
                with _timed(self.stats, "verify_hot_pass2"):
                    self._collect_marks(
                        _hot_pass2_mark,
                        salts,
                        lambda i, blocks: (winners, k, memory, self.locations, blocks, *inputs[i]),
                    )


@OPERATORS.register_module(OP_NAME)
class RaySubstringDeduplicator(Deduplicator):
    """Finds exact repeated text spans across Ray blocks.

    The smallest order key owns each exact window of Unicode code points.
    The operator verifies candidate windows against the original text and
    preserves the input rows in both audit and rewrite modes.
    """

    _supported_exec_modes = ("ray",)

    def __init__(
        self,
        order_key: str = HashKeys.uid,
        min_length: int = 50,
        action: str = "audit",
        replacement_separator: str = "",
        audit_field: Optional[str] = "substring_dedup_audit",
        source_id_key: Optional[str] = None,
        num_partitions: int = 16,
        hot_key_threshold: int = 1024,
        hot_key_salts: int = 4,
        max_memory_bytes: int = 64 * 1024 * 1024,
        batch_size: int = 256,
        num_workers: Optional[int] = None,
        temp_dir: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """Initialize the distributed exact substring deduplicator.

        :param order_key: Column of unique non-null integer or string keys defining document order.
        :param min_length: Minimum number of contiguous Unicode code points to match.
        :param action: Keep text and audit matches ("audit") or replace matches ("rewrite").
        :param replacement_separator: Insert this string once per merged duplicate span.
        :param audit_field: Audit column name. Set to None to disable it in rewrite mode.
        :param source_id_key: Optional column of non-null string or integer identifiers.
        :param num_partitions: Fingerprint range partitions, from 1 to 256.
        :param hot_key_threshold: Posting count triggering two-pass ownership, at least 2.
        :param hot_key_salts: Number of shards for frequent fingerprints, from 2 to 64.
        :param max_memory_bytes: Working budget per verifier, at least 1024 bytes.
        :param batch_size: Number of output rows per Arrow chunk.
        :param num_workers: Maximum concurrent tasks. Defaults to num_proc or cluster CPU count.
        :param temp_dir: Optional worker-local parent directory for collision spill files.
        """
        super().__init__(*args, batch_size=batch_size, **kwargs)
        for name, value, low, high in (
            ("min_length", min_length, 1, None),
            ("num_partitions", num_partitions, 1, 256),
            ("hot_key_threshold", hot_key_threshold, 2, None),
            ("hot_key_salts", hot_key_salts, 2, 64),
            ("max_memory_bytes", max_memory_bytes, 1024, None),
            ("batch_size", batch_size, 1, None),
            ("num_workers", num_workers if num_workers is not None else 1, 1, None),
        ):
            if type(value) is not int or value < low or (high is not None and value > high):
                allowed = f"in [{low}, {high}]" if high is not None else f">= {low}"
                raise ValueError(f"{name} must be an integer {allowed}")
        if not isinstance(order_key, str) or not order_key:
            raise ValueError("order_key must be a non-empty string")
        if not isinstance(action, str) or action not in ("audit", "rewrite"):
            raise ValueError("action must be 'audit' or 'rewrite'")
        if not isinstance(replacement_separator, str):
            raise ValueError("replacement_separator must be a string")
        if source_id_key is not None and (not isinstance(source_id_key, str) or not source_id_key):
            raise ValueError("source_id_key must be a non-empty string or None")
        if action == "audit" or audit_field is not None:
            if (
                not isinstance(audit_field, str)
                or not audit_field
                or audit_field in (self.text_key, order_key, source_id_key)
            ):
                raise ValueError("audit_field must be a non-empty column name distinct from text, order and source IDs")
        if temp_dir is not None:
            try:
                temp_dir = os.fspath(temp_dir)
            except TypeError as exc:
                raise ValueError("temp_dir must be a non-empty string or path") from exc
            if not isinstance(temp_dir, str) or not temp_dir:
                raise ValueError("temp_dir must be a non-empty string or path")
        self.order_key = order_key
        self.min_length = min_length
        self.action = action
        self.replacement_separator = replacement_separator
        self.audit_field = audit_field
        self.source_id_key = source_id_key
        self.num_partitions = num_partitions
        self.hot_key_threshold = hot_key_threshold
        self.hot_key_salts = hot_key_salts
        self.max_memory_bytes = max_memory_bytes
        self.num_workers = num_workers
        self.temp_dir = temp_dir
        self._fingerprint_mask = None
        self._last_run_stats = {}

    def run(self, dataset, **kwargs):
        stages = (
            "inspect",
            "extract",
            "partition_split",
            "slice_fetch",
            "verify_normal",
            "verify_hot_pass1",
            "verify_hot_pass2",
            "join_apply",
        )
        stats = dict(
            total_docs=0,
            total_postings=0,
            candidate_postings=0,
            normal_postings=0,
            hot_postings=0,
            hot_fingerprints=0,
            hot_key_passes_triggered=0,
            shuffle_posting_bytes=0,
            shuffle_slice_bytes=0,
            shuffle_interval_bytes=0,
            num_partitions=self.num_partitions,
            hot_key_salts=self.hot_key_salts,
            stage_timings_s=dict.fromkeys(stages, 0.0),
            collision_spills=0,
            hot_bucket_splits=0,
        )
        try:
            if not isinstance(dataset, ray.data.Dataset):
                raise NotImplementedError(
                    "RaySubstringDeduplicator supports Ray datasets only; use SubstringDeduplicator for standalone execution."
                )
            workers = self.num_workers or self.num_proc
            if type(workers) is not int or workers < 1:
                workers = max(1, int(ray.cluster_resources().get("CPU", 1)))
            return _Execution(self, workers, stats).run(dataset)
        finally:
            stats["total_shuffle_bytes"] = sum(
                stats[f"shuffle_{kind}_bytes"] for kind in ("posting", "slice", "interval")
            )
            self._last_run_stats = stats
