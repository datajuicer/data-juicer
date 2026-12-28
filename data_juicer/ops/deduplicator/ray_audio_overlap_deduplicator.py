"""Distributed audio excerpt detection with worker-local decoding and verification."""

from collections import defaultdict
from functools import lru_cache
from time import perf_counter
from typing import NamedTuple, Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from pydantic import PositiveInt

from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Deduplicator
from ._audio_overlap_fingerprint import (
    POSTING_DTYPE,
    VOTE_DTYPE,
    FingerprintConfig,
    deserialize_fingerprint,
    emit_offset_votes,
    extract_audio_fingerprint,
    landmark_shard_id,
    reduce_top_candidates,
    resolve_overlaps_and_audit,
    serialize_fingerprint,
    suppress_ubiquitous,
    verify_contiguous_overlap,
)
from .audio_overlap_deduplicator import _audit_column

OP_NAME = "ray_audio_overlap_deduplicator"
ray = LazyLoader("ray")


def _tasks(function, jobs, workers, *, metadata=True):
    """Run bounded (return count, args) jobs in parallel. Only fetch the final metadata return."""
    remote = ray.remote(function)
    pending = {}
    results = []

    def collect():
        ready, _ = ray.wait(list(pending), num_returns=1, fetch_local=False)
        ref = ready[0]
        index, refs = pending.pop(ref)
        results[index] = (refs[:-1], ray.get(ref)) if metadata else ref

    for count, args in jobs:
        if len(pending) >= workers:
            collect()
        refs = remote.options(num_returns=count).remote(*args)
        if count == 1:
            refs = [refs]
        pending[refs[-1]] = len(results), refs
        results.append(None)
    while pending:
        collect()
    return results


class _BlockInfo(NamedTuple):
    index: int
    size: int
    family: str
    keys: list
    counts: list
    source_ids: Optional[list]
    id_type: pa.DataType


def _inspect_block(block, block_idx, audio_key, order_key, source_id_key):
    if order_key not in block.column_names:
        raise ValueError(f"Missing order_key column {order_key!r}")
    order = block[order_key]
    if order.null_count:
        raise ValueError("order_key must not contain nulls")
    if pa.types.is_integer(order.type):
        family = "integer"
    elif pa.types.is_string(order.type) or pa.types.is_large_string(order.type):
        family = "string"
    else:
        raise ValueError("order_key must have integer or string type")
    keys = order.to_pylist()
    if len(set(keys)) != len(keys):
        raise ValueError("order_key must be unique within each block")

    counts = [0] * len(block)
    if audio_key in block.column_names:
        audio = block[audio_key]
        if pa.types.is_list(audio.type) or pa.types.is_large_list(audio.type):
            counts = pc.list_value_length(audio).fill_null(0).to_pylist()
        elif not pa.types.is_null(audio.type):
            for i, scalar in enumerate(audio):
                items = scalar.as_py()
                if items is not None:
                    if not isinstance(items, (list, tuple)):
                        raise ValueError(f"{audio_key!r} must contain lists of audio items")
                    counts[i] = len(items)

    source_ids, id_type = None, pa.string()
    if source_id_key is not None:
        if source_id_key not in block.column_names:
            raise ValueError(f"Missing source_id_key column {source_id_key!r}")
        if source_id_key == audio_key:
            raise ValueError("source_id_key cannot refer to the audio payload")
        source_ids = keys if source_id_key == order_key else block[source_id_key].to_pylist()
        id_type = block[source_id_key].type
    return _BlockInfo(block_idx, len(block), family, keys, counts, source_ids, id_type)


class _Ranking(NamedTuple):
    block_doc_ranks: list
    block_track_starts: list
    doc_audio_counts: list
    track_docs: np.ndarray
    track_audios: np.ndarray
    track_blocks: np.ndarray
    source_ids: Optional[list]
    id_type: pa.DataType


def _rank_documents(infos):
    """Use one global ownership order for both voting and the retained-source check."""
    if len({info.family for info in infos if info.size}) > 1:
        raise ValueError("order_key must have a consistent type across blocks")
    rows = sorted((key, info.index, r) for info in infos for r, key in enumerate(info.keys))
    counts = [infos[b].counts[r] for _, b, r in rows]
    total = sum(counts)
    if max(len(rows), total) >= 2**32:
        raise ValueError("Document or track count exceeds the uint32 index range")
    ranks = [np.empty(info.size, np.uint32) for info in infos]
    starts = [np.empty(info.size, np.uint32) for info in infos]
    track_docs = np.repeat(np.arange(len(rows), dtype=np.uint32), counts)
    track_audios = np.empty(total, np.uint32)
    track_blocks = np.empty(total, np.uint32)
    tid = 0
    for doc, (key, b, r) in enumerate(rows):
        if doc and key == rows[doc - 1][0]:
            raise ValueError("order_key must be unique across blocks")
        ranks[b][r], starts[b][r] = doc, tid
        end = tid + counts[doc]
        track_blocks[tid:end] = b
        track_audios[tid:end] = np.arange(counts[doc], dtype=np.uint32)
        tid = end

    source_ids, id_type = None, pa.string()
    if infos[0].source_ids is not None:
        source_ids = [infos[b].source_ids[r] for _, b, r in rows]
        schemas = [pa.schema([("id", info.id_type)]) for info in infos]
        id_type = pa.unify_schemas(schemas, promote_options="permissive").field("id").type
    return _Ranking(ranks, starts, counts, track_docs, track_audios, track_blocks, source_ids, id_type)


def _partition(values, labels, partitions):
    """Group fixed-width records into contiguous arrays with one stable sort."""
    boundaries = np.bincount(labels, minlength=partitions).cumsum()[:-1]
    return np.split(values[np.argsort(labels, kind="stable")], boundaries)


def _extract_block_fingerprints(block, track_starts, audio_key, cfg):
    store, silence, repetitive, parts = {}, [], [], []
    if audio_key in block.column_names:
        for start, row in zip(track_starts, block[audio_key]):
            for idx, item in enumerate(row.as_py() or []):
                tid = int(start) + idx
                fp = extract_audio_fingerprint(item, cfg)
                store[tid] = serialize_fingerprint(fp)
                silence.append(fp.suppressed_silence_frames)
                repetitive.append(fp.suppressed_repetitive_landmarks)
                part = np.empty(len(fp.landmarks), POSTING_DTYPE)
                part["landmark"], part["track_id"], part["frame"] = fp.landmarks["landmark"], tid, fp.landmarks["frame"]
                parts.append(part)
    postings = np.concatenate(parts) if parts else np.empty(0, POSTING_DTYPE)
    partitions = cfg.num_index_partitions
    shards = _partition(postings, landmark_shard_id(postings["landmark"], partitions), partitions)
    meta = (
        list(store),
        silence,
        repetitive,
        len(postings),
        postings.nbytes,
        sum(map(len, store.values())),
        list(map(len, shards)),
    )
    return *shards, store, meta


def _reduce_posting_shard(max_df, partitions, track_docs, *shards):
    records, hot, suppressed = suppress_ubiquitous(np.concatenate(shards), max_df)
    parts = [[] for _ in range(partitions)]
    for votes in emit_offset_votes(records, track_docs):
        for bucket, chunk in enumerate(_partition(votes, votes["dst_track"] % partitions, partitions)):
            if len(chunk):
                parts[bucket].append(chunk)
    buckets = [np.concatenate(pieces) if pieces else np.empty(0, VOTE_DTYPE) for pieces in parts]
    count = sum(map(len, buckets))
    # Include occupied bucket IDs so the driver never schedules an empty reduction.
    active = [i for i, bucket in enumerate(buckets) if len(bucket)]
    return *buckets, (hot, suppressed, count, count * VOTE_DTYPE.itemsize, active)


def _reduce_target_votes(cfg, *buckets):
    return reduce_top_candidates(np.concatenate(buckets), cfg)


def _fetch_candidate_fingerprints(store, requests):
    bundles = [{tid: store[tid] for tid in tids} for tids in requests]
    return *bundles, sum(len(blob) for bundle in bundles for blob in bundle.values())


def _verify_candidate_bucket(candidates, cfg, *bundles):
    blobs = {tid: blob for bundle in bundles for tid, blob in bundle.items()}

    @lru_cache(maxsize=256)
    def load(tid):
        return deserialize_fingerprint(blobs[tid])

    overlaps = []
    for src, dst, delta in candidates:
        match = verify_contiguous_overlap(load(src), load(dst), delta, cfg)
        if match is not None:
            overlaps.append((src, dst, match))
    return overlaps, len(candidates)


def _apply_block_decisions(block, keep, audit, action, audit_field, id_type):
    if action == "remove":
        block = block.filter(pa.array(keep, type=pa.bool_()))
    if audit_field is not None:
        if audit_field in block.column_names:
            block = block.drop([audit_field])
        block = block.append_column(audit_field, _audit_column(audit, id_type))
    return block


def _fetch_bundles(stores, track_blocks, candidates, workers):
    """Route each required fingerprint once per requesting bucket, grouped by owner."""
    requests = defaultdict(lambda: defaultdict(list))
    unique = set()
    for bucket, pairs in candidates.items():
        needed = {tid for src, dst, _ in pairs for tid in (src, dst)}
        unique.update(needed)
        for tid in sorted(needed):
            requests[int(track_blocks[tid])][bucket].append(tid)

    jobs = ((len(req) + 1, (stores[b], list(req.values()))) for b, req in requests.items())
    bundles, fetched = defaultdict(list), 0
    for req, (refs, size) in zip(requests.values(), _tasks(_fetch_candidate_fingerprints, jobs, workers)):
        fetched += size
        for bucket, ref in zip(req, refs):
            bundles[bucket].append(ref)
    return bundles, fetched, len(unique)


def _extract(blocks, ranks, audio_key, cfg, workers):
    partitions = cfg.num_index_partitions
    owners = [b for b, starts in enumerate(ranks.block_track_starts) if len(starts)]
    jobs = ((partitions + 2, (blocks[b], ranks.block_track_starts[b], audio_key, cfg)) for b in owners)
    stores, shards = {}, defaultdict(list)
    silence, repetitive = [0] * len(ranks.track_docs), [0] * len(ranks.track_docs)
    counts = [0] * partitions
    store_bytes = 0
    for b, (refs, meta) in zip(owners, _tasks(_extract_block_fingerprints, jobs, workers)):
        tids, silent, repeated, _, _, size, lengths = meta
        stores[b] = refs[-1]
        store_bytes += size
        for tid, s, r in zip(tids, silent, repeated):
            silence[tid], repetitive[tid] = s, r
        for p, n in enumerate(lengths):
            if n:
                shards[p].append(refs[p])
                counts[p] += n
    return stores, shards, silence, repetitive, counts, store_bytes


def _vote(shards, track_docs, cfg, workers):
    partitions = cfg.num_index_partitions
    max_df = cfg.effective_max_df(len(track_docs))
    docs_ref = ray.put(track_docs)
    jobs = ((partitions + 1, (max_df, partitions, docs_ref, *refs)) for refs in shards.values())
    buckets, ubiquitous = defaultdict(list), [0] * len(track_docs)
    hot_keys = vote_bytes = 0
    for refs, (hot, suppressed, _, size, active) in _tasks(_reduce_posting_shard, jobs, workers):
        hot_keys += hot
        vote_bytes += size
        for tid, count in suppressed.items():
            ubiquitous[tid] += count
        for b in active:
            buckets[b].append(refs[b])
    return buckets, ubiquitous, hot_keys, vote_bytes


def _candidates(buckets, cfg, workers, num_tracks):
    jobs = ((1, (cfg, *refs)) for refs in buckets.values())
    candidates, truncations = {}, [0] * num_tracks
    for b, (_, (pairs, truncated)) in zip(buckets, _tasks(_reduce_target_votes, jobs, workers)):
        if pairs:
            candidates[b] = pairs
        for tid, count in truncated.items():
            truncations[tid] = count
    return candidates, truncations


@OPERATORS.register_module(OP_NAME)
class RayAudioOverlapDeduplicator(Deduplicator):
    """Detects time-shifted audio excerpts across Ray blocks and audits their aligned spans.

    Orders rows by a stable key. Workers exchange sharded landmarks, offset
    votes and compact fingerprints for bounded candidate verification.
    """

    _supported_exec_modes = ("ray",)

    def __init__(
        self,
        order_key: str = HashKeys.uid,
        action: str = "audit",
        audit_field: Optional[str] = "audio_overlap_audit",
        source_id_key: Optional[str] = None,
        sample_rate: PositiveInt = 8000,
        n_fft: PositiveInt = 512,
        hop_length: PositiveInt = 256,
        min_overlap_seconds: float = 10.0,
        min_full_coverage_ratio: float = 0.95,
        silence_rms_threshold: float = 1e-3,
        max_landmark_df: Optional[PositiveInt] = None,
        max_landmark_df_ratio: float = 0.10,
        min_matched_landmarks: PositiveInt = 10,
        max_gap_seconds: float = 3.0,
        offset_tolerance_frames: PositiveInt = 2,
        min_spectral_correlation: float = 0.50,
        max_candidates_per_target: PositiveInt = 32,
        num_partitions: PositiveInt = 16,
        num_workers: Optional[PositiveInt] = None,
        *args,
        **kwargs,
    ):
        """
        :param order_key: Unique non-null integer or string column defining ownership order.
        :param action: 'audit' keeps every row. 'remove' drops covered single-audio rows.
        :param audit_field: Output column, or None to disable annotations.
        :param source_id_key: Optional original row identifier column.
        :param sample_rate: Mono analysis rate in Hz.
        :param n_fft: Hann window size in samples.
        :param hop_length: Samples between adjacent frames.
        :param min_overlap_seconds: Minimum continuous verified duration.
        :param min_full_coverage_ratio: Fraction of the target required for removal.
        :param silence_rms_threshold: Absolute RMS floor for active frames.
        :param max_landmark_df: Optional absolute track frequency cap.
        :param max_landmark_df_ratio: Fractional frequency cap with a floor of 20 tracks.
        :param min_matched_landmarks: Minimum distinct aligned anchor pairs.
        :param max_gap_seconds: Maximum gap between successive matched anchors.
        :param offset_tolerance_frames: Allowed jitter in the relative offset.
        :param min_spectral_correlation: Minimum mean temporal band correlation.
        :param max_candidates_per_target: Maximum earlier tracks verified per target.
        :param num_partitions: Number of landmark shards and target buckets (1–4096).
        :param num_workers: Concurrent tasks per stage. Defaults to num_proc or the cluster CPU count.
        """
        super().__init__(*args, **kwargs)
        if not isinstance(order_key, str) or not order_key.strip() or order_key == self.audio_key:
            raise ValueError("order_key must be a nonempty column name distinct from audio_key")
        if action not in ("audit", "remove"):
            raise ValueError("action must be 'audit' or 'remove'")
        for name, key in (("audit_field", audit_field), ("source_id_key", source_id_key)):
            if key is not None and (not isinstance(key, str) or not key.strip()):
                raise ValueError(f"{name} must be a nonempty column name or None")
        if audit_field is not None and audit_field in (self.audio_key, order_key, source_id_key):
            raise ValueError("audit_field must differ from audio_key, order_key and source_id_key")
        if type(num_partitions) is not int or not 1 <= num_partitions <= 4096:
            raise ValueError("num_partitions must be an integer in [1, 4096]")
        if num_workers is not None and (type(num_workers) is not int or num_workers < 1):
            raise ValueError("num_workers must be a positive integer or None")
        self.order_key = order_key
        self.action, self.audit_field, self.source_id_key = action, audit_field, source_id_key
        self.num_partitions, self.num_workers = num_partitions, num_workers
        self.cfg = FingerprintConfig(
            sample_rate=sample_rate,
            n_fft=n_fft,
            hop_length=hop_length,
            min_overlap_seconds=min_overlap_seconds,
            min_full_coverage_ratio=min_full_coverage_ratio,
            silence_rms_threshold=silence_rms_threshold,
            max_landmark_df=max_landmark_df,
            max_landmark_df_ratio=max_landmark_df_ratio,
            min_matched_landmarks=min_matched_landmarks,
            max_gap_seconds=max_gap_seconds,
            offset_tolerance_frames=offset_tolerance_frames,
            min_spectral_correlation=min_spectral_correlation,
            max_candidates_per_target=max_candidates_per_target,
            num_index_partitions=num_partitions,
        )
        self.cfg.validate()
        self.last_run_stats = {}

    def run(self, dataset, **kwargs):
        self.last_run_stats = {}
        if not isinstance(dataset, ray.data.Dataset):
            raise NotImplementedError(
                "ray_audio_overlap_deduplicator requires a Ray dataset; "
                "use audio_overlap_deduplicator for standalone execution."
            )
        workers = self.num_workers
        if workers is None:
            workers = (
                self.num_proc
                if type(self.num_proc) is int and self.num_proc > 0
                else max(1, int(ray.cluster_resources().get("CPU", 1)))
            )

        timings = {}
        start = perf_counter()

        def mark(stage):
            nonlocal start
            now = perf_counter()
            timings[stage] = now - start
            start = now

        blocks = dataset.to_arrow_refs()
        if not blocks:
            schema = dataset.schema()
            schema = getattr(schema, "base_schema", schema)
            if not isinstance(schema, pa.Schema):
                raise ValueError(f"Missing order_key column {self.order_key!r} on an empty dataset")
            blocks = [ray.put(schema.empty_table())]
        jobs = ((1, (block, b, self.audio_key, self.order_key, self.source_id_key)) for b, block in enumerate(blocks))
        ranks = _rank_documents([info for _, info in _tasks(_inspect_block, jobs, workers)])
        tracks = len(ranks.track_docs)
        mark("inspect_rank")

        stores, shards, silence, repetitive, counts, store_bytes = _extract(
            blocks, ranks, self.audio_key, self.cfg, workers
        )
        mark("extract")
        buckets, ubiquitous, hot, vote_bytes = _vote(shards, ranks.track_docs, self.cfg, workers)
        del shards
        mark("vote")
        candidates, truncations = _candidates(buckets, self.cfg, workers, tracks)
        del buckets
        mark("reduce")

        overlaps = []
        fetched_bytes = fetched_tracks = 0
        if candidates:
            bundles, fetched_bytes, fetched_tracks = _fetch_bundles(stores, ranks.track_blocks, candidates, workers)
        del stores
        mark("fetch")
        if candidates:
            jobs = ((1, (pairs, self.cfg, *bundles[b])) for b, pairs in candidates.items())
            for _, (matches, _) in _tasks(_verify_candidate_bucket, jobs, workers):
                overlaps.extend(matches)
            del bundles
        mark("verify")

        keep, audit, removed = resolve_overlaps_and_audit(
            ranks.doc_audio_counts,
            ranks.track_docs,
            ranks.track_audios,
            overlaps,
            self.action,
            self.cfg.min_full_coverage_ratio,
            ranks.source_ids,
            silence=silence,
            repetitive=repetitive,
            ubiquitous=ubiquitous,
            truncations=truncations,
        )

        def decisions():
            for block, docs in zip(blocks, ranks.block_doc_ranks):
                mask = [keep[d] for d in docs]
                records = [audit[d] for d in docs if keep[d]] if self.audit_field is not None else None
                yield 1, (block, mask, records, self.action, self.audit_field, ranks.id_type)

        result = ray.data.from_arrow_refs(_tasks(_apply_block_decisions, decisions(), workers, metadata=False))
        mark("resolve_apply")

        postings = sum(counts)
        posting_bytes = postings * POSTING_DTYPE.itemsize
        self.last_run_stats = dict(
            num_docs=len(keep),
            num_tracks=tracks,
            num_partitions=self.num_partitions,
            num_workers=workers,
            index_bytes=posting_bytes,
            posting_shuffle_bytes=posting_bytes,
            vote_shuffle_bytes=vote_bytes,
            candidate_fp_fetch_bytes=fetched_bytes,
            fp_store_bytes=store_bytes,
            total_shuffle_bytes=posting_bytes + vote_bytes + fetched_bytes,
            candidate_tracks_fetched=fetched_tracks,
            suppressed_silence_frames=sum(silence),
            suppressed_repetitive_landmarks=sum(repetitive),
            suppressed_ubiquitous_landmarks=hot,
            suppressed_ubiquitous_postings=sum(ubiquitous),
            candidate_truncations=sum(truncations),
            truncated=any(truncations),
            partition_posting_counts=counts,
            partition_max_postings=max(counts),
            partition_skew_ratio=max(counts) / (postings / len(counts)) if postings else 1.0,
            verified_overlaps=len(overlaps),
            removed_rows=len(removed),
            stage_timings_s=timings,
        )
        return result
