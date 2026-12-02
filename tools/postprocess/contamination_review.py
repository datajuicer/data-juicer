"""Select a global contamination review queue from scored Parquet shards.

Arrow JSON stats use the stored numbers by default. The Datasets decoder can
replay the numeric comparisons used by a standalone Data-Juicer filter.
"""

import argparse
import hashlib
import heapq
import json
import math
import os
import re
import tempfile
from bisect import bisect_left
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.contamination_provenance import contamination_provenance_key

SHARD_MANIFEST_VERSION = 1
_REASONS_COLUMN = "selection_reasons"
_REASONS_TYPE = pa.list_(
    pa.struct(
        [
            ("kind", pa.string()),
            ("name", pa.string()),
            ("shard", pa.int64()),
            ("row_group", pa.int64()),
            ("row", pa.int64()),
        ]
    )
)


class Candidate(NamedTuple):
    ratio: float
    count: int
    shard: int
    row_group: int
    row: int
    identity: str | int | None = None

    def priority(self):
        ratio = -math.inf if math.isnan(self.ratio) else self.ratio
        return ratio, self.count, -self.shard, -self.row_group, -self.row

    def selection_key(self):
        return self.identity if self.identity is not None else (self.shard, self.row_group, self.row)


def _shortlist_batch(rejected, scores, counts, budget, identities=None, *, cutoff=None):
    if cutoff is not None:
        worst_score, worst_count = cutoff
        values = scores.to_numpy()
        tied = values == worst_score
        if worst_score == -math.inf:
            tied |= np.isnan(values)
        # Existing candidates arrived in earlier batches. At equal score and
        # count their shard and row positions win the tie.
        keep = np.flatnonzero((values > worst_score) | (tied & (counts.to_numpy() > worst_count)))
        if len(keep) == 0:
            return rejected.slice(0, 0), scores.slice(0, 0), counts.slice(0, 0)
        if len(keep) != len(rejected):
            rejected, scores, counts = (pc.take(column, keep) for column in (rejected, scores, counts))

    order = [("score", "descending"), ("count", "descending"), ("row", "ascending")]
    if identities is not None:
        encoded = pc.dictionary_encode(pc.take(identities, rejected))
        duplicates = len(rejected) - len(encoded.dictionary)
        if duplicates:
            # Repeated IDs must compete once before applying the batch's budget.
            table = pa.table(
                {"score": pc.if_else(pc.is_nan(scores), -math.inf, scores), "count": counts, "row": rejected}
            )
            # At most `duplicates` rows can be discarded from a ranked prefix.
            # Select a prefix only when it is small enough to justify the heap.
            limit = budget + duplicates
            if limit * 8 <= len(rejected):
                ranked = pc.select_k_unstable(table, k=limit, sort_keys=order).to_numpy()
            else:
                ranked = pc.sort_indices(table, sort_keys=order).to_numpy()
            codes = encoded.indices.to_numpy()[ranked]
            _, first = np.unique(codes, return_index=True)
            positions = pa.array(ranked[np.sort(first)[:budget]])
            return pc.take(rejected, positions), pc.take(scores, positions), pc.take(counts, positions)
    if len(rejected) <= budget:
        return rejected, scores, counts

    # Each batch can contribute at most budget rows to the global top-k.
    # The row offset breaks ties before Arrow discards the other candidates.
    ordered_scores = pc.if_else(pc.is_nan(scores), -math.inf, scores)
    keys = pa.table({"score": ordered_scores, "count": counts, "row": rejected})
    positions = pc.select_k_unstable(keys, k=budget, sort_keys=order)
    return pc.take(rejected, positions), pc.take(scores, positions), pc.take(counts, positions)


def _suite_rank_paths(stats_type, breakdown_key, reservations):
    if not reservations:
        return []
    breakdown = stats_type.get_field_index(breakdown_key)
    if breakdown < 0 or not pa.types.is_struct(stats_type[breakdown].type):
        raise ValueError(f"expected a {breakdown_key!r} struct for suite reservations")
    breakdown_type = stats_type[breakdown].type
    suites = breakdown_type.get_field_index("suites")
    if suites < 0 or not pa.types.is_struct(breakdown_type[suites].type):
        raise ValueError(f"expected named suites in {breakdown_key!r}")
    suites_type = breakdown_type[suites].type
    paths = []
    for name in reservations:
        suite = suites_type.get_field_index(name)
        if suite < 0 or not pa.types.is_struct(suites_type[suite].type):
            raise ValueError(f"unknown scored suite {name!r}")
        suite_type = suites_type[suite].type
        ratio = suite_type.get_field_index("ratio")
        count = suite_type.get_field_index("ngram_count")
        if (
            ratio < 0
            or count < 0
            or not (pa.types.is_floating(suite_type[ratio].type) and pa.types.is_integer(suite_type[count].type))
        ):
            raise ValueError(f"expected a floating-point ratio and integer n-gram count for suite {name!r}")
        paths.extend((breakdown_key, "suites", name, field) for field in ("ratio", "ngram_count"))
    return paths


def _rank_ratios(stats, name):
    ratios = pc.struct_field(stats, [name])
    # Arrow lacks comparison and ordering kernels for float16. Widen only
    # the ranking view while retaining the original scores in the output.
    return pc.cast(ratios, pa.float32()) if pa.types.is_float16(ratios.type) else ratios


def _group_positions(labels, reserved_names, keys, scores, counts, cutoffs):
    """Route competitive rows to reserved groups, in input order within a group."""
    codes = pc.fill_null(pc.index_in(labels, value_set=reserved_names), -1).to_numpy()
    matched = codes >= 0
    if not matched.any():
        return
    # A full shortlist accepts only a higher score or a larger count at the
    # same score: every existing winner is from an earlier batch and wins ties.
    # Cutoffs normalize NaN scores to -inf, leaving NaN to denote an open seat.
    bounds = [cutoffs.get(key, (math.nan, 0)) for key in keys]
    values, ngrams = scores.to_numpy(), counts.to_numpy()
    values = np.where(np.isnan(values), -math.inf, values)
    min_scores = np.array([ratio for ratio, _ in bounds])[codes]
    min_counts = np.array([count for _, count in bounds], dtype=ngrams.dtype)[codes]
    positions = np.flatnonzero(
        matched & (np.isnan(min_scores) | (values > min_scores) | ((values == min_scores) & (ngrams > min_counts)))
    )
    if not len(positions):
        return
    order = np.argsort(codes[positions], kind="stable")
    positions = positions[order]
    groups = codes[positions]
    boundaries = np.flatnonzero(groups[:-1] != groups[1:]) + 1
    for members in np.split(positions, boundaries):
        yield codes[members[0]], members


def _rank_overall_shortlist(name, indices, ratios, counts, budget, identities, cutoff, shard, group, offset):
    rows, scores, shortlist_counts = _shortlist_batch(indices, ratios, counts, budget, identities, cutoff=cutoff)
    row_ids = pc.take(identities, rows).to_pylist() if identities is not None else [None] * len(rows)
    for row, ratio, count, identity in zip(
        rows.to_pylist(), scores.to_pylist(), shortlist_counts.to_pylist(), row_ids, strict=True
    ):
        candidate = Candidate(ratio, count, shard, group, offset + row, identity)
        yield name, candidate.priority(), candidate


def _is_json_score_type(data_type):
    return isinstance(data_type, pa.JsonType)


def _json_score_type(ratio_key, count_key, suite_breakdown_key, suite_names):
    provenance_key = contamination_provenance_key(ratio_key)
    fields = [pa.field(ratio_key, pa.float64()), pa.field(count_key, pa.int64())]
    if provenance_key != count_key:
        fields.append(pa.field(provenance_key, pa.string()))
    if suite_names:
        suite = pa.struct([pa.field("ratio", pa.float64()), pa.field("ngram_count", pa.int64())])
        suites = pa.struct([pa.field(name, suite) for name in suite_names])
        fields.append(pa.field(suite_breakdown_key, pa.struct([pa.field("suites", suites)])))
    if len({field.name for field in fields}) != len(fields):
        raise ValueError("JSON contamination score fields must have distinct names")
    return pa.struct(fields)


def _json_ratio(value, key, decoder):
    if type(value) not in (float, int):
        raise ValueError(f"expected a numeric contamination field {key!r}")
    ratio = float(value)
    if type(value) is int and decoder == "datasets" and ratio != value:
        raise ValueError(f"integer contamination field {key!r} cannot be ranked exactly as a double")
    return ratio


def _json_count(value, key):
    if type(value) is not int or not -(2**63) <= value < 2**63:
        raise ValueError(f"expected an integer matching n-gram count field {key!r}")
    return value


def _json_suite_scores(scores, breakdown_key, names, decoder):
    breakdown = scores.get(breakdown_key)
    suites = breakdown.get("suites") if isinstance(breakdown, dict) else None
    if not isinstance(suites, dict):
        raise ValueError(f"expected named suites in {breakdown_key!r}")
    selected = {}
    for name in names:
        suite = suites.get(name)
        if not isinstance(suite, dict):
            raise ValueError(f"missing contamination score for suite {name!r}")
        selected[name] = {
            "ratio": _json_ratio(suite.get("ratio"), f"{name}.ratio", decoder),
            "ngram_count": _json_count(suite.get("ngram_count"), f"{name}.ngram_count"),
        }
    return {"suites": selected}


def _project_json_scores(
    stats,
    ratio_key,
    count_key,
    *,
    suite_breakdown_key="contamination_breakdown",
    suite_names=(),
    context="scored Parquet",
    json_score_decoder="stdlib",
):
    """Decode only the ranking view. The materialized rows keep the original JSON."""
    score_type = _json_score_type(ratio_key, count_key, suite_breakdown_key, suite_names)
    provenance_key = contamination_provenance_key(ratio_key)
    decode = json.loads
    if json_score_decoder == "datasets":
        from datasets import Json

        decode = Json().decode_example
    projected = []
    for row, value in enumerate(stats.to_pylist(), 1):
        try:
            scores = decode(value) if value is not None else None
            if not isinstance(scores, dict):
                raise ValueError(f"expected an object in {Fields.stats!r}")
            count = scores.get(count_key)
            score = {
                ratio_key: _json_ratio(scores.get(ratio_key), ratio_key, json_score_decoder),
                count_key: None if count is None else _json_count(count, count_key),
            }
            if provenance_key != count_key and provenance_key in scores:
                value = scores[provenance_key]
                if not isinstance(value, str):
                    raise ValueError(f"expected a string score provenance field {provenance_key!r}")
                score[provenance_key] = value
            if suite_names:
                score[suite_breakdown_key] = _json_suite_scores(
                    scores, suite_breakdown_key, suite_names, json_score_decoder
                )
        except (ValueError, OverflowError) as exc:
            raise ValueError(f"invalid JSON contamination scores in {context}, batch row {row}: {exc}") from exc
        projected.append(score)
    return pa.array(projected, type=score_type)


def _scan_scores(
    shards,
    shard_schemas,
    schema,
    ratio_key,
    count_key,
    threshold,
    batch_size,
    budget,
    require_score_provenance,
    suite_reservations,
    suite_breakdown_key,
    unique_id_key,
    group_key,
    group_reservations,
    cutoffs,
    json_score_decoder,
):
    stats_index = schema.get_field_index(Fields.stats)
    if stats_index < 0:
        raise ValueError(f"expected a {Fields.stats!r} struct or Arrow JSON column in scored Parquet shards")
    stats_type = schema[stats_index].type
    json_stats = _is_json_score_type(stats_type)
    if json_stats:
        stats_type = _json_score_type(ratio_key, count_key, suite_breakdown_key, suite_reservations)
    elif not pa.types.is_struct(stats_type):
        raise ValueError(f"expected a {Fields.stats!r} struct or Arrow JSON column in scored Parquet shards")
    ratio_index = stats_type.get_field_index(ratio_key)
    if ratio_index < 0 or not pa.types.is_floating(stats_type[ratio_index].type):
        raise ValueError(f"expected a floating-point contamination field {ratio_key!r}")
    count_index = stats_type.get_field_index(count_key)
    if count_index >= 0 and not pa.types.is_integer(stats_type[count_index].type):
        raise ValueError(f"expected an integer matching n-gram count field {count_key!r}")
    provenance_key = contamination_provenance_key(ratio_key)
    provenance_index = stats_type.get_field_index(provenance_key) if provenance_key != count_key else -1
    if provenance_index < 0 and require_score_provenance:
        raise ValueError(f"missing score provenance field {provenance_key!r}")

    rank_keys = [ratio_key, count_key] if count_index >= 0 else [ratio_key]
    if provenance_index >= 0:
        provenance_type = stats_type[provenance_index].type
        if not (pa.types.is_string(provenance_type) or pa.types.is_large_string(provenance_type)):
            raise ValueError(f"expected a string score provenance field {provenance_key!r}")
        rank_keys.append(provenance_key)
    rank_paths = [(key,) for key in rank_keys] + _suite_rank_paths(stats_type, suite_breakdown_key, suite_reservations)
    columns = [".".join((Fields.stats, *path)) for path in rank_paths]
    # Parquet joins path components with dots. A literal dotted field can
    # collide with a nested path, so use the whole struct for ambiguous names.
    if (
        json_stats
        or any("." in field for path in rank_paths for field in path)
        or any(path in schema.names for path in columns)
    ):
        columns = [Fields.stats]
    if unique_id_key is not None:
        index = schema.get_field_index(unique_id_key)
        if index < 0 or unique_id_key == Fields.stats:
            raise ValueError(f"missing record ID column {unique_id_key!r}")
        id_type = schema[index].type
        if pa.types.is_dictionary(id_type):
            id_type = id_type.value_type
        if not (pa.types.is_string(id_type) or pa.types.is_large_string(id_type) or pa.types.is_integer(id_type)):
            raise ValueError(f"expected a string or integer record ID column {unique_id_key!r}")
        columns = None if "." in unique_id_key else [*columns, unique_id_key]
    if group_reservations:
        index = schema.get_field_index(group_key)
        if index < 0:
            raise ValueError(f"missing review group column {group_key!r}")
        group_type = schema[index].type
        if pa.types.is_dictionary(group_type):
            group_type = group_type.value_type
        if not (pa.types.is_string(group_type) or pa.types.is_large_string(group_type)):
            raise ValueError(f"expected a string review group column {group_key!r}")
        reserved_names = pa.array(list(group_reservations), type=group_type)
        group_keys = [("group", name) for name in group_reservations]
        if columns is not None:
            columns = None if "." in group_key else list(dict.fromkeys([*columns, group_key]))

    expected_provenance = None
    saw_unsigned = False
    for shard, (path, shard_schema) in enumerate(zip(shards, shard_schemas, strict=True)):
        with pq.ParquetFile(path) as source:
            if not source.schema_arrow.equals(shard_schema, check_metadata=False):
                raise ValueError(f"scored shard schema differs from the first shard: {path}")
            if unique_id_key is not None and shard_schema.get_field_index(unique_id_key) < 0:
                raise ValueError(f"missing record ID column {unique_id_key!r} in {path}")
            if group_reservations and shard_schema.get_field_index(group_key) < 0:
                raise ValueError(f"missing review group column {group_key!r} in {path}")
            for group in range(source.num_row_groups):
                offset = 0
                for batch in source.iter_batches(batch_size, row_groups=[group], columns=columns):
                    stats = batch.column(Fields.stats)
                    if json_stats:
                        stats = _project_json_scores(
                            stats,
                            ratio_key,
                            count_key,
                            suite_breakdown_key=suite_breakdown_key,
                            suite_names=suite_reservations,
                            context=f"{path}, row group {group}, batch offset {offset}",
                            json_score_decoder=json_score_decoder,
                        )
                    identities = None
                    if unique_id_key is not None:
                        identities = pc.cast(batch.column(unique_id_key), id_type)
                        if identities.null_count:
                            raise ValueError(f"missing record ID in {path}, row group {group}")
                    if provenance_index >= 0 and batch.num_rows:
                        provenance = pc.struct_field(stats, [provenance_key])
                        if json_stats and provenance.null_count == batch.num_rows and not require_score_provenance:
                            if expected_provenance is not None:
                                raise ValueError(f"missing score provenance in {path}, row group {group}")
                            saw_unsigned = True
                        else:
                            if provenance.null_count or saw_unsigned:
                                raise ValueError(f"missing score provenance in {path}, row group {group}")
                            if expected_provenance is None:
                                expected_provenance = provenance[0].as_py()
                                if not re.fullmatch(r"[0-9a-f]{64}", expected_provenance):
                                    raise ValueError(f"invalid score provenance in {path}, row group {group}")
                            if not pc.all(pc.equal(provenance, expected_provenance)).as_py():
                                raise ValueError(f"score provenance differs in {path}, row group {group}")
                    ratios = _rank_ratios(stats, ratio_key)
                    if ratios.null_count:
                        raise ValueError(f"missing contamination ratio in {path}, row group {group}")
                    # Match the filter predicate, including rejected NaN ratios.
                    rejected = pc.indices_nonzero(pc.invert(pc.less_equal(ratios, threshold)))
                    counts = pc.struct_field(stats, [count_key]) if count_index >= 0 else None
                    global_counts = (
                        pc.fill_null(pc.take(counts, rejected), 0)
                        if counts is not None
                        else pa.repeat(0, len(rejected))
                    )
                    overall_scores = pc.take(ratios, rejected)
                    yield from _rank_overall_shortlist(
                        None,
                        rejected,
                        overall_scores,
                        global_counts,
                        budget,
                        identities,
                        cutoffs.get(None),
                        shard,
                        group,
                        offset,
                    )
                    if group_reservations:
                        groups = pc.cast(pc.take(batch.column(group_key), rejected), group_type)
                        for code, positions in _group_positions(
                            groups, reserved_names, group_keys, overall_scores, global_counts, cutoffs
                        ):
                            key = group_keys[code]
                            yield from _rank_overall_shortlist(
                                key,
                                pc.take(rejected, positions),
                                pc.take(overall_scores, positions),
                                pc.take(global_counts, positions),
                                group_reservations[key[1]],
                                identities,
                                None,
                                shard,
                                group,
                                offset,
                            )
                    for name, seats in suite_reservations.items():
                        suite = pc.struct_field(stats, [suite_breakdown_key, "suites", name])
                        suite_ratios = _rank_ratios(suite, "ratio")
                        suite_counts = pc.struct_field(suite, ["ngram_count"])
                        if suite_ratios.null_count or suite_counts.null_count:
                            raise ValueError(
                                f"missing contamination score for suite {name!r} in {path}, row group {group}"
                            )
                        eligible = pc.filter(rejected, pc.greater(pc.take(suite_ratios, rejected), threshold))
                        rows, scores, local_counts = _shortlist_batch(
                            eligible,
                            pc.take(suite_ratios, eligible),
                            pc.take(suite_counts, eligible),
                            seats,
                            identities,
                            cutoff=cutoffs.get(name),
                        )
                        overall_ratios = pc.take(ratios, rows).to_pylist()
                        overall_counts = (
                            pc.fill_null(pc.take(counts, rows), 0).to_pylist()
                            if counts is not None
                            else [0] * len(rows)
                        )
                        row_ids = (
                            pc.take(identities, rows).to_pylist() if identities is not None else [None] * len(rows)
                        )
                        for row, ratio, count, overall_ratio, overall_count, identity in zip(
                            rows.to_pylist(),
                            scores.to_pylist(),
                            local_counts.to_pylist(),
                            overall_ratios,
                            overall_counts,
                            row_ids,
                            strict=True,
                        ):
                            priority = (ratio, count, -shard, -group, -(offset + row))
                            yield name, priority, Candidate(
                                overall_ratio, overall_count, shard, group, offset + row, identity
                            )
                    offset += batch.num_rows
    if json_stats and require_score_provenance and expected_provenance is None:
        raise ValueError(f"missing score provenance field {provenance_key!r}")


class _UniqueShortlist:
    """Keep at most the budget's best distinct IDs, with bounded heap bookkeeping."""

    def __init__(self, budget):
        self.budget = budget
        self.entries = {}
        self.heap = []

    def add(self, priority, item):
        identity = item.identity
        if identity in self.entries:
            if priority <= self.entries[identity][0]:
                return False
        elif len(self.entries) == self.budget:
            while self.heap[0][0] != self.entries.get(self.heap[0][1], (None,))[0]:
                heapq.heappop(self.heap)
            if priority <= self.heap[0][0]:
                return False
            _, evicted = heapq.heappop(self.heap)
            del self.entries[evicted]

        self.entries[identity] = (priority, item)
        heapq.heappush(self.heap, (priority, identity))
        # Replaced priorities can stay in the heap until they reach its root.
        if len(self.heap) > 2 * self.budget:
            self.heap = [(rank, key) for key, (rank, _) in self.entries.items()]
            heapq.heapify(self.heap)
        return True


def _unique_shortlists(ranked, budget, reservations, cutoffs):
    shortlists = {name: _UniqueShortlist(seats) for name, seats in {None: budget, **reservations}.items()}
    for name, priority, item in ranked:
        shortlist = shortlists[name]
        if shortlist.add(priority, item) and len(shortlist.entries) == shortlist.budget:
            # A replaced priority may still be at the root. It can only make
            # this bound lower than the true worst live priority.
            cutoffs[name] = shortlist.heap[0][0][:2]
    return {name: shortlist.entries.values() for name, shortlist in shortlists.items()}


def _row_shortlists(ranked, budget, reservations, cutoffs):
    capacities = {None: budget, **reservations}
    heaps = {name: [] for name in capacities}
    for name, priority, item in ranked:
        heap = heaps[name]
        if len(heap) < capacities[name]:
            heapq.heappush(heap, (priority, item))
        elif priority > heap[0][0]:
            heapq.heapreplace(heap, (priority, item))
        else:
            continue
        if len(heap) == capacities[name]:
            cutoffs[name] = heap[0][0][:2]

    return heaps


def _merge_shortlists(shortlists, budget, reservations, explain):
    global_ranking = sorted(shortlists[None], reverse=True)
    if not reservations and not explain:
        return [item for _, item in global_ranking], None

    selected = {}
    reasons = defaultdict(list) if explain else None

    def record(identity, kind, name, item):
        reasons[identity].append(
            {"kind": kind, "name": name, "shard": item.shard, "row_group": item.row_group, "row": item.row}
        )

    for name in reservations:
        kind, label = name if isinstance(name, tuple) else ("suite", name)
        for _, item in shortlists[name]:
            identity = item.selection_key()
            previous = selected.get(identity)
            if previous is None or item.priority() > previous.priority():
                selected[identity] = item
            if explain:
                record(identity, kind, label, item)
    for _, item in global_ranking:
        if len(selected) == budget:
            break
        identity = item.selection_key()
        if identity not in selected:
            selected[identity] = item
            if explain:
                record(identity, "global", None, item)
    ordered = sorted(selected.values(), key=Candidate.priority, reverse=True)
    reason_column = None
    if explain:
        reason_column = pa.array([reasons[item.selection_key()] for item in ordered], type=_REASONS_TYPE)
    return ordered, reason_column


def _compatible_score_type(expected, actual):
    """Check the field definitions before aligning a reordered score struct."""
    if expected.equals(actual, check_metadata=True):
        return True
    if not (pa.types.is_struct(expected) and pa.types.is_struct(actual)) or len(expected) != len(actual):
        return False
    if len({field.name for field in expected}) != len(expected):
        return False
    for field in expected:
        index = actual.get_field_index(field.name)
        if index < 0:
            return False
        source = actual[index]
        if (
            source.nullable != field.nullable
            or source.metadata != field.metadata
            or not _compatible_score_type(field.type, source.type)
        ):
            return False
    return True


def _union_payload_schema(shards, schemas):
    first = schemas[0]
    first_stats = first.get_field_index(Fields.stats)
    if first_stats < 0:
        raise ValueError(f"expected a {Fields.stats!r} column in scored Parquet shards")
    first_score = first[first_stats]
    fields = {}
    presence = defaultdict(int)
    for path, schema in zip(shards, schemas, strict=True):
        if len(set(schema.names)) != len(schema):
            raise ValueError(f"scored shard has duplicate column names: {path}")
        stats = schema.get_field_index(Fields.stats)
        if stats < 0:
            raise ValueError(f"scored shard has different score columns: {path}. Use the same score storage type.")
        shard_score = schema[stats]
        # Field metadata must also match when alignment reorders score fields.
        if not first_score.type.equals(shard_score.type) and (
            first_score.metadata != shard_score.metadata
            or not _compatible_score_type(first_score.type, shard_score.type)
        ):
            raise ValueError(
                f"scored shard has different score columns: {path}. Use the same score storage type and scoring fields."
            )
        for field in schema:
            presence[field.name] += 1
            previous = fields.get(field.name)
            if previous is None:
                fields[field.name] = field
            elif field.name == Fields.stats or previous.type.equals(field.type) or pa.types.is_null(field.type):
                fields[field.name] = previous.with_nullable(
                    previous.nullable or field.nullable or pa.types.is_null(field.type)
                )
            elif pa.types.is_null(previous.type):
                fields[field.name] = field.with_nullable(True)
            else:
                raise ValueError(
                    f"incompatible payload column {field.name!r} in {path}: {previous.type} vs {field.type}"
                )
    result = pa.schema(
        field.with_nullable(field.nullable or presence[name] < len(schemas)) for name, field in fields.items()
    )
    metadata = dict(first.metadata or {})
    for schema in schemas[1:]:
        other = schema.metadata or {}
        metadata = {key: value for key, value in metadata.items() if other.get(key) == value}
    if any(not result.equals(schema, check_metadata=False) for schema in schemas):
        # Column-specific annotations describe a source layout after alignment.
        metadata.pop(b"huggingface", None)
        metadata.pop(b"pandas", None)
    return result.with_metadata(metadata or None)


def _align_score_struct(array, score_type):
    if array.type.equals(score_type):
        return array
    fields = list(score_type)
    children = [_align_score_struct(array.field(field.name), field.type) for field in fields]
    # A null struct is distinct from a present struct with null child values.
    return pa.StructArray.from_arrays(children, fields=fields, mask=array.is_null())


def _align_selected_rows(batch, schema):
    if batch.schema.equals(schema, check_metadata=False):
        return batch
    arrays = []
    for field in schema:
        index = batch.schema.get_field_index(field.name)
        if index < 0 or pa.types.is_null(batch.schema[index].type):
            arrays.append(pa.nulls(batch.num_rows, type=field.type))
        elif field.name == Fields.stats:
            arrays.append(_align_score_struct(batch.column(index), field.type))
        else:
            arrays.append(batch.column(index))
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


def _load_candidates(shards, schema, candidates, batch_size, align_payload, project_payload):
    by_file = defaultdict(lambda: defaultdict(list))
    for rank, item in enumerate(candidates):
        by_file[item.shard][item.row_group].append((item.row, rank))

    batches = []
    ranks = []
    for shard, groups in by_file.items():
        with pq.ParquetFile(shards[shard]) as source:
            columns = None
            if project_payload:
                available = set(source.schema_arrow.names)
                # Parquet projections use dotted paths. Preserve literal names when
                # a top-level field could be mistaken for a nested field.
                if not any("." in name for name in available):
                    columns = [name for name in schema.names if name in available]
            for group, locations in groups.items():
                locations.sort()
                offsets, row_ranks = zip(*locations, strict=True)
                position = 0
                start = 0
                for batch in source.iter_batches(batch_size, row_groups=[group], columns=columns):
                    end = start + batch.num_rows
                    stop = bisect_left(offsets, end, lo=position)
                    if stop > position:
                        indices = [offset - start for offset in offsets[position:stop]]
                        selected = batch.take(pa.array(indices, type=pa.int64()))
                        batches.append(_align_selected_rows(selected, schema) if align_payload else selected)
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


@contextmanager
def _atomic_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _shard_receipt(path):
    with path.open("rb") as file:
        with pq.ParquetFile(file) as source:
            stats = source.schema_arrow.get_field_index(Fields.stats)
            if stats < 0 or not (
                pa.types.is_struct(source.schema_arrow[stats].type)
                or _is_json_score_type(source.schema_arrow[stats].type)
            ):
                raise ValueError(f"expected a {Fields.stats!r} struct or Arrow JSON column in scored shard {path}")
            rows = source.metadata.num_rows
        file.seek(0)
        checksum = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return rows, checksum.hexdigest()


def _validate_shard_paths(shards, output):
    if not shards or len(set(shards)) != len(shards):
        raise ValueError("provide each scored shard path exactly once")
    if output in shards:
        raise ValueError("output must be distinct from the scored shards")


def write_shard_manifest(shards, output):
    """Pin the expected order, row counts and SHA-256 of completed score exports."""
    output = Path(output).resolve()
    shards = [Path(shard).resolve() for shard in shards]
    _validate_shard_paths(shards, output)
    versions = [_file_version(shard) for shard in shards]
    records = []
    for shard in shards:
        rows, checksum = _shard_receipt(shard)
        try:
            path = Path(os.path.relpath(shard, output.parent)).as_posix()
        except ValueError:
            # A manifest and its shards can live on different Windows drives.
            path = shard.as_posix()
        records.append({"path": path, "rows": rows, "sha256": checksum})
    with _atomic_output(output) as temporary:
        manifest = {"version": SHARD_MANIFEST_VERSION, "shards": records}
        temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        for shard, version in zip(shards, versions, strict=True):
            if _file_version(shard) != version:
                raise ValueError(f"scored shard changed while writing manifest: {shard}")
    return len(records)


def _read_shard_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(manifest, dict)
        or type(manifest.get("version")) is not int
        or manifest["version"] != SHARD_MANIFEST_VERSION
        or not isinstance(manifest.get("shards"), list)
        or not manifest["shards"]
    ):
        raise ValueError(f"expected a version {SHARD_MANIFEST_VERSION} scored shard manifest: {path}")
    shards, receipts = [], []
    for entry in manifest["shards"]:
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("path"), str)
            or not entry["path"].strip()
            or type(entry.get("rows")) is not int
            or entry["rows"] < 0
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError(f"invalid scored shard manifest entry: {path}")
        shards.append((path.parent / entry["path"]).resolve())
        receipts.append((entry["rows"], entry["sha256"]))
    return shards, receipts


def build_review_queue(
    shards,
    output,
    *,
    budget,
    threshold,
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    batch_size=2048,
    require_score_provenance=False,
    suite_reservations=None,
    suite_breakdown_key="contamination_breakdown",
    union_payload_columns=False,
    unique_id_key=None,
    group_key=None,
    group_reservations=None,
    payload_columns=None,
    shard_manifest=None,
    json_score_decoder="stdlib",
    explain_selection=False,
    _materialize_queue=None,
):
    """Write a ranked queue, retaining all stats and optionally projecting top-level payload columns.

    Arrow JSON stats use the selected JSON decoder for eligibility and ranking. Schema union
    aligns compatible score structs by field name and uses one score storage type.
    With explain_selection, each reason points to the input occurrence that won its slot.
    """
    if json_score_decoder not in ("stdlib", "datasets"):
        raise ValueError("json_score_decoder must be 'stdlib' or 'datasets'")
    suite_reservations = {} if suite_reservations is None else suite_reservations
    group_reservations = {} if group_reservations is None else group_reservations
    if group_reservations and not group_key:
        raise ValueError("group reservations require a review group column")
    if (
        any(
            not isinstance(name, str) or not name.strip() or type(seats) is not int or seats <= 0
            for name, seats in suite_reservations.items()
        )
        or sum(suite_reservations.values()) > budget
    ):
        raise ValueError("suite reservations must be positive and fit within the review budget")
    if any(
        not isinstance(name, str) or not name.strip() or type(seats) is not int or seats <= 0
        for name, seats in group_reservations.items()
    ):
        raise ValueError("group reservations must be positive")
    reservations = {**suite_reservations, **{("group", name): seats for name, seats in group_reservations.items()}}
    if sum(reservations.values()) > budget:
        raise ValueError("combined suite and group reservations must fit within the review budget")
    output = Path(output).resolve()
    receipts = None
    if shard_manifest is None:
        shards = [] if shards is None else [Path(shard).resolve() for shard in shards]
    else:
        if shards is not None:
            raise ValueError("provide either scored shard paths or a shard manifest")
        manifest_paths = [shard_manifest] if isinstance(shard_manifest, (str, os.PathLike)) else shard_manifest
        manifest_paths = [Path(path).resolve() for path in manifest_paths]
        if output in manifest_paths:
            raise ValueError("review output must be distinct from the shard manifest")
        shards, receipts = [], []
        for path in manifest_paths:
            job_shards, job_receipts = _read_shard_manifest(path)
            shards.extend(job_shards)
            receipts.extend(job_receipts)
    _validate_shard_paths(shards, output)
    if budget <= 0 or batch_size <= 0 or math.isnan(threshold) or threshold < 0:
        raise ValueError("use a positive budget and batch size and a non-negative threshold")

    versions = [_file_version(shard) for shard in shards]
    if receipts is not None:
        for shard, receipt in zip(shards, receipts, strict=True):
            if _shard_receipt(shard) != receipt:
                raise ValueError(f"scored shard does not match manifest row count or SHA-256: {shard}")
    if union_payload_columns:
        shard_schemas = [pq.read_schema(shard) for shard in shards]
        schema = _union_payload_schema(shards, shard_schemas)
    else:
        with pq.ParquetFile(shards[0]) as first:
            schema = first.schema_arrow
        shard_schemas = [schema] * len(shards)
    if explain_selection and _REASONS_COLUMN in schema.names:
        raise ValueError(f"scored input already contains {_REASONS_COLUMN!r}")
    queue_schema = schema
    if payload_columns is not None:
        requested = set(payload_columns)
        missing = requested.difference(schema.names)
        if missing:
            raise ValueError(f"unknown review payload columns: {', '.join(sorted(missing))}")
        fields = [field for field in schema if field.name == Fields.stats or field.name in requested]
        if len(fields) != len(schema):
            metadata = dict(schema.metadata or {})
            metadata.pop(b"huggingface", None)
            metadata.pop(b"pandas", None)
            queue_schema = pa.schema(fields, metadata=metadata or None)
    cutoffs = {}
    rejected = _scan_scores(
        shards,
        shard_schemas,
        schema,
        ratio_key,
        count_key,
        threshold,
        batch_size,
        budget,
        require_score_provenance,
        suite_reservations,
        suite_breakdown_key,
        unique_id_key,
        group_key,
        group_reservations,
        cutoffs,
        json_score_decoder,
    )
    select = _unique_shortlists if unique_id_key is not None else _row_shortlists
    shortlists = select(rejected, budget, reservations, cutoffs)
    candidates, reasons = _merge_shortlists(shortlists, budget, reservations, explain_selection)
    project_payload = queue_schema is not schema

    def load_queue(columns=None, positions=None):
        read_schema = queue_schema
        project = project_payload
        if columns is not None:
            read_schema = pa.schema([queue_schema.field(name) for name in columns], metadata=queue_schema.metadata)
            project = True
        rows = candidates if positions is None else [candidates[index] for index in positions]
        return _load_candidates(shards, read_schema, rows, batch_size, union_payload_columns or project, project)

    if _materialize_queue is None:
        queue = load_queue()
        if reasons is not None:
            queue = queue.append_column(_REASONS_COLUMN, reasons)
    else:
        can_project = len(set(schema.names)) == len(schema.names) and not any("." in name for name in schema.names)
        queue = _materialize_queue(queue_schema, load_queue, can_project)
    with _atomic_output(output) as temporary:
        pq.write_table(queue, temporary)
        for shard, version in zip(shards, versions, strict=True):
            if _file_version(shard) != version:
                raise ValueError(f"scored shard changed during selection: {shard}")
    return queue.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--shards", nargs="+", type=Path, help="Scored Parquet files in input order")
    inputs.add_argument(
        "--shard-manifest",
        nargs="+",
        type=Path,
        help="Verify and use the manifests from completed scoring jobs in order",
    )
    parser.add_argument(
        "--write-shard-manifest", type=Path, help="Write a scored shard manifest from --shards and exit"
    )
    parser.add_argument("--output", type=Path, help="Parquet review queue")
    parser.add_argument("--budget", type=int, help="Shared review budget across all shards")
    parser.add_argument(
        "--explain-selection",
        action="store_true",
        help="Append each winning reservation or global fill and its source row to the review queue",
    )
    parser.add_argument("--threshold", type=float, help="Overlap threshold used when scoring the shards")
    parser.add_argument("--ratio-key", default=StatsKeys.contamination_ratio)
    parser.add_argument("--count-key", default=StatsKeys.contamination_ngram_count)
    parser.add_argument(
        "--json-score-decoder",
        choices=("stdlib", "datasets"),
        default="stdlib",
        help="Decode Arrow JSON scores as stored (default) or as read by the installed Hugging Face Datasets",
    )
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument(
        "--require-score-provenance", action="store_true", help="Require matching recorded scoring digests"
    )
    parser.add_argument(
        "--reserve-suite",
        action="append",
        default=[],
        nargs=2,
        metavar=("NAME", "COUNT"),
        help="Include up to COUNT rejected rows ranked by this suite's overlap, then fill globally",
    )
    parser.add_argument("--suite-breakdown-key", default="contamination_breakdown")
    parser.add_argument("--group-key", help="Top-level string column containing review group values")
    parser.add_argument(
        "--reserve-group",
        action="append",
        default=[],
        nargs=2,
        metavar=("VALUE", "COUNT"),
        help="Reserve up to COUNT rejected rows with this group value, then fill globally",
    )
    parser.add_argument(
        "--union-payload-columns",
        action="store_true",
        help="Align payload columns and compatible score structs by field name. Use one score storage type.",
    )
    parser.add_argument("--unique-id-key", help="Use at most one queue slot per stable record ID")
    parser.add_argument(
        "--payload-column",
        dest="payload_columns",
        action="append",
        metavar="NAME",
        help="Keep this top-level payload column and the score column. Repeat to select more columns.",
    )
    args = parser.parse_args()
    try:
        if args.write_shard_manifest is not None:
            if args.explain_selection:
                raise ValueError("--explain-selection requires a review queue output")
            if args.shards is None or any(value is not None for value in (args.output, args.budget, args.threshold)):
                raise ValueError("--write-shard-manifest requires --shards and runs separately from queue building")
            count = write_shard_manifest(args.shards, args.write_shard_manifest)
            print(f"Recorded {count} scored shards in {args.write_shard_manifest}")
            return
        if args.output is None or args.budget is None or args.threshold is None:
            raise ValueError("queue building requires --output, --budget and --threshold")
        del args.write_shard_manifest
        reservations = {name: int(seats) for name, seats in args.reserve_suite}
        if len(reservations) != len(args.reserve_suite):
            raise ValueError("provide each reserved suite name exactly once")
        group_reservations = {value: int(seats) for value, seats in args.reserve_group}
        if len(group_reservations) != len(args.reserve_group):
            raise ValueError("provide each reserved group value exactly once")
        del args.reserve_suite
        del args.reserve_group
        rows = build_review_queue(**vars(args), suite_reservations=reservations, group_reservations=group_reservations)
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    print(f"Wrote {rows} review records to {args.output}")


if __name__ == "__main__":
    main()
