"""Distributed KLL summaries with bounded fan-in and one final sketch per field."""

from collections import defaultdict
from hashlib import blake2b
from typing import Iterable, Optional, Sequence

import pyarrow as pa

from data_juicer.utils.constant import Fields
from data_juicer.utils.lazy_loader import LazyLoader

from .streaming_quantiles import (
    DEFAULT_STREAMING_PERCENTILES,
    DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE,
    DEFAULT_STREAMING_QUANTILE_K,
    DatasetQuantileState,
    FieldQuantileState,
    StreamingQuantileAnalysis,
    _integer,
    _ranks,
)

ray = LazyLoader("ray")
DEFAULT_STREAMING_QUANTILE_FAN_IN = 8
_BLOCK_SCHEMA = pa.schema(
    [
        ("entry_kind", pa.string()),
        ("field_name", pa.string()),
        ("block_rows", pa.int64()),
        ("state_bytes", pa.large_binary()),
        ("payload_bytes", pa.int64()),
    ]
)


def _project_columns(columns, fields):
    sections = {Fields.stats: "stats", Fields.meta: "meta"}
    if not sections.keys() & set(columns):
        if fields is None:
            return [c for c in columns if c not in ("text", "images", "audios", "videos")]
        return [c for c in columns if c in fields]

    # A null-typed section in the first block can contain metrics in later blocks.
    selected = []
    for column in columns:
        if column in sections:
            prefixes = (f"{sections[column]}.", f"{column}.")
            if fields is None or any("." not in name or name.startswith(prefixes) for name in fields):
                selected.append(column)
        elif fields is not None and column in fields:
            selected.append(column)
    return selected


def _block_seed(table, seed):
    if seed is None:
        return None
    # Avoid correlated compactions across equal-sized partitions. Sampling is independent
    # of the worker, task ID and scheduling order.
    digest = blake2b(digest_size=8)
    digest.update(repr((seed, table.num_rows, table.num_columns)).encode())
    if table.num_rows:
        for column_index in range(min(3, table.num_columns)):
            column = table.column(column_index)
            for index in (0, table.num_rows // 2, table.num_rows - 1):
                digest.update(ascii(column[index].as_py()).encode())
    return int.from_bytes(digest.digest(), "big")


def _build_block_state_table(table: pa.Table, *, k, backend, chunk_size, fields, seed) -> pa.Table:
    state = DatasetQuantileState(k, backend, _block_seed(table, seed))
    for batch in table.to_batches(max_chunksize=chunk_size):
        state.update_arrow_batch(batch, fields)

    rows = [("block_meta", "", state.total_rows, b"", 0)]
    for name, field in state.fields.items():
        payload = field.to_bytes()
        rows.append(("field_state", name, state.total_rows, payload, len(payload)))
    return pa.Table.from_arrays(list(zip(*rows)), schema=_BLOCK_SCHEMA)


def _read_field(payload, field_name, expected_k, expected_backend):
    field = FieldQuantileState.from_bytes(payload)
    if field.field_name != field_name or field.k != expected_k or field.backend != expected_backend:
        raise ValueError(f"Mismatched field_name, k or backend for {field_name!r}")
    return field


def merge_field_state_bytes(
    field_name: str, payloads: Iterable[bytes], *, expected_k: int, expected_backend: str
) -> bytes:
    """Validate and merge one field, preserving the first sketch's evolved RNG state."""
    merged = None
    for payload in payloads:
        field = _read_field(payload, field_name, expected_k, expected_backend)
        if merged is None:
            merged = field
        else:
            # Also validates source_section and scalar/list compatibility.
            merged.merge(field)
    if merged is None:
        raise ValueError("Expected at least one field state")
    return merged.to_bytes()


def _reduce_block_group_task(*blocks, expected_k, expected_backend):
    merged_fields = {}
    group_rows = map_output_bytes = 0
    for table in blocks:
        # Ray Data can pass zero-row batches through without calling the map function.
        if isinstance(table, pa.Table) and not table.num_rows:
            continue
        if not isinstance(table, pa.Table) or table.schema != _BLOCK_SCHEMA:
            raise ValueError("Invalid block state table")
        meta, *rows = table.to_pylist()
        block_rows = _integer(meta["block_rows"], "block_rows")
        if meta != dict(
            entry_kind="block_meta", field_name="", block_rows=block_rows, state_bytes=b"", payload_bytes=0
        ):
            raise ValueError("Invalid block metadata")
        group_rows += block_rows
        seen = set()
        for row in rows:
            name, payload = row["field_name"], row["state_bytes"]
            if (
                row["entry_kind"] != "field_state"
                or row["block_rows"] != block_rows
                or not name
                or name in seen
                or not payload
                or row["payload_bytes"] != len(payload)
            ):
                raise ValueError("Invalid block field state")
            seen.add(name)
            field = _read_field(payload, name, expected_k, expected_backend)
            # Only fields absent from a block may need missing rows added on the driver.
            if field.sample_count != block_rows:
                raise ValueError(f"Field {name!r} sample_count does not match block_rows")
            if name in merged_fields:
                merged_fields[name].merge(field)
            else:
                merged_fields[name] = field
            map_output_bytes += len(payload)

    payloads = {name: field.to_bytes() for name, field in merged_fields.items()}
    sizes = {name: len(data) for name, data in payloads.items()}
    return dict(group_rows=group_rows, map_output_bytes=map_output_bytes, field_sizes=sizes), payloads


def _merge_field_bytes_task(field_name, *parts, **expected):
    payload = merge_field_state_bytes(field_name, parts, **expected)
    return payload, len(payload)


def _merge_field_from_groups_task(field_name, *groups, **expected):
    return _merge_field_bytes_task(field_name, *(group[field_name] for group in groups), **expected)


def _get(refs):
    try:
        return ray.get(refs)
    except ray.exceptions.RayTaskError as exc:
        cause = exc.cause
        while isinstance(cause, ray.exceptions.RayTaskError):
            cause = cause.cause
        if isinstance(cause, (ValueError, TypeError, ImportError)):
            raise cause from exc
        raise


def _chunks(items, fan_in):
    for i in range(0, len(items), fan_in):
        yield items[i : i + fan_in]


def _reduce_fields(metas, groups, fan_in, expected, metrics):
    # Schedule dependencies by reference. No barrier is needed between levels or fields.
    extract = ray.remote(num_returns=2)(_merge_field_from_groups_task)
    merge = ray.remote(num_returns=2)(_merge_field_bytes_task)
    inputs = defaultdict(list)
    for meta, group in zip(metas, groups):
        for name, size in meta["field_sizes"].items():
            inputs[name].append(group)
            metrics["tree_intermediate_bytes"] += size

    final_refs = {}
    size_refs = []
    for name in sorted(inputs):
        # Extract even a singleton on a worker so the driver never fetches a partial group.
        level = [extract.remote(name, *chunk, **expected) for chunk in _chunks(inputs[name], fan_in)]
        metrics["num_merge_tasks"] += len(level)
        depth = 2
        while len(level) > 1:
            next_level = []
            for chunk in _chunks(level, fan_in):
                if len(chunk) == 1:
                    next_level.append(chunk[0])
                    continue
                parts, sizes = zip(*chunk)
                size_refs.extend(sizes)  # Count each consumed output once, including carried singletons.
                next_level.append(merge.remote(name, *parts, **expected))
                metrics["num_merge_tasks"] += 1
            level = next_level
            depth += 1
        metrics["tree_levels"] = max(metrics["tree_levels"], depth)
        final_refs[name] = level[0][0]

    final = dict(zip(final_refs, _get(list(final_refs.values()))))
    metrics["tree_intermediate_bytes"] += sum(_get(size_refs))
    return final


def reduce_block_state_refs(
    block_refs: Sequence["ray.ObjectRef"],
    *,
    k: int,
    backend: str,
    fan_in: int = DEFAULT_STREAMING_QUANTILE_FAN_IN,
    seed: Optional[int] = 42,
) -> tuple[DatasetQuantileState, dict]:
    """Reduce Arrow state refs to a dataset state and serialized sketch byte counts.

    The driver owns all task outputs but fetches only group metadata, sizes and the
    final per-field states. Byte counts exclude Ray envelopes and metadata.
    """
    _integer(fan_in, "fan_in", 2)
    state = DatasetQuantileState(k, backend, seed)
    metrics = dict(
        num_blocks=len(block_refs),
        fan_in=fan_in,
        max_task_fan_in=min(fan_in, len(block_refs)),
        tree_levels=0,
        num_merge_tasks=0,
        map_output_bytes=0,
        tree_intermediate_bytes=0,
        driver_received_bytes=0,
        total_serialized_transfer_bytes=0,
    )
    if not block_refs:
        return state, metrics

    expected = dict(expected_k=state.k, expected_backend=state.backend)
    reduce_group = ray.remote(num_returns=2)(_reduce_block_group_task)
    tasks = [reduce_group.remote(*group, **expected) for group in _chunks(block_refs, fan_in)]
    meta_refs, groups = zip(*tasks)
    metas = _get(list(meta_refs))
    state.total_rows = sum(meta["group_rows"] for meta in metas)
    metrics["map_output_bytes"] = sum(meta["map_output_bytes"] for meta in metas)
    metrics["tree_levels"] = 1
    metrics["num_merge_tasks"] = len(groups)
    final = _get(groups[0]) if len(groups) == 1 else _reduce_fields(metas, groups, fan_in, expected, metrics)
    for name in sorted(final):
        field = _read_field(final[name], name, **expected)
        # Missing blocks contribute a null row per sample, not a null list or element.
        if field.sample_count > state.total_rows:
            raise ValueError("Field sample_count exceeds dataset total_rows")
        if field.sample_count < state.total_rows:
            field._add_missing(state.total_rows - field.sample_count)
        state.fields[name] = field
        metrics["driver_received_bytes"] += len(final[name])
    metrics["total_serialized_transfer_bytes"] = (
        metrics["map_output_bytes"] + metrics["tree_intermediate_bytes"] + metrics["driver_received_bytes"]
    )
    return state, metrics


def export_streaming_quantile_summary(output_path, summary):
    """Use the standalone writer for identical JSON and percentile column formatting."""
    # Writing an existing summary needs neither input rows nor the optional native backend.
    StreamingQuantileAnalysis(dataset=(), output_path=output_path, backend="builtin")._export(summary)


class RayStreamingQuantileAnalysis(StreamingQuantileAnalysis):
    """Summarize a RayDataset or Ray Data Dataset without collecting its rows.

    The built-in backend is reproducible for a fixed seed, partitioning and merge
    order. Set Ray Data's preserve_order option when scheduling may reorder blocks.
    """

    def __init__(
        self,
        dataset,
        output_path: Optional[str] = None,
        k: int = DEFAULT_STREAMING_QUANTILE_K,
        backend: str = "auto",
        chunk_size: int = DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE,
        fields: Optional[Sequence[str]] = None,
        seed: Optional[int] = 42,
        fan_in: int = DEFAULT_STREAMING_QUANTILE_FAN_IN,
        concurrency: Optional[int] = None,
        ray_remote_args: Optional[dict] = None,
    ):
        super().__init__(dataset, output_path, k, backend, chunk_size, fields, seed)
        self.fan_in = _integer(fan_in, "fan_in", 2)
        self.map_options = dict(ray_remote_args or {})
        if concurrency is not None:
            self.map_options["concurrency"] = concurrency

    def analyze(self, percentiles: Optional[Sequence[float]] = None, skip_export: bool = False) -> dict:
        ranks = DEFAULT_STREAMING_PERCENTILES if percentiles is None else _ranks(percentiles)
        dataset = getattr(self.dataset, "data", self.dataset)
        columns = _project_columns(dataset.columns() or [], self.fields)
        refs = []
        if columns:
            mapped = dataset.select_columns(columns).map_batches(
                _build_block_state_table,
                batch_format="pyarrow",
                batch_size=None,
                fn_kwargs=dict(
                    k=self.k, backend=self.backend, chunk_size=self.chunk_size, fields=self.fields, seed=self.seed
                ),
                **self.map_options,
            )
            refs = mapped.to_arrow_refs()

        self.state, metrics = reduce_block_state_refs(
            refs, k=self.k, backend=self.backend, fan_in=self.fan_in, seed=self.seed
        )
        if not columns:
            self.state.total_rows = dataset.count()
        summary = self.state.summarize(ranks, chunk_size=self.chunk_size)
        summary["distributed_metrics"] = metrics
        if not skip_export and self.output_path:
            export_streaming_quantile_summary(self.output_path, summary)
        return summary
