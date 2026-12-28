"""Bounded-window packing for pretokenized causal language model datasets."""

from dataclasses import dataclass
from functools import wraps
from numbers import Integral
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np
import pyarrow as pa
from pydantic import PositiveInt

from data_juicer.utils.model_utils import free_models

from ..base_op import OPERATORS, Mapper

OP_NAME = "sequence_packing_mapper"


@dataclass
class _Node:
    key: Tuple[int, int]
    left: Optional["_Node"] = None
    right: Optional["_Node"] = None
    height: int = 1

    def update_height(self):
        self.height = 1 + max(_height(self.left), _height(self.right))


def _height(node):
    return node.height if node else 0


def _rotate_left(root):
    pivot = root.right
    root.right = pivot.left
    pivot.left = root
    root.update_height()
    pivot.update_height()
    return pivot


def _rotate_right(root):
    pivot = root.left
    root.left = pivot.right
    pivot.right = root
    root.update_height()
    pivot.update_height()
    return pivot


def _rebalance(root):
    root.update_height()
    balance = _height(root.left) - _height(root.right)
    if balance > 1:
        if _height(root.left.right) > _height(root.left.left):
            root.left = _rotate_left(root.left)
        return _rotate_right(root)
    if balance < -1:
        if _height(root.right.left) > _height(root.right.right):
            root.right = _rotate_right(root.right)
        return _rotate_left(root)
    return root


class _AVLBinIndex:
    """Order open bins by (remaining capacity, creation order) for logarithmic best fit."""

    def __init__(self):
        self.root = None

    def insert(self, rem: int, bin_id: int):
        self.root = self._insert(self.root, (rem, bin_id))

    def _insert(self, node, key):
        if node is None:
            return _Node(key)
        if key < node.key:
            node.left = self._insert(node.left, key)
        elif key > node.key:
            node.right = self._insert(node.right, key)
        return _rebalance(node)

    def remove(self, rem: int, bin_id: int):
        self.root = self._remove(self.root, (rem, bin_id))

    def _remove(self, node, key):
        if node is None:
            raise KeyError(key)
        if key < node.key:
            node.left = self._remove(node.left, key)
        elif key > node.key:
            node.right = self._remove(node.right, key)
        else:
            if node.left is None:
                return node.right
            if node.right is None:
                return node.left
            successor = node.right
            while successor.left:
                successor = successor.left
            node.key = successor.key
            node.right = self._remove(node.right, successor.key)
        return _rebalance(node)

    def pop_best_fit(self, length: int) -> Optional[Tuple[int, int]]:
        node, best = self.root, None
        while node:
            if node.key >= (length, -1):
                best = node.key
                node = node.left
            else:
                node = node.right
        if best is not None:
            self.remove(*best)
        return best


class _MaxSegTreeBinIndex:
    """Keep subtree maxima so first fit can descend left whenever a left bin fits."""

    def __init__(self, window_size: int):
        self.base = 1 << (window_size - 1).bit_length()
        self.tree = [0] * (2 * self.base)

    def set_capacity(self, bin_id: int, rem: int):
        i = self.base + bin_id
        self.tree[i] = rem
        while i > 1:
            i //= 2
            self.tree[i] = max(self.tree[2 * i], self.tree[2 * i + 1])

    def find_first_fit(self, length: int) -> Optional[int]:
        if self.tree[1] < length:
            return None
        i = 1
        while i < self.base:
            i *= 2
            if self.tree[i] < length:
                i += 1
        return i - self.base


class _Segment(NamedTuple):
    ids: List[int]
    labels: Optional[List[int]]
    source_id: Any


def _positive_int(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")


def _validate_options(max_seq_len, pack_strategy, ignore_index, mask_segment_first_label, oversize_policy):
    _positive_int("max_seq_len", max_seq_len)
    if pack_strategy not in ("bfd", "ffd", "next_fit"):
        raise ValueError("pack_strategy must be 'bfd', 'ffd' or 'next_fit'")
    if not isinstance(ignore_index, int) or isinstance(ignore_index, bool):
        raise ValueError("ignore_index must be an integer")
    if not isinstance(mask_segment_first_label, bool):
        raise ValueError("mask_segment_first_label must be a bool")
    if oversize_policy not in ("raise", "drop", "truncate"):
        raise ValueError("oversize_policy must be 'raise', 'drop' or 'truncate'")


def _check_sequence(values, name):
    # NumPy batches may be dense matrices or ragged arrays of integer vectors.
    if isinstance(values, np.ndarray) and values.ndim >= 1:
        return
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{name} must be a sequence")


def _integer_list(values, name):
    _check_sequence(values, name)
    if isinstance(values, np.ndarray):
        if values.ndim != 1 or values.dtype.kind not in ("i", "u"):
            raise ValueError(f"{name} must be a one-dimensional integer array")
        return values.tolist()
    result = []
    for value in values:
        if type(value) is not int:
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError(f"{name} must contain only integers, got {value!r}")
            value = int(value)
        result.append(value)
    return result


def _source_id_at(source_ids, index):
    value = source_ids[index]
    return value.item() if isinstance(value, np.generic) else value


def _assign_bins(segments, max_seq_len, strategy):
    if not segments:
        return []

    # Python's stable sort preserves the original ordinal for equal lengths.
    if strategy != "next_fit":
        segments.sort(key=lambda segment: -len(segment.ids))
    if strategy == "bfd":
        best_fit = _AVLBinIndex()
    elif strategy == "ffd":
        first_fit = _MaxSegTreeBinIndex(len(segments))

    bins = []
    remaining = []
    for segment in segments:
        length = len(segment.ids)
        if strategy == "bfd":
            match = best_fit.pop_best_fit(length)
            bin_id = match[1] if match else None
        elif strategy == "ffd":
            bin_id = first_fit.find_first_fit(length)
        else:
            bin_id = len(bins) - 1 if bins and remaining[-1] >= length else None

        if bin_id is None:
            bin_id = len(bins)
            bins.append([])
            remaining.append(max_seq_len)
        bins[bin_id].append(segment)
        remaining[bin_id] -= length
        if strategy == "bfd" and remaining[bin_id]:
            best_fit.insert(remaining[bin_id], bin_id)
        elif strategy == "ffd":
            first_fit.set_capacity(bin_id, remaining[bin_id])
    return bins


def _empty_output(with_labels):
    columns = ("input_ids", "position_ids", "cu_seqlens", "segment_lengths", "num_segments", "source_ids")
    result = {name: [] for name in columns}
    if with_labels:
        result["labels"] = []
    return result


def pack_token_sequences(
    input_ids_list: Sequence[Any],
    labels_list: Optional[Sequence[Any]] = None,
    source_ids_list: Optional[Sequence[Any]] = None,
    max_seq_len: int = 4096,
    pack_strategy: str = "bfd",
    ignore_index: int = -100,
    mask_segment_first_label: bool = True,
    oversize_policy: str = "raise",
) -> Dict[str, List[Any]]:
    """Pack one window of documents into unpadded rows in bin creation order.

    BFD and FFD use O(W log W) placement time and O(W) index space for W
    documents. Validation and assembly also take linear time in the token count.
    """
    _validate_options(max_seq_len, pack_strategy, ignore_index, mask_segment_first_label, oversize_policy)
    _check_sequence(input_ids_list, "input_ids_list")
    for name, column in (("labels_list", labels_list), ("source_ids_list", source_ids_list)):
        if column is not None:
            _check_sequence(column, name)
            if len(column) != len(input_ids_list):
                raise ValueError(f"{name} must have the same number of rows as input_ids_list")

    segments = []
    for i, row in enumerate(input_ids_list):
        source_id = i if source_ids_list is None else _source_id_at(source_ids_list, i)
        if source_id is None:
            raise ValueError(f"source_id cannot be None at row {i}")
        ids = _integer_list(row, "input_ids")
        if not ids:
            raise ValueError(f"Empty input_ids for source_id={source_id!r}")
        labels = None
        if labels_list is not None:
            labels = _integer_list(labels_list[i], "labels")
            if len(labels) != len(ids):
                raise ValueError(f"labels and input_ids lengths differ for source_id={source_id!r}")
        if len(ids) > max_seq_len:
            if oversize_policy == "raise":
                raise ValueError(f"source_id={source_id!r} has length {len(ids)}, exceeding max_seq_len={max_seq_len}")
            if oversize_policy == "drop":
                continue
            ids = ids[:max_seq_len]
            if labels is not None:
                labels = labels[:max_seq_len]
        if labels is not None and mask_segment_first_label:
            labels[0] = ignore_index
        segments.append(_Segment(ids, labels, source_id))

    result = _empty_output(labels_list is not None)
    for group in _assign_bins(segments, max_seq_len, pack_strategy):
        ids, positions, offsets, labels = [], [], [0], []
        for segment in group:
            ids.extend(segment.ids)
            positions.extend(range(len(segment.ids)))
            offsets.append(len(ids))
            if segment.labels is not None:
                labels.extend(segment.labels)
        result["input_ids"].append(ids)
        result["position_ids"].append(positions)
        result["cu_seqlens"].append(offsets)
        result["segment_lengths"].append([len(segment.ids) for segment in group])
        result["num_segments"].append(len(group))
        result["source_ids"].append([segment.source_id for segment in group])
        if labels_list is not None:
            result["labels"].append(labels)
    return result


def unpack_packed_sequence(pack: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Validate a packed row and recover its segments, retaining any applied label masks."""
    required = ("input_ids", "position_ids", "cu_seqlens", "segment_lengths", "num_segments", "source_ids")
    for key in required:
        if key not in pack:
            raise ValueError(f"Missing packed column {key}")
    offsets = _integer_list(pack["cu_seqlens"], "cu_seqlens")
    lengths = _integer_list(pack["segment_lengths"], "segment_lengths")
    count = pack["num_segments"]
    if not isinstance(count, Integral) or isinstance(count, bool) or count < 0:
        raise ValueError("Invalid num_segments")
    count = int(count)
    _check_sequence(pack["source_ids"], "source_ids")
    if len(offsets) != count + 1 or len(lengths) != count or len(pack["source_ids"]) != count:
        raise ValueError("cu_seqlens, segment_lengths and source_ids must match num_segments")
    _check_sequence(pack["input_ids"], "input_ids")
    size = len(pack["input_ids"])
    if offsets[0] != 0 or offsets[-1] != size:
        raise ValueError("cu_seqlens must start at 0 and end at len(input_ids)")
    columns = ["input_ids", "position_ids"]
    if "labels" in pack:
        columns.append("labels")
    for key in columns[1:]:
        _check_sequence(pack[key], key)
        if len(pack[key]) != size:
            raise ValueError(f"{key} must have the same length as input_ids")

    segments = []
    for i, (start, end) in enumerate(zip(offsets, offsets[1:])):
        if end <= start or end > size or end - start != lengths[i]:
            raise ValueError("cu_seqlens must be strictly increasing and match segment_lengths")
        segment = {"source_id": _source_id_at(pack["source_ids"], i)}
        for key in columns:
            segment[key] = _integer_list(pack[key][start:end], key)
        if segment["position_ids"] != list(range(end - start)):
            raise ValueError("position_ids must start at zero and increase by one within each segment")
        segments.append(segment)
    return segments


def _arrow_sequences(column):
    # The kernel accepts ragged NumPy vectors. Avoid boxing every token via
    # Arrow scalars, but never let NumPy cast nullable integers to floats.
    if (
        (pa.types.is_list(column.type) or pa.types.is_large_list(column.type))
        and pa.types.is_integer(column.type.value_type)
        and all(chunk.values.null_count == 0 for chunk in column.chunks)
    ):
        return column.to_numpy()
    return column.to_pylist()


def _pack_arrow_batch(
    batch: pa.Table,
    indices=None,
    *,
    input_ids_key,
    labels_key,
    source_id_key,
    window_size,
    skip_op_error,
    output_schema,
    **packing_options,
) -> pa.Table:
    """Convert only the required columns of one window at a time."""
    if source_id_key is None and indices is not None and len(indices) != batch.num_rows:
        raise ValueError("indices must have the same number of rows as input_ids")
    tables = []
    for start in range(0, batch.num_rows, window_size):
        window = batch.slice(start, window_size)
        try:
            ids = _arrow_sequences(window[input_ids_key])
            labels = None
            if labels_key is not None:
                labels = ids if labels_key == input_ids_key else _arrow_sequences(window[labels_key])
            if source_id_key is not None:
                sources = window[source_id_key].to_pylist()
            else:
                end = start + window.num_rows
                sources = range(start, end) if indices is None else indices[start:end]
            packed = pack_token_sequences(ids, labels, sources, **packing_options)
            if packed["num_segments"]:
                tables.append(pa.Table.from_pydict(packed, schema=output_schema))
        except Exception as exc:
            if not skip_op_error:
                raise
            from loguru import logger

            logger.error(f"Skipping {OP_NAME} window at batch offset {start}: {exc}")
    return pa.concat_tables(tables) if tables else output_schema.empty_table()


class _RaySequencePackingBatchFn:
    """Ray actor pools require a callable class."""

    def __call__(self, batch, **kwargs):
        return _pack_arrow_batch(batch, **kwargs)


def _append_row_index_column(block, start, name):
    if not isinstance(block, pa.Table):
        from ray.data.block import BlockAccessor

        block = BlockAccessor.for_block(block).to_arrow()
    return block.append_column(name, pa.array(range(start, start + block.num_rows), type=pa.int64()))


def _attach_global_row_indices(dataset, index_col, *, runtime_env=None):
    """Assign fixed offsets from block metadata. Only workers access the rows."""
    import ray

    # Preserve source order through projection without changing the caller's context.
    ordered = ray.data.Dataset.copy(dataset, _deep_copy=True)
    ordered.context.execution_options.preserve_order = True
    materialized = ordered.materialize()
    append = ray.remote(_append_row_index_column).options(runtime_env=runtime_env)
    indexed = []
    offset = 0
    for bundle in materialized.iter_internal_ref_bundles():
        for ref, metadata in bundle.blocks:
            if metadata.num_rows == 0:
                continue
            indexed.append(append.remote(ref, offset, index_col))
            offset += metadata.num_rows
    return (ray.data.from_arrow_refs(indexed) if indexed else None), offset


@OPERATORS.register_module(OP_NAME)
class SequencePackingMapper(Mapper):
    """Pack token sequences into bounded rows with segment boundaries for isolated causal attention.

    Downstream training MUST use `cu_seqlens` (e.g. FlashAttention varlen) or an
    equivalent block-diagonal causal mask. Resetting `position_ids` alone still
    allows cross-document attention.

    PyTorch/Hugging Face causal LM loss pairs `shift_logits = logits[:-1]` with
    `shift_labels = labels[1:]`. Masking every segment's first label prevents
    the previous document's last logit from predicting that label, preserving
    the supervised pairs of independent documents.

    This terminal mapper replaces all input columns. It packs each map window
    independently, so changing shard or window boundaries can change packing.
    """

    _batched_op = True
    _supported_exec_modes = ("default", "ray", "ray_partitioned")

    def __init__(
        self,
        input_ids_key: str = "input_ids",
        labels_key: Optional[str] = None,
        source_id_key: Optional[str] = None,
        max_seq_len: PositiveInt = 4096,
        pack_strategy: str = "bfd",
        window_size: Optional[PositiveInt] = None,
        ignore_index: int = -100,
        mask_segment_first_label: bool = True,
        oversize_policy: str = "raise",
        *args,
        **kwargs,
    ):
        """
        Initialize a bounded-window sequence packer.

        :param input_ids_key: Column containing nonempty integer token sequences.
        :param labels_key: Optional aligned labels column. Set to input_ids_key for pretraining.
        :param source_id_key: Optional string or integer ID column. Defaults to dataset row indices.
        :param max_seq_len: Maximum tokens in a pack. No padding or separator tokens are added.
        :param pack_strategy: Best-fit decreasing (bfd), first-fit decreasing (ffd), or ordered next_fit.
        :param window_size: Maximum number of rows packed together. Defaults to batch_size.
        :param ignore_index: Ignored label value used by the training loss.
        :param mask_segment_first_label: Mask segment starts to prevent shifted loss across documents.
        :param oversize_policy: Raise an error (raise), discard (drop), or keep a prefix (truncate).
        :param args: Additional positional arguments for Mapper.
        :param kwargs: Additional keyword arguments for Mapper.
        """
        super().__init__(*args, **kwargs)
        if not isinstance(input_ids_key, str) or not input_ids_key:
            raise ValueError("input_ids_key must be a non-empty string")
        for name, key in (("labels_key", labels_key), ("source_id_key", source_id_key)):
            if key is not None and (not isinstance(key, str) or not key):
                raise ValueError(f"{name} must be None or a non-empty string")
        _validate_options(max_seq_len, pack_strategy, ignore_index, mask_segment_first_label, oversize_policy)
        self.input_ids_key = input_ids_key
        self.labels_key = labels_key
        self.source_id_key = source_id_key
        # Partitioned execution must converge before assigning global indices.
        self._requires_shared_arrow_schema = self.source_id_key is None
        self.max_seq_len = max_seq_len
        self.pack_strategy = pack_strategy
        self.window_size = window_size
        self.effective_window_size = self.batch_size if window_size is None else window_size
        _positive_int("batch_size" if window_size is None else "window_size", self.effective_window_size)
        self.ignore_index = ignore_index
        self.mask_segment_first_label = mask_segment_first_label
        self.oversize_policy = oversize_policy

    def _get_output_features(self, input_features):
        from datasets import List, Value

        src_feature = Value("int64")
        if self.source_id_key is not None:
            src_feature = input_features[self.source_id_key]
            if not isinstance(src_feature, Value) or not (
                src_feature.dtype in ("string", "large_string") or src_feature.dtype.startswith(("int", "uint"))
            ):
                raise ValueError(f"{self.source_id_key} must be a scalar string or integer source ID column")
        features = {
            "input_ids": List(Value("int64")),
            "position_ids": List(Value("int64")),
            "cu_seqlens": List(Value("int64")),
            "segment_lengths": List(Value("int64")),
            "num_segments": Value("int64"),
            "source_ids": List(src_feature),
        }
        if self.labels_key is not None:
            features["labels"] = List(Value("int64"))
        return features

    def _required_columns(self, columns):
        keys = dict.fromkeys([self.input_ids_key, self.labels_key, self.source_id_key])
        needed = [key for key in keys if key is not None]
        missing = [key for key in needed if key not in columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        return needed

    def _terminal_output_columns(self) -> Tuple[str, ...]:
        return tuple(_empty_output(self.labels_key is not None))

    def _get_arrow_output_schema(self, input_schema: pa.Schema) -> pa.Schema:
        self._required_columns(input_schema.names)
        source_type = pa.int64()
        if self.source_id_key is not None:
            source_type = input_schema.types[input_schema.names.index(self.source_id_key)]
            if not isinstance(source_type, pa.DataType) or not (
                pa.types.is_string(source_type)
                or pa.types.is_large_string(source_type)
                or pa.types.is_integer(source_type)
            ):
                raise ValueError(f"{self.source_id_key} must be a scalar string or integer source ID column")
        fields = dict.fromkeys(self._terminal_output_columns(), pa.list_(pa.int64()))
        fields["num_segments"] = pa.int64()
        fields["source_ids"] = pa.list_(source_type)
        return pa.schema(fields)

    def _arrow_batch_options(self, output_schema, source_id_key):
        return dict(
            input_ids_key=self.input_ids_key,
            labels_key=self.labels_key,
            source_id_key=source_id_key,
            window_size=self.effective_window_size,
            skip_op_error=self.skip_op_error,
            output_schema=output_schema,
            max_seq_len=self.max_seq_len,
            pack_strategy=self.pack_strategy,
            ignore_index=self.ignore_index,
            mask_segment_first_label=self.mask_segment_first_label,
            oversize_policy=self.oversize_policy,
        )

    def _preserve_arrow_schema(self, process):
        @wraps(process)
        def wrapped(sample, *args, _output_schema=None, **kwargs):
            if not isinstance(sample, pa.Table):
                return process(sample, *args, **kwargs)
            schema = self._get_arrow_output_schema(sample.schema)
            projected = sample.select(self._required_columns(sample.column_names))
            return _pack_arrow_batch(
                projected, *args, **kwargs, **self._arrow_batch_options(schema, self.source_id_key)
            )

        return wrapped

    def run_ray(self, dataset):
        """Pack stateless Arrow windows, replacing the entire input schema."""
        import ray
        from ray.data import TaskPoolStrategy

        from data_juicer.core.data.ray_dataset import (
            _build_actor_pool_strategy,
            _build_ray_resource_kwargs,
        )

        schema = dataset.schema()
        if schema is None:
            schema = pa.schema([])
        output_schema = self._get_arrow_output_schema(schema)
        needed = self._required_columns(schema.names)
        if list(schema.names) != needed:
            dataset = dataset.select_columns(needed)

        source_key = self.source_id_key
        if source_key is None:
            source_key = "__dj_sequence_packing_source_id__"
            while source_key in needed:
                source_key += "_"
            dataset, count = _attach_global_row_indices(dataset, source_key, runtime_env=self.runtime_env)
            if not count:
                return ray.data.from_arrow(output_schema.empty_table())
        elif not dataset.take(1):
            # Ray skips the UDF on empty inputs, losing the terminal schema.
            return ray.data.from_arrow(output_schema.empty_table())

        concurrency = None if self.num_proc == -1 else self.num_proc
        actor = self.use_ray_actor()
        compute = _build_actor_pool_strategy(concurrency) if actor else TaskPoolStrategy(size=concurrency)
        return dataset.map_batches(
            _RaySequencePackingBatchFn if actor else _pack_arrow_batch,
            fn_kwargs=self._arrow_batch_options(output_schema, source_key),
            batch_size=self.effective_window_size,
            batch_format="pyarrow",
            compute=compute,
            **_build_ray_resource_kwargs(self),
        )

    def process_batched(self, samples, indices=None):
        needed = self._required_columns(samples)
        ids = samples[self.input_ids_key]
        for key in needed:
            _check_sequence(samples[key], key)
            if len(samples[key]) != len(ids):
                raise ValueError(f"Column {key} must have the same number of rows as {self.input_ids_key}")
        labels = samples[self.labels_key] if self.labels_key is not None else None
        sources = samples[self.source_id_key] if self.source_id_key is not None else indices
        if sources is not None and len(sources) != len(ids):
            raise ValueError("indices must have the same number of rows as input_ids")

        result = _empty_output(labels is not None)
        for start in range(0, len(ids), self.effective_window_size):
            end = min(start + self.effective_window_size, len(ids))
            packed = pack_token_sequences(
                ids[start:end],
                labels_list=labels[start:end] if labels is not None else None,
                source_ids_list=sources[start:end] if sources is not None else range(start, end),
                max_seq_len=self.max_seq_len,
                pack_strategy=self.pack_strategy,
                ignore_index=self.ignore_index,
                mask_segment_first_label=self.mask_segment_first_label,
                oversize_policy=self.oversize_policy,
            )
            for key, values in packed.items():
                result[key].extend(values)
        return result

    def run(self, dataset, *, exporter=None, tracer=None):
        from datasets import Features

        from data_juicer.core.data import NestedDataset

        # Bypass Mapper.run's feature merge. Packing replaces rows and their entire schema.
        dataset = super(Mapper, self).run(dataset)
        projected = dataset.select_columns(self._required_columns(dataset.column_names))
        terminal_features = Features(self._get_output_features(projected.features))
        if len(projected) == 0:
            return NestedDataset.from_dict({col: [] for col in terminal_features}, features=terminal_features)

        if self.skip_op_error:
            # Keep the wrapped method visible to NestedDataset's batched-op detection.
            @wraps(self.process)
            def map_fn(*args, **kwargs):
                result = self.process(*args, **kwargs)
                if result.keys() != terminal_features.keys() and not any(result.values()):
                    # catch_map_batches_exception returns empty input and bookkeeping columns.
                    return {col: [] for col in terminal_features}
                return result

        else:
            map_fn = self.process

        new_dataset = projected.map(
            map_fn,
            num_proc=self.runtime_np(),
            with_indices=self.source_id_key is None,
            batch_size=self.effective_window_size,
            remove_columns=list(projected.column_names),
            features=terminal_features,
            desc=self._name + "_process",
        )
        free_models()
        return new_dataset
