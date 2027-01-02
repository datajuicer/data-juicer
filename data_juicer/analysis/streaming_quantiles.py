"""Mergeable summaries of numeric Data-Juicer statistics from Arrow batches."""

import csv
import importlib
import json
import math
import os
import struct
from numbers import Real
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from data_juicer.utils.constant import DEFAULT_PREFIX, Fields

DEFAULT_STREAMING_QUANTILE_K = 800
DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE = 65536
DEFAULT_STREAMING_PERCENTILES = (0.25, 0.5, 0.75, 0.95, 0.99)
MEMORY_SCOPE_NOTE = (
    "Bounded memory applies to summary computation only, excluding dataset loading and operator execution. "
    "Working memory depends on the selected fields, retained sketches and values in one chunk, including list elements."
)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _seed(seed):
    return None if seed is None else _integer(seed, "seed")


def _rank(q):
    if isinstance(q, bool) or not isinstance(q, Real) or not 0 <= q <= 1:
        raise ValueError("Percentiles must be finite numbers in [0, 1]")
    return float(q)


def _ranks(percentiles):
    if isinstance(percentiles, np.ndarray):
        percentiles = percentiles.tolist()
    if isinstance(percentiles, (str, bytes)) or not isinstance(percentiles, Sequence):
        raise ValueError("Expected a sequence of percentiles")
    return list(dict.fromkeys(_rank(q) for q in percentiles))


def tie_aware_rank_error(sorted_exact_values: np.ndarray, quantile: float, estimate: float) -> float:
    """Distance to the empirical interval [P(X < estimate), P(X <= estimate)]."""
    q = _rank(quantile)
    if sorted_exact_values.ndim != 1 or not sorted_exact_values.size or not math.isfinite(estimate):
        raise ValueError("Expected a non-empty sorted vector and a finite estimate")
    left = np.searchsorted(sorted_exact_values, estimate, side="left") / sorted_exact_values.size
    right = np.searchsorted(sorted_exact_values, estimate, side="right") / sorted_exact_values.size
    return float(max(0.0, left - q, q - right))


def _pack(magic, header, payload):
    header = dict(header, version=1, payload_bytes=len(payload))
    encoded = json.dumps(header, allow_nan=False, separators=(",", ":")).encode()
    return magic + struct.pack(">I", len(encoded)) + encoded + payload


def _unpack(data, magic, keys):
    if not isinstance(data, bytes) or len(data) < 12 or not data.startswith(magic):
        raise ValueError("Invalid KLL magic or truncated header")
    end = 12 + struct.unpack_from(">I", data, 8)[0]
    if end > len(data):
        raise ValueError("Truncated KLL header")
    header = json.loads(data[12:end].decode())
    if not isinstance(header, dict) or set(header) != {"version", "payload_bytes", *keys}:
        raise ValueError("Invalid KLL header")
    if _integer(header.pop("version"), "version") != 1:
        raise ValueError("Unsupported KLL version")
    if _integer(header.pop("payload_bytes"), "payload_bytes") != len(data) - end:
        raise ValueError("Truncated or trailing KLL data")
    return header, data[end:]


def _finite_vector(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Expected a one-dimensional array of finite numbers")
    return values


def _check_range(n, low, high):
    if n == 0 and low is None and high is None:
        return
    if not n or not all(type(v) in (float, int) and math.isfinite(v) for v in (low, high)) or low > high:
        raise ValueError("Invalid KLL extrema")


class BuiltinKLLSketch:
    """Karnin, Lang and Liberty (2016) compactors with implicit weights of 2**level."""

    min_k = 8
    c = 2.0 / 3.0
    _magic = b"DJKLLB01"

    def __init__(self, k: int = DEFAULT_STREAMING_QUANTILE_K, seed: Optional[int] = 42):
        self.k = _integer(k, "k", self.min_k)
        self._rng = np.random.Generator(np.random.PCG64(_seed(seed)))
        self.n = 0
        self.min_value = self.max_value = None
        self._levels: List[np.ndarray] = [np.empty(0)]

    @property
    def retained_items(self):
        return sum(level.size for level in self._levels)

    def _capacity(self, h):
        return max(self.min_k, math.ceil(self.k * self.c ** (len(self._levels) - 1 - h)))

    def _compress(self):
        # Adding a level shrinks the capacities below it. Revisit the lowest overflow first.
        while True:
            for h, level in enumerate(self._levels):
                if level.size > self._capacity(h):
                    break
            else:
                return
            level.sort()
            if level.size % 2:
                if self._rng.integers(2):
                    keep, level = level[:1].copy(), level[1:]
                else:
                    keep, level = level[-1:].copy(), level[:-1]
            else:
                keep = np.empty(0)
            self._levels[h] = keep
            offset = self._rng.integers(2)
            promoted = level[offset::2].copy()
            if h + 1 == len(self._levels):
                self._levels.append(promoted)
            else:
                self._levels[h + 1] = np.concatenate((self._levels[h + 1], promoted))

    def _extend(self, n, low, high):
        self.min_value = min(self.min_value, low) if self.n else low
        self.max_value = max(self.max_value, high) if self.n else high
        self.n += n

    def update_array(self, values: np.ndarray):
        self._update_finite(_finite_vector(values))

    def _update_finite(self, values):
        if values.size:
            self._extend(values.size, float(values.min()), float(values.max()))
            self._levels[0] = np.concatenate((self._levels[0], values))
            self._compress()

    def merge(self, other: "BuiltinKLLSketch"):
        if not isinstance(other, BuiltinKLLSketch) or other.k != self.k:
            raise ValueError("Incompatible KLL backend or k")
        if not other.n:
            return
        self._extend(other.n, other.min_value, other.max_value)
        for h, level in enumerate(other._levels):
            if h == len(self._levels):
                self._levels.append(level.copy())
            else:
                self._levels[h] = np.concatenate((self._levels[h], level))
        self._compress()

    def get_quantiles(self, ranks: Sequence[float]) -> Dict[float, Optional[float]]:
        ranks = _ranks(ranks)
        if not self.n:
            return dict.fromkeys(ranks)
        values = np.concatenate(self._levels)
        weights = np.repeat(
            np.int64(1) << np.arange(len(self._levels), dtype=np.int64),
            [level.size for level in self._levels],
        )
        order = np.argsort(values)
        cumulative = np.cumsum(weights[order])
        result = {}
        for q in ranks:
            if q == 0 or q == 1:
                result[q] = self.min_value if q == 0 else self.max_value
            else:
                i = min(int(np.searchsorted(cumulative, q * self.n, side="left")), order.size - 1)
                result[q] = min(self.max_value, max(self.min_value, float(values[order[i]])))
        return result

    def get_quantile(self, rank: float) -> Optional[float]:
        return self.get_quantiles([rank])[rank]

    def to_bytes(self) -> bytes:
        header = dict(
            k=self.k,
            n=self.n,
            min_value=self.min_value,
            max_value=self.max_value,
            sizes=[level.size for level in self._levels],
            rng=self._rng.bit_generator.state,
        )
        return _pack(self._magic, header, b"".join(level.astype("<f8", copy=False).tobytes() for level in self._levels))

    @classmethod
    def from_bytes(cls, data: bytes) -> "BuiltinKLLSketch":
        header, payload = _unpack(data, cls._magic, ("k", "n", "min_value", "max_value", "sizes", "rng"))
        obj = cls(header["k"])
        obj.n = _integer(header["n"], "n")
        obj.min_value, obj.max_value = header["min_value"], header["max_value"]
        _check_range(obj.n, obj.min_value, obj.max_value)
        sizes = header["sizes"]
        if not isinstance(sizes, list) or not 1 <= len(sizes) <= 63:
            raise ValueError("Invalid KLL level count")
        weight = sum(_integer(size, "size") << h for h, size in enumerate(sizes))
        if (
            weight != obj.n
            or weight > np.iinfo(np.int64).max
            or sum(sizes) * 8 != len(payload)
            or (len(sizes) > 1 and not sizes[-1])
        ):
            raise ValueError("Invalid KLL lengths or total weight")
        values = _finite_vector(np.frombuffer(payload, dtype="<f8"))
        if obj.n and (values.min() < obj.min_value or values.max() > obj.max_value):
            raise ValueError("KLL values outside extrema")
        obj._levels = [part.copy() for part in np.split(values, np.cumsum(sizes[:-1], dtype=int))]
        if any(size > obj._capacity(h) for h, size in enumerate(sizes)):
            raise ValueError("Invalid KLL capacity")
        try:
            obj._rng.bit_generator.state = header["rng"]
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Invalid KLL random state") from exc
        if obj._rng.bit_generator.state != header["rng"]:
            raise ValueError("Invalid KLL random state")
        return obj


def resolve_kll_backend(backend: str = "auto") -> str:
    """Use an installed DataSketches package when requested, without dependency installation."""
    if backend == "builtin":
        return backend
    if backend not in ("auto", "datasketches"):
        raise ValueError("backend must be 'auto', 'builtin' or 'datasketches'")
    try:
        importlib.import_module("datasketches")
    except ImportError as exc:
        if backend == "datasketches":
            raise ImportError("Install datasketches or choose backend='builtin'") from exc
        return "builtin"
    return "datasketches"


class DataSketchesKLLSketch:
    """Adapter for native KLL sketches. DataSketches controls its own randomness."""

    _magic = b"DJKLLA01"

    def __init__(self, k: int = DEFAULT_STREAMING_QUANTILE_K, seed: Optional[int] = 42):
        self.k = _integer(k, "k", 8)
        _seed(seed)
        module = importlib.import_module(resolve_kll_backend("datasketches"))
        self._double = hasattr(module, "kll_doubles_sketch")
        self._type = module.kll_doubles_sketch if self._double else module.kll_floats_sketch
        self._sketch = self._type(k)
        self.min_value = self.max_value = None

    @property
    def n(self):
        return self._sketch.n

    @property
    def retained_items(self):
        return self._sketch.num_retained

    def update_array(self, values: np.ndarray):
        self._update_finite(_finite_vector(values))

    def _update_finite(self, values):
        if not values.size:
            return
        data = values if self._double else values.astype(np.float32)
        if not self._double and not np.isfinite(data).all():
            raise ValueError("Value outside native float32 range")
        self._sketch.update(data)
        self._extend(float(values.min()), float(values.max()))

    def _extend(self, low, high):
        self.min_value = low if self.min_value is None else min(self.min_value, low)
        self.max_value = high if self.max_value is None else max(self.max_value, high)

    def merge(self, other: "DataSketchesKLLSketch"):
        if not isinstance(other, DataSketchesKLLSketch) or self.k != other.k or self._double != other._double:
            raise ValueError("Incompatible KLL backend or k")
        if other.n:
            self._sketch.merge(other._sketch)
            self._extend(other.min_value, other.max_value)

    def get_quantile(self, rank: float) -> Optional[float]:
        rank = _rank(rank)
        if not self.n or rank == 0:
            return self.min_value
        if rank == 1:
            return self.max_value
        value = self._sketch.get_quantile(rank, inclusive=True)
        return min(self.max_value, max(self.min_value, float(value)))

    def get_quantiles(self, ranks: Sequence[float]) -> Dict[float, Optional[float]]:
        return {q: self.get_quantile(q) for q in _ranks(ranks)}

    def to_bytes(self) -> bytes:
        header = dict(k=self.k, n=self.n, double=self._double, min_value=self.min_value, max_value=self.max_value)
        return _pack(self._magic, header, self._sketch.serialize())

    @classmethod
    def from_bytes(cls, data: bytes) -> "DataSketchesKLLSketch":
        header, payload = _unpack(data, cls._magic, ("k", "n", "double", "min_value", "max_value"))
        obj = cls(header["k"])
        n = _integer(header["n"], "n")
        obj.min_value, obj.max_value = header["min_value"], header["max_value"]
        _check_range(n, obj.min_value, obj.max_value)
        if header["double"] is not obj._double or not payload:
            raise ValueError("Invalid DataSketches payload or incompatible precision")
        try:
            obj._sketch = obj._type.deserialize(payload)
        except (RuntimeError, TypeError, IndexError, OverflowError) as exc:
            raise ValueError("Invalid DataSketches payload") from exc
        if obj._sketch.k != obj.k or obj.n != n or len(obj._sketch.serialize()) != len(payload):
            raise ValueError("Inconsistent DataSketches payload")
        weight = 0
        for value, count in obj._sketch:
            if not math.isfinite(value) or count <= 0:
                raise ValueError("Invalid DataSketches item")
            weight += count
        if weight != n:
            raise ValueError("Invalid DataSketches weight")
        return obj


def _value_kind(dtype):
    if pa.types.is_null(dtype):
        return "unknown"
    is_list = pa.types.is_list(dtype) or pa.types.is_large_list(dtype) or pa.types.is_fixed_size_list(dtype)
    if is_list:
        dtype = dtype.value_type
    if pa.types.is_integer(dtype) or pa.types.is_floating(dtype) or pa.types.is_decimal(dtype):
        return "list" if is_list else "scalar"
    if is_list and pa.types.is_null(dtype):
        return "list"
    return None


def _combine_kind(left, right):
    if left == "unknown":
        return right
    if right not in ("unknown", left):
        raise ValueError("Incompatible scalar and list fields")
    return left


class FieldQuantileState:
    """One numeric field. Counts refer to rows except for flattened values and inner nulls."""

    _magic = b"DJKLLF01"
    _counts = (
        "sample_count",
        "null_count",
        "null_list_count",
        "null_element_count",
        "empty_list_count",
        "nan_count",
        "pos_inf_count",
        "neg_inf_count",
    )
    _schema = ("field_name", "source_section", "value_kind", "backend", "k", "seed")

    def __init__(
        self,
        field_name: str,
        source_section: str = "stats",
        value_kind: str = "unknown",
        backend: str = "auto",
        k: int = DEFAULT_STREAMING_QUANTILE_K,
        seed: Optional[int] = 42,
    ):
        if not isinstance(field_name, str) or not field_name or source_section not in ("stats", "meta", "top_level"):
            raise ValueError("Invalid field name or source section")
        if value_kind not in ("unknown", "scalar", "list"):
            raise ValueError("Invalid value kind")
        self.field_name = field_name
        self.source_section = source_section
        self.value_kind = value_kind
        self.backend = resolve_kll_backend(backend)
        self.k = _integer(k, "k", 8)
        self.seed = _seed(seed)
        sketch_type = BuiltinKLLSketch if self.backend == "builtin" else DataSketchesKLLSketch
        self.sketch = sketch_type(k, seed)
        for name in self._counts:
            setattr(self, name, 0)
        self.finite_count = 0
        self.mean = None
        self.m2 = 0.0

    @property
    def min_value(self):
        return self.sketch.min_value

    @property
    def max_value(self):
        return self.sketch.max_value

    @property
    def non_finite_count(self):
        return self.nan_count + self.pos_inf_count + self.neg_inf_count

    @property
    def std(self):
        if self.finite_count < 2:
            return None
        return math.sqrt(max(0.0, self.m2) / (self.finite_count - 1))

    def _add_moments(self, count, mean, m2):
        # Chan's parallel formula works for both Arrow chunks and merged summaries.
        if not count:
            return
        if not self.finite_count:
            self.mean, self.m2 = mean, m2
        else:
            delta = mean - self.mean
            ratio = count / (self.finite_count + count)
            self.mean += delta * ratio
            self.m2 += m2 + delta * delta * self.finite_count * ratio
        self.finite_count += count

    def _add_missing(self, count):
        self.sample_count += count
        self.null_count += count

    def update_arrow_array(self, arr: pa.Array, parent_null_count: int = 0):
        """Ingest a child array with null parents already filtered out."""
        _integer(parent_null_count, "parent_null_count")
        kind = _value_kind(arr.type)
        if kind is None:
            raise ValueError(f"Unsupported numeric field type {arr.type}")
        self.value_kind = _combine_kind(self.value_kind, kind)
        self._add_missing(parent_null_count)
        self.sample_count += len(arr)
        self.null_count += arr.null_count
        if kind == "unknown":
            return
        if kind == "list":
            self.null_list_count += arr.null_count
            self.empty_list_count += pc.sum(pc.equal(pc.list_value_length(arr), 0)).as_py() or 0
            arr = pc.list_flatten(pc.drop_null(arr))
            self.null_element_count += arr.null_count
            self.null_count += arr.null_count
        if len(arr) == arr.null_count:
            return
        values = pc.cast(pc.drop_null(arr), pa.float64(), safe=False).to_numpy()
        if not pa.types.is_integer(arr.type):
            finite = np.isfinite(values)
            if not finite.all():
                invalid = values[~finite]
                self.nan_count += int(np.isnan(invalid).sum())
                self.pos_inf_count += int(np.isposinf(invalid).sum())
                self.neg_inf_count += int(np.isneginf(invalid).sum())
                values = values[finite]
        if values.size:
            self.sketch._update_finite(values)
            mean = float(values.mean())
            self._add_moments(values.size, mean, float(np.square(values - mean).sum()))

    def _validate_merge(self, other):
        for key in ("field_name", "source_section", "backend", "k"):
            if getattr(self, key) != getattr(other, key):
                raise ValueError(f"Mismatched {key}")
        return _combine_kind(self.value_kind, other.value_kind)

    def merge(self, other: "FieldQuantileState"):
        self.value_kind = self._validate_merge(other)
        self.sketch.merge(other.sketch)
        self._add_moments(other.finite_count, other.mean, other.m2)
        for name in self._counts:
            setattr(self, name, getattr(self, name) + getattr(other, name))

    def _metadata(self):
        return {name: getattr(self, name) for name in (*self._schema, *self._counts, "finite_count", "mean", "m2")}

    def to_bytes(self) -> bytes:
        return _pack(self._magic, self._metadata(), self.sketch.to_bytes())

    @classmethod
    def from_bytes(cls, data: bytes) -> "FieldQuantileState":
        keys = (*cls._schema, *cls._counts, "finite_count", "mean", "m2")
        header, payload = _unpack(data, cls._magic, keys)
        if header["backend"] not in ("builtin", "datasketches"):
            raise ValueError("Invalid serialized backend")
        expected = BuiltinKLLSketch if header["backend"] == "builtin" else DataSketchesKLLSketch
        if not payload.startswith(expected._magic):
            raise ValueError("Inconsistent field backend")
        obj = cls(**{key: header[key] for key in cls._schema})
        obj.sketch = expected.from_bytes(payload)
        for name in (*cls._counts, "finite_count"):
            setattr(obj, name, _integer(header[name], name))
        obj.mean, obj.m2 = header["mean"], header["m2"]
        obj._validate_counts()
        return obj

    def _validate_counts(self):
        if self.sketch.k != self.k or self.sketch.n != self.finite_count:
            raise ValueError("Field and sketch disagree")
        if type(self.m2) not in (float, int) or not math.isfinite(self.m2) or self.m2 < 0:
            raise ValueError("Invalid field m2")
        if self.finite_count:
            if type(self.mean) not in (float, int) or not math.isfinite(self.mean):
                raise ValueError("Invalid field mean")
            if self.finite_count == 1 and (self.m2 or self.min_value != self.mean or self.max_value != self.mean):
                raise ValueError("Invalid singleton field moments")
        elif self.mean is not None or self.m2:
            raise ValueError("Invalid empty field moments")
        count = self.finite_count + self.non_finite_count
        if self.value_kind == "list":
            null_rows = self.null_count - self.null_element_count
            populated = self.sample_count - null_rows - self.empty_list_count
            elements = count + self.null_element_count
            if (
                null_rows < self.null_list_count
                or populated < 0
                or elements < populated
                or (not populated and elements)
            ):
                raise ValueError("Invalid list counts")
        elif (
            self.null_element_count
            or self.null_list_count
            or self.empty_list_count
            or self.null_count + count != self.sample_count
            or (self.value_kind == "unknown" and count)
        ):
            raise ValueError("Invalid scalar counts")

    def to_summary_dict(self, percentiles: Sequence[float]) -> Dict[str, Any]:
        estimates = self.sketch.get_quantiles(percentiles)
        return dict(
            self._metadata(),
            non_finite_count=self.non_finite_count,
            std=self.std,
            min=self.min_value,
            max=self.max_value,
            quantiles={str(q): v for q, v in estimates.items()},
            sketch_retained_items=self.sketch.retained_items,
            serialized_bytes=len(self.to_bytes()),
        )


_SECTIONS = {Fields.stats: "stats", Fields.meta: "meta"}


def _field_specs(fields):
    if fields is None:
        return None
    if (
        isinstance(fields, str)
        or not isinstance(fields, Sequence)
        or any(not isinstance(f, str) or not f for f in fields)
    ):
        raise ValueError("fields must be a sequence of non-empty field names")
    return tuple(fields)


def _requested_child(column, name, requested):
    section = _SECTIONS[column]
    if requested is None:
        return section == "stats" or name.startswith(DEFAULT_PREFIX)
    return any(spec in requested for spec in (name, f"{section}.{name}", f"{column}.{name}"))


def _json_section_needed(column, requested):
    if column.name not in _SECTIONS or getattr(column.type, "extension_name", None) != "arrow.json":
        return False
    if requested is None:
        return True
    return any(
        "." not in name or name.startswith((f"{column.name}.", f"{_SECTIONS[column.name]}.")) for name in requested
    )


def _decode_json_sections(record, requested):
    # Recent HF Datasets versions store stats initialized with {} as Json instead of a struct.
    for i, column in enumerate(record.schema):
        if not _json_section_needed(column, requested):
            continue
        rows = []
        for value in record.column(i):
            row = json.loads(value.as_py()) if value.is_valid else None
            if isinstance(row, dict):
                rows.append({k: v for k, v in row.items() if _requested_child(column.name, k, requested)})
            else:
                rows.append(None)
        record = record.set_column(i, column.name, pa.array(rows))
    return record


def _select_columns(schema, requested):
    has_sections = any(name in schema.names for name in _SECTIONS)
    for column in schema:
        name = column.name
        if name not in _SECTIONS:
            include = not has_sections if requested is None else name in requested
            if include and _value_kind(column.type) is not None:
                yield name, "top_level", name
        elif pa.types.is_struct(column.type):
            for child in column.type:
                if _requested_child(name, child.name, requested) and _value_kind(child.type) is not None:
                    yield name, _SECTIONS[name], child.name


def _record_batches(table, chunk_size=None):
    if isinstance(table, pa.RecordBatch):
        if not chunk_size or len(table) <= chunk_size:
            yield table
        else:
            for start in range(0, len(table), chunk_size):
                yield table.slice(start, chunk_size)
    elif isinstance(table, pa.Table):
        if not len(table):
            yield pa.RecordBatch.from_arrays([pa.array([], type=f.type) for f in table.schema], schema=table.schema)
        else:
            yield from table.to_batches(max_chunksize=chunk_size)
    else:
        raise TypeError("Expected an Arrow Table or RecordBatch")


class DatasetQuantileState:
    """Mergeable summaries indexed by field name, including rows missing from a block schema."""

    _magic = b"DJKLLD01"

    def __init__(self, k: int = DEFAULT_STREAMING_QUANTILE_K, backend: str = "auto", seed: Optional[int] = 42):
        self.k = _integer(k, "k", 8)
        self.backend = resolve_kll_backend(backend)
        self.seed = _seed(seed)
        self.total_rows = 0
        self.fields: Dict[str, FieldQuantileState] = {}

    def update_arrow_batch(
        self, batch: Union[pa.RecordBatch, pa.Table], requested_fields: Optional[Sequence[str]] = None
    ):
        requested = _field_specs(requested_fields)
        for record in _record_batches(batch):
            record = _decode_json_sections(record, requested)
            seen = set()
            masks = {}
            for column, section, name in _select_columns(record.schema, requested):
                if name not in self.fields:
                    field = FieldQuantileState(name, section, k=self.k, backend=self.backend, seed=self.seed)
                    field._add_missing(self.total_rows)
                    self.fields[name] = field
                field = self.fields[name]
                if field.source_section != section or name in seen:
                    raise ValueError(f"Ambiguous field {name!r} across sections")
                seen.add(name)
                arr = record.column(column)
                parent_null_count = 0
                if section != "top_level":
                    parent = arr
                    arr = parent.field(name)
                    parent_null_count = parent.null_count
                    if parent_null_count:
                        if column not in masks:
                            masks[column] = pc.is_valid(parent)
                        arr = pc.filter(arr, masks[column])
                field.update_arrow_array(arr, parent_null_count)
            for name in self.fields.keys() - seen:
                self.fields[name]._add_missing(len(record))
            self.total_rows += len(record)

    def merge(self, other: "DatasetQuantileState"):
        if self.k != other.k or self.backend != other.backend:
            raise ValueError("Mismatched dataset k or backend")
        for name in self.fields.keys() & other.fields.keys():
            self.fields[name]._validate_merge(other.fields[name])
        for name in self.fields.keys() - other.fields.keys():
            self.fields[name]._add_missing(other.total_rows)
        for name, field in other.fields.items():
            if name in self.fields:
                self.fields[name].merge(field)
            else:
                copied = FieldQuantileState.from_bytes(field.to_bytes())
                copied._add_missing(self.total_rows)
                self.fields[name] = copied
        self.total_rows += other.total_rows

    def to_bytes(self) -> bytes:
        parts = [field.to_bytes() for field in self.fields.values()]
        header = dict(
            backend=self.backend,
            k=self.k,
            seed=self.seed,
            total_rows=self.total_rows,
            sizes=[len(part) for part in parts],
        )
        return _pack(self._magic, header, b"".join(parts))

    @classmethod
    def from_bytes(cls, data: bytes) -> "DatasetQuantileState":
        header, payload = _unpack(data, cls._magic, ("backend", "k", "seed", "total_rows", "sizes"))
        if header["backend"] not in ("builtin", "datasketches") or not isinstance(header["sizes"], list):
            raise ValueError("Invalid dataset header")
        obj = cls(k=header["k"], backend=header["backend"], seed=header["seed"])
        obj.total_rows = _integer(header["total_rows"], "total_rows")
        offset = 0
        for size in header["sizes"]:
            end = offset + _integer(size, "size", 1)
            if end > len(payload):
                raise ValueError("Truncated field")
            field = FieldQuantileState.from_bytes(payload[offset:end])
            if (
                field.k != obj.k
                or field.backend != obj.backend
                or field.sample_count != obj.total_rows
                or field.field_name in obj.fields
            ):
                raise ValueError("Invalid dataset field")
            obj.fields[field.field_name] = field
            offset = end
        if offset != len(payload):
            raise ValueError("Trailing dataset data")
        return obj

    def summarize(
        self, percentiles: Sequence[float] = DEFAULT_STREAMING_PERCENTILES, chunk_size: Optional[int] = None
    ) -> Dict[str, Any]:
        ranks = _ranks(percentiles)
        fields = {name: field.to_summary_dict(ranks) for name, field in self.fields.items()}
        return dict(
            total_rows=self.total_rows,
            backend=self.backend,
            k=self.k,
            seed=self.seed,
            chunk_size=chunk_size,
            percentiles=ranks,
            memory_scope=MEMORY_SCOPE_NOTE,
            fields=fields,
            serialized_bytes=len(self.to_bytes()),
            sketch_retained_items=sum(field.sketch.retained_items for field in self.fields.values()),
        )


def merge_states(states: Iterable[DatasetQuantileState], fan_in: int = 8) -> DatasetQuantileState:
    """Reduce a stream without mutating inputs, holding one partial group per tree level."""
    _integer(fan_in, "fan_in", 2)
    levels = []
    for state in states:
        depth = 0
        while True:
            if depth == len(levels):
                levels.append(None)
            if levels[depth] is None:
                partial = DatasetQuantileState(state.k, state.backend, state.seed)
                count = 0
            else:
                partial, count = levels[depth]
            partial.merge(state)
            if count + 1 < fan_in:
                levels[depth] = partial, count + 1
                break
            levels[depth] = None
            depth += 1
            state = partial
    result = None
    for group in levels:
        if group is not None:
            partial, _ = group
            if result is not None:
                partial.merge(result)
            result = partial
    return result if result is not None else DatasetQuantileState()


def iter_arrow_chunks(dataset, top_level_columns, chunk_size):
    """Read projected Hugging Face tables in logical order, or slice an Arrow batch stream."""
    _integer(chunk_size, "chunk_size", 1)
    if hasattr(dataset, "_indices") and hasattr(dataset, "data"):
        table = dataset.data.table
        if top_level_columns is not None:
            table = table.select(top_level_columns)
        if dataset._indices is None:
            yield from _record_batches(table, chunk_size)
        else:
            indices = dataset._indices.column(0)
            for start in range(0, len(indices), chunk_size):
                chunk = indices.slice(start, chunk_size)
                if table.num_columns:
                    yield from _record_batches(table.take(chunk), chunk_size)
                else:
                    # Taking from a zero-column Arrow table loses the row count.
                    yield pa.record_batch({"rows": pa.nulls(len(chunk))}).select([])
        return
    if isinstance(dataset, (pa.RecordBatch, pa.Table)):
        dataset = (dataset,)
    for batch in dataset:
        if top_level_columns is not None:
            batch = batch.select(top_level_columns)
        yield from _record_batches(batch, chunk_size)


class StreamingQuantileAnalysis:
    """Summarize numeric fields without materializing dataset-sized Python columns."""

    def __init__(
        self,
        dataset,
        output_path: Optional[str] = None,
        k: int = DEFAULT_STREAMING_QUANTILE_K,
        backend: str = "auto",
        chunk_size: int = DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE,
        fields: Optional[Sequence[str]] = None,
        seed: Optional[int] = 42,
    ):
        self.dataset = dataset
        self.output_path = output_path
        self.k = _integer(k, "k", 8)
        self.backend = resolve_kll_backend(backend)
        self.chunk_size = _integer(chunk_size, "chunk_size", 1)
        self.fields = _field_specs(fields)
        self.seed = _seed(seed)
        self.state = DatasetQuantileState(self.k, self.backend, self.seed)

    def analyze(self, percentiles: Optional[Sequence[float]] = None, skip_export: bool = False) -> Dict[str, Any]:
        ranks = DEFAULT_STREAMING_PERCENTILES if percentiles is None else _ranks(percentiles)
        columns = None
        if hasattr(self.dataset, "_indices") and hasattr(self.dataset, "data"):
            schema = self.dataset.data.table.schema
            selected = _select_columns(schema, self.fields)
            columns = list(
                dict.fromkeys(col for col, _, _ in selected if col not in ("text", "images", "audios", "videos"))
            )
            columns.extend(column.name for column in schema if _json_section_needed(column, self.fields))
        self.state = DatasetQuantileState(self.k, self.backend, self.seed)
        for batch in iter_arrow_chunks(self.dataset, columns, self.chunk_size):
            self.state.update_arrow_batch(batch, self.fields)
        summary = self.state.summarize(ranks, self.chunk_size)
        if not skip_export and self.output_path:
            self._export(summary)
        return summary

    def _export(self, summary):
        os.makedirs(self.output_path, exist_ok=True)
        base = os.path.join(self.output_path, "streaming_quantiles_summary")
        with open(base + ".json", "w", encoding="utf-8") as stream:
            json.dump(summary, stream, allow_nan=False, indent=2)
        with open(base + ".csv", "w", encoding="utf-8", newline="") as stream:
            rows = []
            for field in summary["fields"].values():
                row = field.copy()
                for q, value in row.pop("quantiles").items():
                    row[f"p{100 * float(q):g}"] = value
                rows.append(row)
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["field_name"])
            writer.writeheader()
            writer.writerows(rows)
