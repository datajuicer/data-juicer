"""Native Lance I/O. Importing this module never installs or imports pylance."""

import inspect
import os
import uuid
from numbers import Integral
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pyarrow as pa

from data_juicer.utils.lazy_loader import LazyLoader

_LANCE_LOADER = LazyLoader("lance", package_name="pylance", auto_install=False)
LANCE_SUFFIX = ".lance"
DEFAULT_LANCE_ROW_ID_COLUMN = "__dj__lance_row_id__"
_LANCE_INTERNAL_ROW_ID_COLUMN = "_rowid"
SUPPORTED_LANCE_SCHEMES = ("s3", "gs", "az", "abfs", "abfss", "file")
LANCE_READ_OPTION_KEYS = frozenset(
    {
        "columns",
        "filter",
        "version",
        "storage_options",
        "limit",
        "offset",
        "batch_size",
        "use_scalar_index",
        "scan_in_order",
        "keep_row_id",
        "row_id_column",
    }
)
LANCE_WRITE_OPTION_KEYS = frozenset(
    {"mode", "max_rows_per_file", "max_rows_per_group", "data_storage_version", "storage_options", "schema"}
)
LANCE_WRITE_MODES = frozenset({"create", "append", "overwrite"})


def load_lance_module():
    try:
        return _LANCE_LOADER._load()
    except ImportError as exc:
        if exc.name != "lance":
            raise
        raise ImportError(
            "Native Lance I/O requires the optional `pylance` package. "
            "Install it with `pip install pylance` or `uv pip install pylance`."
        ) from exc


def normalize_lance_path(path: Union[str, os.PathLike]) -> str:
    path = os.fspath(path)
    stripped = path.rstrip("/\\")
    if not stripped or stripped.endswith(":"):
        return path
    return stripped


def is_remote_lance_uri(path: Union[str, os.PathLike]) -> bool:
    path = os.fspath(path)
    scheme = urlparse(path).scheme if "://" in path else ""
    return scheme != "file" and scheme in SUPPORTED_LANCE_SCHEMES


def local_lance_path(path):
    """Return a local filesystem path for validation, or None for object stores."""
    path = normalize_lance_path(path)
    if not path.strip():
        raise ValueError("Lance path must not be empty")
    if "://" not in path:
        return path
    uri = urlparse(path)
    if is_remote_lance_uri(path):
        if not uri.netloc:
            raise ValueError("Lance object storage URI requires a bucket or container")
        return None
    if uri.scheme == "file" and uri.netloc.lower() in ("", "localhost") and uri.path:
        return url2pathname(uri.path)
    raise ValueError(f"Unsupported Lance URI scheme or authority. Supported schemes: {SUPPORTED_LANCE_SCHEMES}")


def _canonical_lance_path(path: Union[str, os.PathLike]) -> Tuple[str, str]:
    path = normalize_lance_path(os.fsdecode(path))
    local = local_lance_path(path)
    if local is not None:
        return "file", os.path.realpath(local)
    uri = urlparse(path)
    return f"{uri.scheme.lower()}://{uri.netloc.lower()}", uri.path.rstrip("/")


def lance_paths_equal(left: Union[str, os.PathLike], right: Union[str, os.PathLike]) -> bool:
    """Compare Lance roots without opening a dataset or contacting an object store."""
    left_root, left_path = _canonical_lance_path(left)
    right_root, right_path = _canonical_lance_path(right)
    if left_root != right_root:
        return False
    if left_root != "file":
        return left_path == right_path
    try:
        return os.path.samefile(left_path, right_path)
    except OSError:
        # A missing path cannot be compared by file identity.
        return os.path.normcase(left_path) == os.path.normcase(right_path)


def is_lance_dataset_path(path: Union[str, os.PathLike]) -> bool:
    """Identify a dataset root without walking fragments or contacting a remote store."""
    path = normalize_lance_path(path)
    try:
        local = local_lance_path(path)
    except ValueError:
        return False
    if local is None:
        return path.lower().endswith(LANCE_SUFFIX)
    return os.path.isdir(local) and (
        local.lower().endswith(LANCE_SUFFIX)
        or all(os.path.isdir(os.path.join(local, name)) for name in ("_versions", "data"))
    )


def matches_lance_suffix_filter(suffixes: Union[str, List[str], None]) -> bool:
    if not suffixes:
        return True
    if isinstance(suffixes, str):
        suffixes = [suffixes]
    return any(s.lower() in (LANCE_SUFFIX, LANCE_SUFFIX[1:]) for s in suffixes)


def _options(options, allowed):
    unknown = options.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown Lance options {sorted(unknown)}. Allowed options: {sorted(allowed)}")
    return {key: value for key, value in options.items() if value is not None}


def _check_int(key, value, minimum=1):
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"Lance {key} must be an integer >= {minimum}")


def validate_lance_read_options(options: Dict[str, Any]) -> Dict[str, Any]:
    result = _options(options, LANCE_READ_OPTION_KEYS)
    if "keep_row_id" in options and not isinstance(options["keep_row_id"], bool):
        raise ValueError("Lance keep_row_id must be a bool")
    if "row_id_column" in result:
        name = result["row_id_column"]
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Lance row_id_column must be a non-empty string")
        result["row_id_column"] = name.strip()
    if "columns" in result:
        columns = result["columns"]
        if (
            isinstance(columns, (str, bytes))
            or not isinstance(columns, Sequence)
            or not all(isinstance(name, str) and name.strip() for name in columns)
        ):
            raise ValueError("Lance columns must be a sequence of non-empty strings")
        result["columns"] = list(columns)
    for key in ("version", "batch_size", "offset", "limit"):
        if key in result:
            _check_int(key, result[key], 0 if key in ("offset", "limit") else 1)
    for key, cls in (("storage_options", dict), ("filter", str), ("scan_in_order", bool), ("use_scalar_index", bool)):
        if key in result and not isinstance(result[key], cls):
            raise ValueError(f"Lance {key} must be a {cls.__name__}")
    return result


def validate_lance_write_options(options: Dict[str, Any]) -> Dict[str, Any]:
    result = _options(options, LANCE_WRITE_OPTION_KEYS)
    mode = options.get("mode", "overwrite")
    if not isinstance(mode, str) or mode not in LANCE_WRITE_MODES:
        raise ValueError(f"Lance mode must be one of {sorted(LANCE_WRITE_MODES)}")
    result["mode"] = mode
    for key in ("max_rows_per_file", "max_rows_per_group"):
        if key in result:
            _check_int(key, result[key])
    for key, cls in (("storage_options", dict), ("data_storage_version", str), ("schema", pa.Schema)):
        if key in result and not isinstance(result[key], cls):
            raise ValueError(f"Lance {key} must be a {cls.__name__}")
    return result


def _supported_options(method, options):
    # Never silently drop a filter, snapshot version or write mode on an older pylance.
    params = inspect.signature(method).parameters
    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        unsupported = options.keys() - params.keys()
        if unsupported:
            raise ValueError(f"Installed pylance does not support options {sorted(unsupported)}")
    return options


def validate_lance_input(path):
    """Validate a Lance root and return an absolute local path or object store URI."""
    path = normalize_lance_path(path)
    local = local_lance_path(path)
    if local is not None:
        if not os.path.exists(local):
            raise FileNotFoundError(local)
        if not os.path.isdir(local):
            raise ValueError("Expected a Lance dataset directory, got a regular file")
        return os.path.abspath(local)
    return path


def resolve_lance_media_anchor(path, configured_path=None) -> Optional[str]:
    """Resolve local media relative to the configured root or the Lance directory."""
    anchor = local_lance_path(path)
    if anchor is None:
        return None
    if configured_path:
        anchor = local_lance_path(configured_path)
    if not anchor or not os.path.exists(anchor):
        return None
    anchor = os.path.abspath(anchor)
    return anchor if os.path.isdir(anchor) else os.path.dirname(anchor)


def find_string_list_media_columns(schema, media_keys) -> List[int]:
    indices = []
    for index, field in enumerate(schema):
        dtype = field.type
        if field.name in media_keys and (pa.types.is_list(dtype) or pa.types.is_large_list(dtype)):
            if pa.types.is_string(dtype.value_type) or pa.types.is_large_string(dtype.value_type):
                indices.append(index)
    return indices


def normalize_media_path_array(array, anchor) -> pa.Array:
    from data_juicer.utils.file_utils import is_absolute_path

    rows = array.to_pylist()
    for row in rows:
        if not row:
            continue
        for i, path in enumerate(row):
            if path and "://" not in path and not is_absolute_path(path):
                row[i] = os.path.join(anchor, path)
    return pa.array(rows, type=array.type)


def open_lance_dataset(path, version=None, storage_options=None):
    path = validate_lance_input(path)
    options = validate_lance_read_options(dict(version=version, storage_options=storage_options))
    opener = load_lance_module().dataset
    options = _supported_options(opener, options)
    try:
        return opener(path, **options)
    except (OSError, ValueError) as exc:
        if version is None:
            raise
        raise ValueError(f"Lance dataset version {version} could not be opened for '{path}': {exc}") from exc


def open_lance_scan(
    path,
    *,
    columns=None,
    filter=None,
    version=None,
    storage_options=None,
    limit=None,
    offset=None,
    batch_size=None,
    keep_row_id=False,
    row_id_column=None,
    **extra,
) -> Tuple[int, pa.Schema, Iterator[pa.RecordBatch]]:
    """Return the projected schema and lazy Arrow batches, including for an empty scan.

    batch_size requests rows per Lance batch, not a byte limit. Native readers
    may prefetch data. Consumers can process each batch without retaining the scan.
    """
    options = validate_lance_read_options(
        dict(
            columns=columns,
            filter=filter,
            limit=limit,
            offset=offset,
            batch_size=batch_size,
            keep_row_id=keep_row_id,
            row_id_column=row_id_column,
            **extra,
        )
    )
    keep_row_id = options.pop("keep_row_id")
    row_id_column = options.pop("row_id_column", DEFAULT_LANCE_ROW_ID_COLUMN)
    ds = open_lance_dataset(path, version, storage_options)
    resolved_version = int(ds.version)
    if keep_row_id:
        options["with_row_id"] = True
        _supported_options(ds.scanner, options)
    _supported_options(ds.to_batches, options)
    # Both supported pylance versions return a generator without a schema.
    schema = ds.scanner(**options).projected_schema
    if not keep_row_id:
        return resolved_version, schema, ds.to_batches(**options)

    index = schema.get_field_index(_LANCE_INTERNAL_ROW_ID_COLUMN)
    if index < 0 or schema.field(index).type != pa.uint64():
        raise ValueError("Installed pylance did not provide a unique uint64 _rowid column")
    if row_id_column in schema.remove(index).names:
        raise ValueError(f"Lance row_id_column '{row_id_column}' collides with an existing column")
    schema = schema.set(index, schema.field(index).with_name(row_id_column))
    batches = (pa.RecordBatch.from_arrays(batch.columns, schema=schema) for batch in ds.to_batches(**options))
    return resolved_version, schema, batches


def iter_lance_batches(path, **options) -> Tuple[pa.Schema, Iterator[pa.RecordBatch]]:
    """Return the projected schema and lazy batches without the snapshot version."""
    _, schema, batches = open_lance_scan(path, **options)
    return schema, batches


def read_lance_table(
    path,
    *,
    columns=None,
    filter=None,
    version=None,
    storage_options=None,
    limit=None,
    offset=None,
    batch_size=None,
    **extra,
) -> pa.Table:
    """Materialize the entire projected scan in memory as one Arrow table.

    batch_size controls Lance scan rows per batch, not the size of the result.
    Use iter_lance_batches for incremental processing.
    """
    options = validate_lance_read_options(
        dict(columns=columns, filter=filter, limit=limit, offset=offset, batch_size=batch_size, **extra)
    )
    if options.get("keep_row_id"):
        schema, batches = iter_lance_batches(path, version=version, storage_options=storage_options, **options)
        return pa.Table.from_batches(batches, schema=schema)
    options.pop("keep_row_id", None)
    options.pop("row_id_column", None)
    ds = open_lance_dataset(path, version, storage_options)
    return ds.to_table(**_supported_options(ds.to_table, options))


def take_lance_rows(path, indices, *, columns=None, version=None, storage_options=None) -> pa.Table:
    """Read positional rows from one version, preserving order and repetitions."""
    if isinstance(indices, (str, bytes)) or not isinstance(indices, Sequence):
        raise ValueError("Lance indices must be a sequence of non-negative integers")
    for index in indices:
        _check_int("indices", index, 0)
    columns = validate_lance_read_options({"columns": columns}).get("columns")
    ds = open_lance_dataset(path, version, storage_options)
    if not indices:
        return ds.to_table(columns=columns, limit=0)
    return ds.take(list(indices), columns=columns)


def validate_lance_hydrate_columns(columns) -> List[str]:
    columns = validate_lance_read_options({"columns": columns}).get("columns")
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("Lance columns must be a non-empty sequence of unique column names")
    return columns


def lance_hydrate_schema(schema, columns) -> pa.Schema:
    missing = [name for name in columns if name not in schema.names]
    if missing:
        raise ValueError(f"Missing columns in Lance dataset: {missing}")
    return pa.schema([schema.field(name) for name in columns])


def projected_lance_schema(ds, columns) -> pa.Schema:
    """Validate source names and use the physical types returned by Lance scans and row takes."""
    schema = lance_hydrate_schema(ds.schema, columns)
    if not hasattr(ds, "scanner"):
        return schema
    # Native Blob v2 is a logical extension in ds.schema but projects to a descriptor struct.
    projected = ds.scanner(columns=list(columns)).projected_schema
    return lance_hydrate_schema(projected, columns)


def take_lance_rows_by_id(source, row_ids, *, columns, version=None, storage_options=None) -> pa.Table:
    """Fetch snapshot row IDs (not positional offsets) once each, then restore logical order."""
    columns = validate_lance_hydrate_columns(columns)
    if hasattr(source, "_take_rows") and hasattr(source, "schema"):
        ds = source
    else:
        ds = open_lance_dataset(source, version=version, storage_options=storage_options)
    schema = projected_lance_schema(ds, columns)
    if isinstance(row_ids, (pa.Array, pa.ChunkedArray)):
        if row_ids.null_count:
            raise ValueError("Lance row IDs must not contain nulls")
        row_ids = row_ids.to_pylist()
    if isinstance(row_ids, (str, bytes)) or not isinstance(row_ids, Sequence):
        raise ValueError("Lance row IDs must be a sequence of non-negative integers")
    if not row_ids:
        return schema.empty_table()

    positions = {}
    inverse = []
    for row_id in row_ids:
        if isinstance(row_id, bool) or not isinstance(row_id, Integral) or not 0 <= row_id < 2**64:
            raise ValueError("Lance row IDs must be non-null unsigned 64-bit integers")
        inverse.append(positions.setdefault(int(row_id), len(positions)))
    unique_ids = list(positions)
    # Lance take() expects positions. Only _take_rows handles fragment IDs and stable row IDs.
    try:
        taken = ds._take_rows(unique_ids, columns=columns)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"Lance row ID mismatch at version={ds.version}. Check for out-of-range IDs, compaction or GC: {exc}"
        ) from exc
    if taken.num_rows != len(unique_ids):
        raise ValueError(
            f"Lance row ID mismatch at version={ds.version}: expected {len(unique_ids)} rows, "
            f"got {taken.num_rows}. Check for deleted or missing row IDs."
        )
    if len(unique_ids) == len(row_ids):
        return taken
    return taken.take(pa.array(inverse, type=pa.int32()))


def cache_lance_batches(schema, batches, prefix="lance"):
    """Stream nonempty batches to a unique IPC file and reopen it as a memory map."""
    from datasets import Dataset, config
    from datasets.table import InMemoryTable, MemoryMappedTable

    from data_juicer.core.data import NestedDataset

    batches = (batch for batch in batches if batch.num_rows)
    first = next(batches, None)
    if first is None:
        return NestedDataset(Dataset(InMemoryTable(schema.empty_table())))

    cache_dir = Path(config.HF_DATASETS_CACHE) / "lance_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{prefix}-{uuid.uuid4().hex}.arrow"
    try:
        with pa.OSFile(str(cache_path), "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
            writer.write_batch(first)
            del first
            for batch in batches:
                writer.write_batch(batch)
                del batch
        return NestedDataset(Dataset(MemoryMappedTable.from_file(str(cache_path))))
    except BaseException:
        cache_path.unlink(missing_ok=True)
        raise


def dataset_to_record_batch_reader(dataset, batch_size: int = 65536) -> Tuple[pa.RecordBatchReader, pa.Schema]:
    """Stream physical Arrow buffers or gather logical HF rows one window at a time."""
    _check_int("batch_size", batch_size)
    table = dataset.data.table
    indices = getattr(dataset, "_indices", None)

    def zero_offset_batch(rb):
        # Pylance 15 can panic on sliced nested arrays. HF physical selections and
        # alignment of differently chunked columns can leave offsets even at row zero.
        columns = rb.columns
        if not any(col.offset for col in columns):
            return rb
        rows = pa.array(np.arange(rb.num_rows, dtype=np.int64))
        return pa.RecordBatch.from_arrays([col.take(rows) if col.offset else col for col in columns], schema=rb.schema)

    if indices is None:
        chunks = (zero_offset_batch(rb) for rb in table.to_batches(max_chunksize=batch_size))
        return pa.RecordBatchReader.from_batches(table.schema, chunks), table.schema

    def batches():
        positions = indices.column(0)
        if len(positions) == 0:
            return

        # Table.take can concatenate entire binary/string columns and overflow 32-bit offsets.
        # Align the column chunks without copying and gather only from each targeted batch.
        record_batches = table.to_batches()
        if not record_batches:
            return
        lengths = np.array([rb.num_rows for rb in record_batches], dtype=np.int64)
        ends = np.cumsum(lengths)
        starts = ends - lengths

        for start in range(0, len(positions), batch_size):
            idx = positions.slice(start, batch_size).to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
            chunk_ids = np.searchsorted(ends, idx, side="right")
            local_idx = idx - starts[chunk_ids]

            # Split only at batch changes so repeated and out-of-order selections keep their order.
            splits = np.flatnonzero(chunk_ids[1:] != chunk_ids[:-1]) + 1
            run_start = 0
            for run_end in np.append(splits, len(idx)):
                rb = record_batches[int(chunk_ids[run_start])]
                sub = local_idx[run_start:run_end]
                if sub[0] == 0 and sub[-1] == len(sub) - 1 and np.all(np.diff(sub) == 1):
                    yield zero_offset_batch(rb.slice(0, len(sub)))
                else:
                    sub_arr = pa.array(sub, type=pa.int64())
                    yield pa.RecordBatch.from_arrays([col.take(sub_arr) for col in rb.columns], schema=table.schema)
                run_start = run_end

    return pa.RecordBatchReader.from_batches(table.schema, batches()), table.schema


def write_lance_dataset(
    dataset,
    export_path,
    *,
    mode="overwrite",
    max_rows_per_file=None,
    max_rows_per_group=None,
    data_storage_version=None,
    storage_options=None,
    schema=None,
    batch_size=65536,
    **extra,
):
    """Commit one version without removing the target or materializing Python rows."""
    options = validate_lance_write_options(
        dict(
            mode=mode,
            max_rows_per_file=max_rows_per_file,
            max_rows_per_group=max_rows_per_group,
            data_storage_version=data_storage_version,
            storage_options=storage_options,
            schema=schema,
            **extra,
        )
    )
    path = normalize_lance_path(export_path)
    local = local_lance_path(path)
    reader, source_schema = dataset_to_record_batch_reader(dataset, batch_size)
    if not source_schema and not len(dataset):
        if not schema:
            raise ValueError("Cannot export an empty schema-less dataset to Lance.")
        reader = pa.RecordBatchReader.from_batches(schema, [])
    writer = load_lance_module().write_dataset
    options = _supported_options(writer, options)
    if local is not None:
        if os.path.isfile(local):
            raise ValueError("Lance export requires a directory target")
        os.makedirs(os.path.dirname(os.path.abspath(local)), exist_ok=True)
    return writer(reader, path, **options)
