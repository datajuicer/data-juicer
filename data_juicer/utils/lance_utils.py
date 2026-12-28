"""Native Lance I/O. Importing this module never installs or imports pylance."""

import inspect
import os
from typing import Any, Dict, Iterator, List, Sequence, Tuple, Union
from urllib.parse import urlparse
from urllib.request import url2pathname

import numpy as np
import pyarrow as pa

from data_juicer.utils.lazy_loader import LazyLoader

_LANCE_LOADER = LazyLoader("lance", package_name="pylance", auto_install=False)
LANCE_SUFFIX = ".lance"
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


def is_lance_path(path: Union[str, os.PathLike]) -> bool:
    """Check the Lance suffix without requiring the dataset to exist."""
    return normalize_lance_path(path).lower().endswith(LANCE_SUFFIX)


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


def open_lance_dataset(path, version=None, storage_options=None):
    path = validate_lance_input(path)
    options = validate_lance_read_options(dict(version=version, storage_options=storage_options))
    opener = load_lance_module().dataset
    return opener(path, **_supported_options(opener, options))


def iter_lance_batches(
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
) -> Tuple[pa.Schema, Iterator[pa.RecordBatch]]:
    """Return the projected schema and lazy Arrow batches, including for an empty scan.

    batch_size requests rows per Lance batch, not a byte limit. Native readers
    may prefetch data. Consumers can process each batch without retaining the scan.
    """
    options = validate_lance_read_options(
        dict(columns=columns, filter=filter, limit=limit, offset=offset, batch_size=batch_size, **extra)
    )
    ds = open_lance_dataset(path, version, storage_options)
    options = _supported_options(ds.to_batches, options)
    # Both supported pylance versions return a generator without a schema.
    schema = ds.scanner(**options).projected_schema
    return schema, ds.to_batches(**options)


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


def _has_nonzero_offset(array: pa.Array) -> bool:
    if array.offset:
        return True
    if isinstance(array, pa.StructArray):
        return any(_has_nonzero_offset(array.field(i)) for i in range(array.type.num_fields))
    if isinstance(array, (pa.ListArray, pa.LargeListArray, pa.FixedSizeListArray, pa.MapArray)):
        return _has_nonzero_offset(array.values)
    return False


def zero_offset_batch(rb: pa.RecordBatch) -> pa.RecordBatch:
    """Copy only sliced columns, since Lance can panic on nonzero nested offsets."""
    columns = rb.columns
    sliced = [i for i, col in enumerate(columns) if _has_nonzero_offset(col)]
    if not sliced:
        return rb
    rows = pa.array(np.arange(rb.num_rows, dtype=np.int64))
    for i in sliced:
        columns[i] = columns[i].take(rows)
    return pa.RecordBatch.from_arrays(columns, schema=rb.schema)


def dataset_to_record_batch_reader(dataset, batch_size: int = 65536) -> Tuple[pa.RecordBatchReader, pa.Schema]:
    """Stream physical Arrow buffers or gather logical HF rows one window at a time."""
    _check_int("batch_size", batch_size)
    table = dataset.data.table
    indices = getattr(dataset, "_indices", None)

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


def build_lance_s3_storage_options(s3_config, storage_options=None):
    """Resolve AWS defaults without overriding explicit native Lance options."""
    from data_juicer.utils.s3_utils import get_aws_credentials

    if storage_options is not None and not isinstance(storage_options, dict):
        raise ValueError("Lance storage_options must be a dict")
    keys = ("aws_access_key_id", "aws_secret_access_key", "aws_session_token", "aws_region")
    defaults = dict(zip(keys, get_aws_credentials(s3_config)))
    defaults["aws_endpoint"] = s3_config.get("endpoint_url")
    return {**{k: v for k, v in defaults.items() if v}, **(storage_options or {})}
