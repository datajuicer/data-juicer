from typing import Optional

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import DatasetDict, Features, Value, load_dataset
from datasets.arrow_writer import SchemaInferenceError
from datasets.exceptions import DatasetGenerationError
from datasets.info import DatasetInfo
from datasets.table import InMemoryTable

from data_juicer.core.data import NestedDataset
from data_juicer.utils.constant import Fields

from .formatter import FORMATTERS, LocalFormatter

_EMPTY_PARQUET_ERROR_MARKERS = (
    "BatchSize must be greater than 0",
    "Please pass `features` or at least one example when writing data",
    "original_shard_lengths[original_shard_id]",
)


def _is_empty_parquet_error(exc: BaseException) -> bool:
    """Return True if an HF Parquet load error is triggered by valid zero-row shards."""
    if isinstance(exc, ValueError) and "corresponds to no data" in str(exc):
        return True
    if not isinstance(exc, DatasetGenerationError):
        return False
    cur, seen = exc, set()
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        text = str(cur)
        if isinstance(cur, (SchemaInferenceError, IndexError)) or any(m in text for m in _EMPTY_PARQUET_ERROR_MARKERS):
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _unify_schemas(schemas: list[pa.Schema], columns: Optional[list[str]] = None) -> pa.Schema:
    projected = []
    for schema in schemas:
        if columns is not None:
            missing = [col for col in columns if col not in schema.names]
            if missing:
                raise ValueError(f"Requested column(s) {missing} not found in Parquet schema {schema.names}.")
            schema = pa.schema([schema.field(col) for col in columns], metadata=schema.metadata)
        projected.append(schema)
    if len(projected) == 1:
        return projected[0]
    hf_meta = next((s.metadata for s in projected if s.metadata and b"huggingface" in s.metadata), None)
    try:
        unified = pa.unify_schemas([s.remove_metadata() for s in projected], promote_options="permissive")
    except (pa.ArrowTypeError, pa.ArrowInvalid) as exc:
        raise ValueError(f"Cannot unify Parquet shard schemas: {exc}") from exc
    return unified.with_metadata(hf_meta) if hf_meta else unified


def _load_local_parquet_with_empty_support(data_files_map: dict, exc: Exception, **load_kwargs) -> DatasetDict:
    """Inspect local Parquet footers to handle valid zero-row shards while rejecting invalid files."""
    if (
        load_kwargs.get("on_bad_files", "error") != "error"
        or load_kwargs.get("streaming")
        or any(load_kwargs.get(k) is not None for k in ("storage_options", "filesystem", "fragment_scan_options"))
    ):
        raise exc

    columns, explicit_features = load_kwargs.get("columns"), load_kwargs.get("features")
    if columns is not None and explicit_features is not None and set(columns) != set(explicit_features):
        raise ValueError(f"columns and features must contain the same columns, got {columns} and {explicit_features}.")

    non_empty, empty = [], []
    for split, paths in data_files_map.items():
        for path in paths:
            try:
                with pq.ParquetFile(path) as pf:
                    num_rows, schema = pf.metadata.num_rows, pf.schema_arrow
            except (OSError, pa.ArrowException) as err:
                raise pa.ArrowInvalid(f"Invalid or corrupted Parquet file {path!r}: {err}") from err
            (non_empty if num_rows > 0 else empty).append((split, path, schema))

    if not empty:
        raise exc

    if not non_empty:
        if explicit_features is not None:
            for _, _, schema in empty:
                _unify_schemas([explicit_features.arrow_schema, schema], columns=columns)
            features = (
                Features({c: explicit_features[c] for c in columns}) if columns is not None else explicit_features
            )
        else:
            features = Features.from_arrow_schema(_unify_schemas([s for _, _, s in empty], columns=columns))
        empty_ds = NestedDataset(
            InMemoryTable(features.arrow_schema.empty_table()), info=DatasetInfo(features=features)
        )
        return DatasetDict({split: empty_ds for split in data_files_map})

    ref_schema = explicit_features.arrow_schema if explicit_features is not None else non_empty[0][2]
    for _, _, empty_schema in empty:
        _unify_schemas([ref_schema, empty_schema], columns=columns)

    filtered_map: dict[str, list[str]] = {}
    for split, path, _ in non_empty:
        filtered_map.setdefault(split, []).append(path)
    return load_dataset("parquet", data_files=filtered_map, **load_kwargs)


@FORMATTERS.register_module()
class ParquetFormatter(LocalFormatter):
    """
    The class is used to load and format parquet-type files.

    Default suffixes is `['.parquet']`. Valid zero-row Parquet shards (standalone
    or mixed with non-empty shards) preserve schema and types; corrupted or
    zero-byte files fail explicitly.
    """

    SUFFIXES = [".parquet"]

    def __init__(self, dataset_path, suffixes=None, **kwargs):
        """
        Initialization method.

        :param dataset_path: a dataset file or a dataset directory
        :param suffixes: files with specified suffixes to be processed
        :param kwargs: extra args
        """
        super().__init__(
            dataset_path=dataset_path,
            suffixes=suffixes if suffixes else self.SUFFIXES,
            type="parquet",
            **kwargs,
        )
        self.data_files = {ext: sorted(paths) for ext, paths in self.data_files.items()}

    def _load_files(self, data_files, num_proc):
        try:
            return super()._load_files(data_files, num_proc)
        except (ValueError, DatasetGenerationError) as exc:
            if not _is_empty_parquet_error(exc):
                raise
            datasets = _load_local_parquet_with_empty_support(data_files, exc, num_proc=num_proc, **self.kwargs)
        if self.add_suffix:
            for key, ds in datasets.items():
                if len(ds) == 0 and Fields.suffix not in ds.features:
                    datasets[key] = ds.add_column(Fields.suffix, [], feature=Value("string"))
        return datasets
