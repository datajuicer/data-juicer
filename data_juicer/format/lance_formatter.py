"""Read one native Lance dataset root as a standalone Data-Juicer dataset."""

import os
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset, config
from datasets.table import InMemoryTable, MemoryMappedTable
from jsonargparse import Namespace

from data_juicer.format.formatter import FORMATTERS, BaseFormatter
from data_juicer.utils.constant import Fields
from data_juicer.utils.file_utils import is_absolute_path
from data_juicer.utils.lance_utils import (
    LANCE_SUFFIX,
    iter_lance_batches,
    local_lance_path,
    matches_lance_suffix_filter,
    normalize_lance_path,
    take_lance_rows,
    validate_lance_read_options,
)

if TYPE_CHECKING:
    from data_juicer.core.data import NestedDataset


def _media_columns(cfg, schema, path):
    """Resolve the local anchor and string-list columns without modifying the caller."""
    if isinstance(cfg, dict):
        cfg = Namespace(**cfg)
    anchor = local_lance_path(path)
    if anchor is None:
        return None, []
    if getattr(cfg, "dataset_path", None):
        anchor = local_lance_path(cfg.dataset_path)
    if not anchor or not os.path.exists(anchor):
        return None, []
    anchor = os.path.abspath(anchor)
    if not os.path.isdir(anchor):
        anchor = os.path.dirname(anchor)

    columns = []
    for option, default in (("image_key", "images"), ("audio_key", "audios"), ("video_key", "videos")):
        key = getattr(cfg, option, default)
        if key in schema.names:
            dtype = schema.field(key).type
            is_list = pa.types.is_list(dtype) or pa.types.is_large_list(dtype)
            if is_list and (pa.types.is_string(dtype.value_type) or pa.types.is_large_string(dtype.value_type)):
                columns.append(schema.get_field_index(key))
    return anchor, columns


def _format_batch(batch, schema, text_keys, anchor, media_columns):
    valid = None
    for key in text_keys:
        column = batch.column(key)
        if column.null_count:
            mask = pc.is_valid(column)
            valid = mask if valid is None else pc.and_(valid, mask)
    if valid is not None:
        batch = batch.filter(valid)

    # Rebuild from arrays for PyArrow 14, where RecordBatch lacks set_column.
    arrays = batch.columns
    if len(arrays) < len(schema):
        arrays.append(pa.repeat(pa.scalar(LANCE_SUFFIX), batch.num_rows))
    for index in media_columns:
        paths = arrays[index]
        rows = paths.to_pylist()
        for row in rows:
            if not row:
                continue
            for i, path in enumerate(row):
                if path and "://" not in path and not is_absolute_path(path):
                    row[i] = os.path.join(anchor, path)
        arrays[index] = pa.array(rows, type=paths.type)
    return pa.RecordBatch.from_arrays(arrays, schema=schema)


@FORMATTERS.register_module()
class LanceFormatter(BaseFormatter):
    """Load a dataset from a Lance dataset directory or URI.

    Scans stream into a unique Arrow file under HF_DATASETS_CACHE/lance_cache
    and reopen it as a memory-mapped dataset. Keep this file while using the
    dataset or its workers. Empty results retain only the schema in memory.
    batch_size requests rows per scan batch. Memory use depends on row size,
    native read-ahead and the current batch, not a fixed byte budget.
    """

    SUFFIXES = []

    def __init__(
        self,
        dataset_path: str,
        text_keys: Union[str, List[str], None] = None,
        suffixes: Union[str, List[str], None] = None,
        add_suffix: bool = False,
        columns: Optional[List[str]] = None,
        filter: Optional[str] = None,
        version: Optional[int] = None,
        storage_options: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
        offset: Optional[int] = None,
        batch_size: Optional[int] = None,
        **kwargs,
    ):
        self.dataset_path = normalize_lance_path(dataset_path)
        self.text_keys = text_keys
        self.suffixes = suffixes
        self.add_suffix = add_suffix
        kwargs.pop("type", None)
        kwargs.pop("num_proc", None)
        self.options = validate_lance_read_options(
            dict(
                columns=columns,
                filter=filter,
                version=version,
                storage_options=storage_options,
                limit=limit,
                offset=offset,
                batch_size=batch_size,
                **kwargs,
            )
        )
        self.columns = self.options.get("columns")
        self.version = version
        self.storage_options = storage_options

    def load_dataset(self, num_proc: int = 1, global_cfg=None) -> "NestedDataset":
        from data_juicer.core.data import NestedDataset

        if not matches_lance_suffix_filter(self.suffixes):
            raise IOError("Unable to find files matching the suffix for Lance dataset")
        decrypt = (
            global_cfg.get("decrypt_after_reading")
            if isinstance(global_cfg, dict)
            else getattr(global_cfg, "decrypt_after_reading", False)
        )
        if decrypt:
            raise ValueError("Lance does not support decrypt_after_reading")
        schema, batches = iter_lance_batches(self.dataset_path, **self.options)
        if self.add_suffix and Fields.suffix not in schema.names:
            schema = schema.append(pa.field(Fields.suffix, pa.string()))

        keys = [self.text_keys] if isinstance(self.text_keys, str) else self.text_keys or []
        if self.columns is not None and keys == ["text"] and "text" not in schema.names:
            keys = []
        for key in keys:
            if key not in schema.names:
                raise ValueError(
                    f"There is no key [{key}] in dataset. You might set "
                    "wrong text_key in the config file for your dataset. Please check and retry!"
                )
        anchor, media_columns = None, []
        if keys or global_cfg is not None:
            anchor, media_columns = _media_columns(global_cfg, schema, self.dataset_path)

        cache_dir = Path(config.HF_DATASETS_CACHE) / "lance_cache"
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"lance-{uuid.uuid4().hex}.arrow"
        total_rows = 0
        try:
            with pa.OSFile(str(cache_path), "wb") as sink, pa.ipc.new_stream(sink, schema) as writer:
                for batch in batches:
                    batch = _format_batch(batch, schema, keys, anchor, media_columns)
                    if batch.num_rows:
                        writer.write_batch(batch)
                        total_rows += batch.num_rows
                    del batch
            if total_rows:
                return NestedDataset(Dataset(MemoryMappedTable.from_file(str(cache_path))))
        except BaseException:
            cache_path.unlink(missing_ok=True)
            raise
        cache_path.unlink()
        return NestedDataset(Dataset(InMemoryTable(schema.empty_table())))

    def take(self, indices: Sequence[int], columns: Optional[List[str]] = None) -> "NestedDataset":
        """Take physical positions in the selected snapshot, independent of scan filters."""
        from data_juicer.core.data import NestedDataset

        table = take_lance_rows(
            self.dataset_path,
            indices,
            columns=self.columns if columns is None else columns,
            version=self.version,
            storage_options=self.storage_options,
        )
        return NestedDataset(Dataset(InMemoryTable(table)))
