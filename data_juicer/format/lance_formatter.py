"""Read one native Lance dataset root as a standalone Data-Juicer dataset."""

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.table import InMemoryTable
from jsonargparse import Namespace

from data_juicer.format.formatter import FORMATTERS, BaseFormatter
from data_juicer.utils.constant import Fields
from data_juicer.utils.lance_utils import (
    DEFAULT_LANCE_ROW_ID_COLUMN,
    LANCE_SUFFIX,
    cache_lance_batches,
    find_string_list_media_columns,
    matches_lance_suffix_filter,
    normalize_lance_path,
    normalize_media_path_array,
    open_lance_scan,
    resolve_lance_media_anchor,
    take_lance_rows,
    validate_lance_read_options,
)

if TYPE_CHECKING:
    from data_juicer.core.data import NestedDataset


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
        arrays[index] = normalize_media_path_array(arrays[index], anchor)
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
        keep_row_id: bool = False,
        row_id_column: Optional[str] = None,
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
                keep_row_id=keep_row_id,
                row_id_column=row_id_column,
                **kwargs,
            )
        )
        self.columns = self.options.get("columns")
        self.version = version
        self.storage_options = storage_options
        self.keep_row_id = self.options["keep_row_id"]
        self.row_id_column = self.options.get("row_id_column", DEFAULT_LANCE_ROW_ID_COLUMN)
        self.resolved_version: Optional[int] = None

    @property
    def source_metadata(self):
        """Describe the scanned snapshot without copying storage credentials."""
        return {
            "dataset_path": self.dataset_path,
            "version": self.resolved_version,
            "row_id_column": self.row_id_column,
        }

    def load_dataset(self, num_proc: int = 1, global_cfg=None) -> "NestedDataset":
        if not matches_lance_suffix_filter(self.suffixes):
            raise IOError("Unable to find files matching the suffix for Lance dataset")
        decrypt = (
            global_cfg.get("decrypt_after_reading")
            if isinstance(global_cfg, dict)
            else getattr(global_cfg, "decrypt_after_reading", False)
        )
        if decrypt:
            raise ValueError("Lance does not support decrypt_after_reading")
        self.resolved_version, schema, batches = open_lance_scan(self.dataset_path, **self.options)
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
            if isinstance(global_cfg, dict):
                global_cfg = Namespace(**global_cfg)
            anchor = resolve_lance_media_anchor(self.dataset_path, getattr(global_cfg, "dataset_path", None))
            if anchor:
                media_keys = [
                    getattr(global_cfg, key, default)
                    for key, default in (("image_key", "images"), ("audio_key", "audios"), ("video_key", "videos"))
                ]
                media_columns = find_string_list_media_columns(schema, media_keys)

        formatted = (_format_batch(batch, schema, keys, anchor, media_columns) for batch in batches)
        dataset = cache_lance_batches(schema, formatted)
        if self.keep_row_id:
            dataset._lance_source = self.source_metadata
        return dataset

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
