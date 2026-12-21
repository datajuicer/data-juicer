"""Read one native Lance dataset root as a standalone Data-Juicer dataset."""

import os
from copy import copy
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

import pyarrow as pa
from datasets import Dataset
from datasets.table import InMemoryTable
from jsonargparse import Namespace

from data_juicer.format.formatter import FORMATTERS, BaseFormatter, unify_format
from data_juicer.utils.constant import Fields
from data_juicer.utils.lance_utils import (
    LANCE_SUFFIX,
    local_lance_path,
    matches_lance_suffix_filter,
    normalize_lance_path,
    read_lance_table,
    take_lance_rows,
    validate_lance_read_options,
)

if TYPE_CHECKING:
    from data_juicer.core.data import NestedDataset


def _media_config(cfg, schema, path):
    """Restrict relative-path conversion to lists of strings, never raw media."""
    cfg = Namespace(**cfg) if isinstance(cfg, dict) else copy(cfg)
    if cfg is None:
        cfg = Namespace()
    for option, default in (("image_key", "images"), ("audio_key", "audios"), ("video_key", "videos")):
        key = getattr(cfg, option, default)
        if key in schema.names:
            dtype = schema.field(key).type
            is_list = pa.types.is_list(dtype) or pa.types.is_large_list(dtype)
            if not is_list or not (pa.types.is_string(dtype.value_type) or pa.types.is_large_string(dtype.value_type)):
                setattr(cfg, option, None)
    local = local_lance_path(path)
    if local and not getattr(cfg, "dataset_path", None):
        cfg.dataset_path = os.path.abspath(local)
    return cfg


@FORMATTERS.register_module()
class LanceFormatter(BaseFormatter):
    """Scan a Lance root. Individual Lance fragments must never win suffix voting."""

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
        table = read_lance_table(self.dataset_path, **self.options)
        if self.add_suffix and Fields.suffix not in table.column_names:
            table = table.append_column(Fields.suffix, pa.repeat(pa.scalar(LANCE_SUFFIX), table.num_rows))
        ds = Dataset(InMemoryTable(table))
        keys = [self.text_keys] if isinstance(self.text_keys, str) else self.text_keys
        if self.columns is not None and keys == ["text"] and "text" not in table.column_names:
            keys = []
        if not keys and global_cfg is None:
            return NestedDataset(ds)
        cfg = _media_config(global_cfg, table.schema, self.dataset_path)
        return unify_format(ds, text_keys=keys or [], num_proc=num_proc, global_cfg=cfg)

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
