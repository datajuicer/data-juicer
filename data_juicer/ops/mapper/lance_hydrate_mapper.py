"""Fetch projected Lance columns after filtering or reordering rows."""

import os
from typing import Any, Dict, List, Optional

import pyarrow as pa

from data_juicer.utils.lance_utils import (
    DEFAULT_LANCE_ROW_ID_COLUMN,
    cache_lance_batches,
    dataset_to_record_batch_reader,
    find_string_list_media_columns,
    lance_paths_equal,
    normalize_media_path_array,
    open_lance_dataset,
    projected_lance_schema,
    resolve_lance_media_anchor,
    take_lance_rows_by_id,
    validate_lance_hydrate_columns,
    validate_lance_input,
    validate_lance_read_options,
)

from ..base_op import OPERATORS, Mapper

OP_NAME = "lance_hydrate_mapper"


@OPERATORS.register_module(OP_NAME)
class LanceHydrateMapper(Mapper):
    """Fetch additional Lance columns for surviving rows by row ID.

    Load lightweight columns with keep_row_id=True, then run this mapper after
    filtering. If the known _lance_source path differs from dataset_path, the
    mapper raises ValueError before opening the target dataset. Pass the original
    version explicitly if intermediate operations may discard source metadata.
    Without source metadata or an explicit version the mapper reads the latest
    snapshot. Only the default executor is supported.
    """

    _supported_exec_modes = ("default",)
    _accelerator = "cpu"

    def __init__(
        self,
        dataset_path: str = "",
        columns: List[str] = None,
        version: Optional[int] = None,
        storage_options: Optional[Dict[str, Any]] = None,
        row_id_column: str = DEFAULT_LANCE_ROW_ID_COLUMN,
        batch_size: int = 256,
        drop_row_id: bool = True,
        overwrite_existing: bool = False,
        media_path_anchor: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """
        :param dataset_path: Lance directory or object store URI from the original scan.
        :param columns: Unique source columns to fetch, in append order.
        :param version: Snapshot version to read, overriding inherited metadata.
        :param storage_options: Optional Lance storage configuration.
        :param row_id_column: Input column containing Lance row IDs.
        :param batch_size: Maximum logical rows per hydration batch.
        :param drop_row_id: Remove the ID column after hydration. Disable for another stage.
        :param overwrite_existing: Replace existing columns in place.
        :param media_path_anchor: Optional local root for relative media paths.
        :param args: Extra positional arguments for Mapper.
        :param kwargs: Extra keyword arguments for Mapper.
        """
        # jsonargparse collects defaults before reading the recipe's process list.
        self.dataset_path = validate_lance_input(dataset_path)
        self.columns = validate_lance_hydrate_columns(columns)
        options = validate_lance_read_options(
            dict(version=version, storage_options=storage_options, row_id_column=row_id_column, batch_size=batch_size)
        )
        if row_id_column is None or options["row_id_column"] in self.columns:
            raise ValueError("Lance row_id_column must be a non-empty string outside columns")
        if batch_size is None:
            raise ValueError("Lance batch_size must be an integer >= 1")
        if not isinstance(drop_row_id, bool) or not isinstance(overwrite_existing, bool):
            raise ValueError("drop_row_id and overwrite_existing must be bool")
        if media_path_anchor is not None and (not isinstance(media_path_anchor, str) or not media_path_anchor.strip()):
            raise ValueError("media_path_anchor must be a non-empty string")
        super().__init__(*args, batch_size=batch_size, **kwargs)
        self.version = version
        self.storage_options = storage_options
        self.row_id_column = options["row_id_column"]
        self.drop_row_id = drop_row_id
        self.overwrite_existing = overwrite_existing
        self.media_path_anchor = media_path_anchor

    def _validate_source_path(self, source):
        path = source.get("dataset_path") if isinstance(source, dict) else None
        if path is None:
            return
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError("Lance _lance_source dataset_path must be a string or path-like object")
        if not os.fspath(path).strip():
            return
        message = f"Lance source path mismatch: _lance_source '{path}' does not match target '{self.dataset_path}'"
        try:
            matches = lance_paths_equal(path, self.dataset_path)
        except ValueError as exc:
            raise ValueError(message) from exc
        if not matches:
            raise ValueError(message)

    def _effective_version(self, source):
        if self.version is not None or not isinstance(source, dict):
            return self.version
        version = source.get("version")
        path = source.get("dataset_path")
        if (
            type(version) is int
            and path is not None
            and os.fspath(path).strip()
            and lance_paths_equal(path, self.dataset_path)
        ):
            return version
        return None

    def _hydration_windows(self, reader):
        """Group lightweight Arrow runs so row IDs are deduplicated across chunk boundaries."""
        parts = []
        remaining = self.batch_size
        for chunk in reader:
            offset = 0
            while offset < chunk.num_rows:
                size = min(remaining, chunk.num_rows - offset)
                parts.append(chunk.slice(offset, size))
                offset += size
                remaining -= size
                if not remaining:
                    yield parts
                    parts = []
                    remaining = self.batch_size
        if parts:
            yield parts

    def _hydrate_batches(self, dataset, ds, schema, media_columns, anchor):
        reader, _ = dataset_to_record_batch_reader(dataset, batch_size=self.batch_size)
        for parts in self._hydration_windows(reader):
            # Binary offset limits can leave multiple chunks in either the input or the fetched columns.
            batches = parts if len(parts) == 1 else pa.Table.from_batches(parts).combine_chunks().to_batches()
            for batch in batches:
                if not batch.num_rows:
                    continue
                hydrated = take_lance_rows_by_id(ds, batch.column(self.row_id_column), columns=self.columns)
                arrays = {name: hydrated.column(name) for name in self.columns}
                for index in media_columns:
                    name = self.columns[index]
                    col = arrays[name]
                    arrays[name] = pa.chunked_array(
                        [normalize_media_path_array(chunk, anchor) for chunk in col.chunks], type=col.type
                    )
                    del col
                out_table = pa.Table.from_arrays(
                    [arrays[name] if name in arrays else batch.column(name) for name in schema.names], schema=schema
                )
                yield from out_table.combine_chunks().to_batches()
                del out_table, arrays, hydrated, batch
            del batches, parts

    def run(self, dataset, *, exporter=None, tracer=None):
        source = getattr(dataset, "_lance_source", None)
        self._validate_source_path(source)
        # Keep OP.run's dataset wrapping and optional index, bypass Mapper.run's Python map.
        dataset = super(Mapper, self).run(dataset)
        if self.row_id_column not in dataset.column_names:
            raise ValueError(f"Missing Lance row_id_column '{self.row_id_column}'. Load with keep_row_id=True.")
        conflicts = [name for name in self.columns if name in dataset.column_names]
        if conflicts and not self.overwrite_existing:
            raise ValueError(f"Columns already exist: {conflicts}. Set overwrite_existing=True to replace them.")

        ds = open_lance_dataset(
            self.dataset_path, version=self._effective_version(source), storage_options=self.storage_options
        )
        resolved_version = int(ds.version)
        hydrated = projected_lance_schema(ds, self.columns)
        fields = {field.name: field for field in dataset.data.schema}
        if self.drop_row_id:
            del fields[self.row_id_column]
        fields.update({field.name: field for field in hydrated})
        schema = pa.schema(fields.values())
        anchor = resolve_lance_media_anchor(self.dataset_path, self.media_path_anchor)
        media_columns = []
        if anchor:
            media_columns = find_string_list_media_columns(hydrated, (self.image_key, self.audio_key, self.video_key))

        batches = self._hydrate_batches(dataset, ds, schema, media_columns, anchor) if len(dataset) else ()
        result = cache_lance_batches(schema, batches, prefix="lance-hydrate")
        if not self.drop_row_id:
            result._lance_source = {
                "dataset_path": self.dataset_path,
                "version": resolved_version,
                "row_id_column": self.row_id_column,
            }
        return result

    def process_single(self, sample, *args, **kwargs):
        raise NotImplementedError("lance_hydrate_mapper operates at the dataset Arrow level; invoke via run(dataset).")

    def process_batched(self, samples, *args, **kwargs):
        raise NotImplementedError("lance_hydrate_mapper operates at the dataset Arrow level; invoke via run(dataset).")
