"""Streaming Ray Data adapters for versioned Lance datasets."""

import json
import os
import time
from functools import partial

import pyarrow as pa
import ray.data
from ray.data.block import BlockMetadata
from ray.data.datasource import Datasink, Datasource, ReadTask

from data_juicer.utils.lance_utils import (
    _check_int,
    _supported_options,
    load_lance_module,
    local_lance_path,
    normalize_lance_path,
    open_lance_dataset,
    validate_lance_read_options,
    validate_lance_write_options,
    zero_offset_batch,
)


def _uri(path):
    if isinstance(path, (list, tuple)):
        if len(path) != 1:
            raise ValueError("Expected one Lance dataset root")
        path = path[0]
    local = local_lance_path(path)
    return os.path.abspath(local) if local is not None else normalize_lance_path(path)


def _try_open_lance_dataset(uri, storage_options):
    try:
        return open_lance_dataset(uri, storage_options=storage_options)
    except FileNotFoundError:
        return None
    except ValueError as exc:
        # Lance can report a missing manifest as a ValueError after staging fragments.
        if "Dataset at path" in str(exc) and "was not found" in str(exc):
            return None
        raise


def _scan(uri, version, storage_options, options, fragment_ids, schema):
    if fragment_ids == ():
        yield schema.empty_table()
        return

    # Retry failures during iteration as well as open. Replaying an unordered
    # stream after emitting rows could duplicate data, so let Ray fail that task.
    emitted = 0
    for attempt in range(5):
        try:
            ds = open_lance_dataset(uri, version, storage_options)
            scan = dict(options)
            if fragment_ids is not None:
                scan["fragments"] = [ds.get_fragment(i) for i in fragment_ids]
            skip = emitted
            for batch in ds.scanner(**scan).to_reader():
                if skip >= len(batch):
                    skip -= len(batch)
                    continue
                if skip:
                    batch = batch.slice(skip)
                    skip = 0
                emitted += len(batch)
                yield pa.Table.from_batches([batch])
            if not emitted:
                yield schema.empty_table()
            return
        except Exception as exc:
            if "LanceError(IO)" not in str(exc) or attempt == 4 or (emitted and not options.get("scan_in_order", True)):
                raise
            time.sleep(0.1 * 2**attempt)


class RayLanceDatasource(Datasource):
    """Plan fragment ranges against one snapshot, shipping only IDs to workers."""

    def __init__(self, uri, *, scanner_options=None, **options):
        super().__init__()
        if scanner_options is not None and not isinstance(scanner_options, dict):
            raise ValueError("Lance scanner_options must be a dict")
        scan = validate_lance_read_options(scanner_options or {})
        for key, value in validate_lance_read_options(options).items():
            if key in scan and scan[key] != value:
                raise ValueError(f"Conflicting Lance scanner option: {key}")
            scan[key] = value
        self.uri = _uri(uri)
        self.storage_options = scan.pop("storage_options", None)
        ds = open_lance_dataset(self.uri, scan.pop("version", None), self.storage_options)
        self.resolved_version = ds.version
        self.scanner_options = _supported_options(ds.scanner, scan)
        self.schema = ds.scanner(**scan).projected_schema
        self.global_scan = "offset" in scan or "limit" in scan
        fragments = () if self.global_scan else tuple(ds.get_fragments())
        self.fragment_ids = tuple(f.metadata.id for f in fragments)
        self.fragment_row_counts = (
            None
            if self.global_scan or self.scanner_options.get("filter") is not None
            else {f.metadata.id: f.count_rows() for f in fragments}
        )

    def estimate_inmemory_data_size(self):
        return None

    def get_read_tasks(self, parallelism, per_task_row_limit=None, data_context=None):
        # A fragment-local limit/offset would be applied once per partition.
        n = len(self.fragment_ids)
        count = max(1, min(n, parallelism))
        tasks = []
        for i in range(count):
            ids = None if self.global_scan else self.fragment_ids[i * n // count : (i + 1) * n // count]
            read = partial(
                _scan, self.uri, self.resolved_version, self.storage_options, self.scanner_options, ids, self.schema
            )
            if ids == ():
                num_rows = 0
            elif self.fragment_row_counts is not None:
                num_rows = sum(self.fragment_row_counts[fid] for fid in ids)
            else:
                num_rows = None
            metadata = BlockMetadata(num_rows=num_rows, size_bytes=None, input_files=[self.uri], exec_stats=None)
            tasks.append(ReadTask(read, metadata, schema=self.schema, per_task_row_limit=per_task_row_limit))
        return tasks


def read_lance_ray_dataset(
    paths,
    *,
    columns=None,
    filter=None,
    version=None,
    storage_options=None,
    scanner_options=None,
    batch_size=None,
    limit=None,
    offset=None,
    use_scalar_index=None,
    scan_in_order=None,
    parallelism=-1,
    override_num_blocks=None,
    concurrency=None,
    ray_remote_args=None,
    num_cpus=None,
    num_gpus=None,
    memory=None,
):
    source = RayLanceDatasource(
        paths,
        columns=columns,
        filter=filter,
        version=version,
        storage_options=storage_options,
        scanner_options=scanner_options,
        batch_size=batch_size,
        limit=limit,
        offset=offset,
        use_scalar_index=use_scalar_index,
        scan_in_order=scan_in_order,
    )
    if parallelism == -1 and override_num_blocks is None:
        override_num_blocks = max(1, len(source.fragment_ids))
    return ray.data.read_datasource(
        source,
        parallelism=parallelism,
        override_num_blocks=override_num_blocks,
        concurrency=concurrency,
        ray_remote_args=ray_remote_args,
        num_cpus=num_cpus,
        num_gpus=num_gpus,
        memory=memory,
    )


def validate_ray_lance_write_options(options):
    options = dict(options)
    ray_options = {}
    for name in ("min_rows_per_file", "concurrency", "ray_remote_args"):
        value = options.pop(name, None)
        if value is None:
            continue
        if name == "ray_remote_args":
            if not isinstance(value, dict):
                raise ValueError("Lance ray_remote_args must be a dict")
        else:
            _check_int(name, value)
        ray_options[name] = value
    return {**validate_lance_write_options(options), **ray_options}


class RayLanceDatasink(Datasink):
    """Workers stage immutable fragments. Only the driver publishes a manifest."""

    def __init__(self, uri, **kwargs):
        options = validate_ray_lance_write_options(kwargs)
        self.uri = _uri(uri)
        self.mode = options.pop("mode")
        self.schema = options.pop("schema", None)
        self.storage_options = options.get("storage_options")
        self.min_rows_per_file = options.pop("min_rows_per_file", None)
        self.fragment_options = options
        self.read_version = None
        self.committed_dataset = None

    @property
    def min_rows_per_write(self):
        return self.min_rows_per_file

    def on_write_start(self, schema=None, **kwargs):
        load_lance_module()
        local = local_lance_path(self.uri)
        if local is not None:
            if os.path.isfile(local):
                raise ValueError("Lance export requires a directory target")
            os.makedirs(os.path.dirname(local), exist_ok=True)
            if not os.path.exists(local) or not os.listdir(local):
                return
            if self.mode == "create":
                raise FileExistsError(self.uri)
        ds = _try_open_lance_dataset(self.uri, self.storage_options)
        if ds is None:
            return
        if self.mode == "create":
            raise FileExistsError(self.uri)
        self.read_version = ds.version
        if self.mode == "append":
            if self.schema is not None and not self.schema.equals(ds.schema):
                raise ValueError("Lance append schema differs from existing dataset")
            self.schema = ds.schema

    def write(self, blocks, ctx):
        lance = load_lance_module()
        tables = [b if isinstance(b, pa.Table) else pa.Table.from_pandas(b, preserve_index=False) for b in blocks]
        schemas = [t.schema for t in tables if t.num_columns]
        schema = self.schema or (pa.unify_schemas(schemas) if schemas else None)
        if not schema:
            return []
        encoded = schema.serialize().to_pybytes()
        if not any(len(t) for t in tables):
            return [(None, encoded)]

        def batches():
            for table in tables:
                if len(table):
                    if not table.schema.equals(schema):
                        table = table.cast(schema)
                    for batch in table.to_batches():
                        yield zero_offset_batch(batch)

        reader = pa.RecordBatchReader.from_batches(schema, batches())
        writer = lance.fragment.write_fragments
        mode = "append" if self.mode == "append" and self.read_version is not None else "overwrite"
        options = _supported_options(writer, dict(self.fragment_options, mode=mode))
        fragments = writer(reader, self.uri, **options)
        return [(json.dumps(f.to_json()).encode(), encoded) for f in fragments]

    def on_write_complete(self, write_result):
        lance = load_lance_module()
        fragments = []
        schemas = [self.schema] if self.schema else []
        for result in getattr(write_result, "write_returns", write_result):
            for fragment, schema in result:
                schemas.append(pa.ipc.read_schema(pa.BufferReader(schema)))
                if fragment is not None:
                    fragments.append(lance.fragment.FragmentMetadata.from_json(fragment.decode()))
        if not schemas:
            raise ValueError("Cannot export an empty schema-less dataset to Lance.")
        schema = pa.unify_schemas(schemas)
        if any(not s.equals(schema) for s in schemas):
            raise ValueError("Incompatible schemas across Lance fragments")
        self.committed_dataset = self._commit(lance, schema, fragments)

    def _commit(self, lance, schema, fragments):
        read_version = self.read_version
        if read_version is None:
            existing = _try_open_lance_dataset(self.uri, self.storage_options)
            if existing is None and self.mode != "overwrite":
                # Never let Lance rebase an initial overwrite onto a concurrent writer's v1.
                try:
                    return lance.LanceDataset.commit(
                        self.uri,
                        lance.LanceOperation.Overwrite(schema, fragments),
                        read_version=0,
                        max_retries=0,
                        storage_options=self.storage_options,
                    )
                except Exception as exc:
                    existing = _try_open_lance_dataset(self.uri, self.storage_options)
                    if existing is None:
                        raise
                    if self.mode == "create":
                        raise FileExistsError(self.uri) from exc
            if existing is not None:
                if self.mode == "create":
                    raise FileExistsError(self.uri)
                if self.mode == "append" and not schema.equals(existing.schema):
                    raise ValueError("Lance append schema differs from existing dataset")
                read_version = existing.version

        if self.mode == "append":
            op = lance.LanceOperation.Append(fragments)
        else:
            op = lance.LanceOperation.Overwrite(schema, fragments)
        return lance.LanceDataset.commit(self.uri, op, read_version=read_version, storage_options=self.storage_options)


def write_lance_ray_dataset(
    dataset,
    export_path,
    *,
    mode="overwrite",
    max_rows_per_file=None,
    max_rows_per_group=None,
    data_storage_version=None,
    storage_options=None,
    schema=None,
    min_rows_per_file=None,
    concurrency=None,
    ray_remote_args=None,
):
    options = validate_ray_lance_write_options(
        dict(
            mode=mode,
            max_rows_per_file=max_rows_per_file,
            max_rows_per_group=max_rows_per_group,
            data_storage_version=data_storage_version,
            storage_options=storage_options,
            schema=schema,
            min_rows_per_file=min_rows_per_file,
            concurrency=concurrency,
            ray_remote_args=ray_remote_args,
        )
    )
    load_lance_module()
    remote = options.pop("ray_remote_args", None)
    concurrency = options.pop("concurrency", None)
    sink = RayLanceDatasink(export_path, **options)
    dataset.write_datasink(sink, concurrency=concurrency, ray_remote_args=remote)
    return sink.committed_dataset
