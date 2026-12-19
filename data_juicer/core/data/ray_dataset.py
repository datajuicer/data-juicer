from __future__ import annotations

import os
import posixpath
from functools import partial
from typing import Any, Dict, List, Literal, Optional, Tuple, Union

import pyarrow
import ray
from jsonargparse import Namespace
from loguru import logger
from ray.data import ActorPoolStrategy, TaskPoolStrategy

from data_juicer.core.data import DJDataset
from data_juicer.core.data.schema import Schema
from data_juicer.core.tracer import should_trace_op
from data_juicer.ops import Deduplicator, Filter, Mapper, Pipeline
from data_juicer.ops.base_op import DEFAULT_BATCH_SIZE, TAGGING_OPS
from data_juicer.ops.grouper.key_value_grouper import KeyValueGrouper
from data_juicer.utils.constant import Fields
from data_juicer.utils.file_utils import is_remote_path
from data_juicer.utils.webdataset_utils import _custom_default_decoder


def _build_actor_pool_strategy(num_proc: Union[int, Tuple[int, int], List[int]]) -> ActorPoolStrategy:
    """Build a Ray ActorPool strategy for fixed or elastic concurrency."""
    if isinstance(num_proc, (tuple, list)):
        if len(num_proc) != 2:
            raise ValueError(f"Invalid ActorPool concurrency range: {num_proc}")
        min_size, max_size = num_proc
        return ActorPoolStrategy(min_size=min_size, max_size=max_size)
    return ActorPoolStrategy(size=num_proc)


def get_abs_path(path, dataset_dir):
    if is_remote_path(path):
        return path
    if is_remote_path(dataset_dir) and not os.path.isabs(path):
        return posixpath.join(dataset_dir, path)
    path = os.path.join(dataset_dir, path)
    full_path = os.path.abspath(path)
    if os.path.exists(full_path):
        return full_path
    else:
        return path


def convert_to_absolute_paths(samples: pyarrow.Table, dataset_dir, path_keys):
    for key in path_keys:
        col_idx = samples.schema.get_field_index(key)
        cols = samples.column(col_idx)

        def _process_paths():
            for col in cols:
                path = col.as_py()
                if isinstance(path, str):
                    yield get_abs_path(path, dataset_dir)
                elif isinstance(path, list):
                    yield [get_abs_path(p, dataset_dir) for p in path]
                else:
                    yield path

        samples = samples.set_column(col_idx, key, pyarrow.array(_process_paths()))
    return samples


# TODO: check path for nestdataset
def set_dataset_to_absolute_path(dataset, dataset_path, cfg):
    """
    Set all the path in input data to absolute path.
    Checks dataset_dir and project_dir for valid paths.
    """
    path_keys = []
    columns = dataset.columns()
    for key in [
        cfg.get("video_key", "videos"),
        cfg.get("image_key", "images"),
        cfg.get("audio_key", "audios"),
    ]:
        if key in columns:
            path_keys.append(key)
    if len(path_keys) > 0:
        if is_remote_path(dataset_path):
            scheme, remote_path = dataset_path.split("://", 1)
            dataset_dir = f"{scheme}://{posixpath.dirname(remote_path) or remote_path}"
        else:
            dataset_dir = os.path.dirname(dataset_path)
        logger.info(f"dataset_dir: {dataset_dir}")
        dataset = dataset.map_batches(
            partial(convert_to_absolute_paths, dataset_dir=dataset_dir, path_keys=path_keys),
            batch_format="pyarrow",
            zero_copy_batch=True,
            batch_size=DEFAULT_BATCH_SIZE,
        )
    return dataset


def preprocess_dataset(dataset: ray.data.Dataset, dataset_path, cfg) -> ray.data.Dataset:
    if dataset_path:
        dataset = set_dataset_to_absolute_path(dataset, dataset_path, cfg)
    return dataset


def filter_batch(batch, filter_func):
    mask = pyarrow.array(filter_func(batch.to_pydict()))
    return batch.filter(mask)


def _serialize_block_schema(batch):
    return {"schema": [batch.schema.serialize().to_pybytes()]}


class RayDataset(DJDataset):
    def __init__(
        self,
        dataset: ray.data.Dataset,
        dataset_path: str = None,
        cfg: Optional[Namespace] = None,
        auto_op_parallelism=True,
    ) -> None:
        self.data = preprocess_dataset(dataset, dataset_path, cfg)
        self._adaptive_batching = bool(cfg and cfg.get("elastic_juicer_adaptive_batching", False))
        self._stage_profile_cfg = cfg

        # if auto_op_parallelism is set in both args and cfg, cfg takes precedence
        if cfg and cfg.get("auto_op_parallelism") is not None:
            self._auto_proc = cfg.get("auto_op_parallelism")
        else:
            self._auto_proc = auto_op_parallelism

    def schema(self) -> Schema:
        """Get dataset schema.

        Returns:
            Schema: Dataset schema containing column names and types
        """
        if self.data is None:
            raise ValueError("Dataset is empty or not initialized")

        ray_schema = self.data.schema()
        if ray_schema is None:
            raise ValueError("Dataset is empty or not initialized")

        return Schema.from_ray_schema(ray_schema)

    def get(self, k: int) -> List[Dict[str, Any]]:
        """Get k rows from the dataset.

        Note:
            The requested rows are moved to the caller's machine. A ``k``
            larger than the dataset size returns all rows and may cause an
            OutOfMemory error on the caller.
        """
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")

        if k == 0:
            return []

        return list(self.data.take(k))

    def get_column(self, column: str, k: Optional[int] = None) -> List[Any]:
        """Get column values from Ray dataset.

        Args:
            column: Name of the column to retrieve
            k: Optional number of rows to return. If None, returns all rows

        Returns:
            List of values from the specified column

        Raises:
            KeyError: If column doesn't exist
            ValueError: If k is negative

        Note:
            The requested rows are moved to the caller's machine. A ``k``
            larger than the dataset size returns all rows, and ``k=None``
            returns every row; either may cause an OutOfMemory error on the
            caller for large datasets.
        """
        if self.data is None:
            raise KeyError(f"Column '{column}' not found in dataset")

        columns = self.data.columns()
        if columns is None or column not in columns:
            raise KeyError(f"Column '{column}' not found in dataset")

        if k is not None:
            if k < 0:
                raise ValueError(f"k must be non-negative, got {k}")
            if k == 0:
                return []
            return [row[column] for row in self.data.take(k)]

        return [row[column] for row in self.data.take_all()]

    def process(self, operators, *, exporter=None, checkpointer=None, tracer=None, stats_only=False) -> DJDataset:
        if operators is None:
            return self
        if not isinstance(operators, list):
            operators = [operators]

        from data_juicer.utils.process_utils import calculate_ray_np

        if self._auto_proc:
            calculate_ray_np(operators)

        # Cache columns once at start to avoid breaking pipeline with repeated columns() calls
        # Ray's columns() internally does limit(1) which forces execution and breaks streaming
        columns_result = self.data.columns()
        # Handle empty dataset: columns() returns None when the schema is unknown
        # (lazy/empty datasets) and [] for datasets with a known schema but 0 rows
        if not columns_result and checkpointer is None:
            logger.warning("Dataset is empty (0 rows or unknown schema), skipping operator processing")
            return self
        cached_columns = set(columns_result or [])
        checkpoint_schema = self.data.schema(fetch_if_missing=False) if checkpointer else None
        checkpoint_schema = getattr(checkpoint_schema, "base_schema", checkpoint_schema)
        resident_actors = []
        resident_gpu_specs = []
        resident_gpu_counts = []
        if checkpointer:
            from data_juicer.utils.ray_cluster_utils import (
                detect_cluster_topology,
                gpu_actor_requests_fit,
            )

            topology = detect_cluster_topology()

        for index, op in enumerate(operators):
            # Global operators may eagerly consume their input or inspect schema.
            # Reuse that stable result for their output and downstream checkpoints.
            if checkpointer and isinstance(op, (Deduplicator, Pipeline)):
                self.data = self.data.materialize()
                resident_actors.clear()
                resident_gpu_specs.clear()
                resident_gpu_counts.clear()
            if checkpointer:
                actor = op.use_ray_actor()
                count = (op.num_proc[0] if isinstance(op.num_proc, (tuple, list)) else op.num_proc) if actor else 1
                request = (
                    float(op.num_cpus if op.num_cpus is not None else 1) * count,
                    float(op.num_gpus or 0) * count,
                )
                resources = ray.cluster_resources()
                specs, counts = list(resident_gpu_specs), list(resident_gpu_counts)
                if float(op.num_gpus or 0) > 0:
                    specs.append(
                        {
                            "num_gpus": float(op.num_gpus),
                            "memory_fraction": float(getattr(op, "_gpu_memory_fraction", 0) or op.num_gpus),
                            "max_per_device": float("inf"),
                        }
                    )
                    counts.append(count)
                gpu_fit = not specs or gpu_actor_requests_fit(
                    specs, counts, resources.get("GPU", 0), topology.gpu_devices_per_node or None
                )
                totals_fit = not any(
                    sum(item[axis] for item in resident_actors) + request[axis] > resources.get(key, 0)
                    for axis, key in enumerate(("CPU", "GPU"))
                )
                if resident_actors and not (totals_fit and gpu_fit):
                    logger.info(
                        f"Materializing before {op._name}: resident actor stages cannot fit the configured "
                        "CPU/GPU reservations concurrently; preserving operator concurrency."
                    )
                    self.data = self.data.materialize()
                    resident_actors.clear()
                    resident_gpu_specs.clear()
                    resident_gpu_counts.clear()
                if actor:
                    resident_actors.append(request)
                    if float(op.num_gpus or 0) > 0:
                        resident_gpu_specs.append(specs[-1])
                        resident_gpu_counts.append(count)
            if checkpointer:
                checkpointer.before_op(op, index)
            try:
                cached_columns = self._run_single_op(op, cached_columns, tracer=tracer, stats_only=stats_only)
            except Exception as e:
                logger.error(f"Error processing operator {op}: {e}.")
                if op.runtime_env is not None:
                    logger.error("Try to fallback to the base runtime environment.")
                    original_runtime_env = op.runtime_env
                    try:
                        op.runtime_env = None
                        cached_columns = self._run_single_op(op, cached_columns, tracer=tracer, stats_only=stats_only)
                    finally:
                        op.runtime_env = original_runtime_env
                else:
                    raise e
            if checkpointer:
                if getattr(op, "stats_export_path", None) is not None:
                    resident_actors.clear()
                    resident_gpu_specs.clear()
                    resident_gpu_counts.clear()
                self.data = checkpointer.after_op(self.data, op, index, checkpoint_schema)
        if checkpointer:
            # Cache the final result once. Export, metrics and repeated API reads
            # must not execute a checkpoint-bearing lazy plan again.
            self.data = self.data.materialize()
            checkpointer.finish()
        return self

    def _run_single_op(self, op, cached_columns=None, tracer=None, stats_only=False):
        from data_juicer.core.elasticjuicer.ray_adaptive_mapper import (
            RayAdaptiveMapperActor,
            adaptive_batching_enabled,
        )
        from data_juicer.core.elasticjuicer.stage_identity import stamped_stage_identity

        adaptive = adaptive_batching_enabled(op, getattr(self, "_adaptive_batching", False))
        if adaptive and not op.use_ray_actor():
            raise ValueError(f"{op._name}: adaptive batching requires an available CUDA Ray actor")
        if adaptive and not float(op.num_gpus or 0) > 0:
            raise ValueError(f"{op._name}: adaptive batching requires a resolved positive GPU reservation")
        if adaptive and tracer and should_trace_op(tracer, op._name):
            raise ValueError("Sample tracing is not yet supported with adaptive batching")
        # Use cached columns to avoid calling self.data.columns() which breaks pipeline
        if cached_columns is None:
            cached_columns = set(self.data.columns())

        if "ray" not in op._supported_exec_modes:
            raise NotImplementedError(
                f"Operator '{op._name or type(op).__name__}' does not support "
                f"Ray mode. Supported modes: {op._supported_exec_modes}"
            )

        if op._name in TAGGING_OPS.modules and Fields.meta not in cached_columns:

            def process_batch_arrow(table: pyarrow.Table):
                new_column_data = [{} for _ in range(len(table))]
                new_table = table.append_column(Fields.meta, [new_column_data])
                return new_table

            self.data = self.data.map_batches(
                process_batch_arrow, batch_format="pyarrow", batch_size=DEFAULT_BATCH_SIZE
            )
            cached_columns.add(Fields.meta)

        try:
            batch_size = getattr(op, "batch_size", 1) if op.is_batched_op() else 1
            if isinstance(op, Mapper):
                fn_kwargs = None
                if op._requires_shared_arrow_schema:
                    # Read the physical block schemas. Dataset.schema() can report
                    # the first block's types even after materialization.
                    self.data = self.data.materialize()
                    block_schemas = self.data.map_batches(
                        _serialize_block_schema, batch_format="pyarrow", zero_copy_batch=True
                    )
                    serialized = dict.fromkeys(row["schema"] for row in block_schemas.iter_rows())
                    if not serialized:
                        return cached_columns
                    input_schema = pyarrow.unify_schemas(
                        [pyarrow.ipc.read_schema(pyarrow.BufferReader(data)) for data in serialized],
                        promote_options="permissive",
                    )
                    output_schema = op._get_arrow_output_schema(input_schema)
                    fn_kwargs = {"_output_schema": output_schema}

                # Wrap process method with tracer for sample-level collection
                original_process = None
                if tracer and should_trace_op(tracer, op._name):
                    from data_juicer.ops.base_op import wrap_mapper_with_tracer

                    original_process = op.process
                    op.process = wrap_mapper_with_tracer(original_process, op._name, op.text_key, tracer, True)

                try:
                    if op.use_ray_actor():
                        compute = _build_actor_pool_strategy(op.num_proc)
                        actor_class = op.__class__
                        actor_args = op._init_args
                        actor_kwargs = op._init_kwargs
                        if adaptive:
                            actor_class = RayAdaptiveMapperActor
                            actor_args = ()
                            actor_kwargs = {
                                "op_class": op.__class__,
                                "op_args": op._init_args,
                                "op_kwargs": op._init_kwargs,
                                "max_batch_size": batch_size,
                                "stage_id": stamped_stage_identity(op),
                            }
                            cfg = getattr(self, "_stage_profile_cfg", None)
                            session = getattr(cfg, "_stage_profile_session", None)
                            if session is not None:
                                actor_kwargs.update(session.actor_arguments(op, stamped_stage_identity(op)))
                        self.data = self.data.map_batches(
                            actor_class,
                            fn_args=None,
                            fn_kwargs=fn_kwargs,
                            fn_constructor_args=actor_args,
                            fn_constructor_kwargs=actor_kwargs,
                            batch_size=batch_size,
                            num_cpus=op.num_cpus,
                            num_gpus=op.num_gpus,
                            compute=compute,
                            batch_format="pyarrow",
                            runtime_env=op.runtime_env,
                        )
                    else:
                        compute = TaskPoolStrategy(size=op.num_proc)
                        self.data = self.data.map_batches(
                            op.process,
                            fn_kwargs=fn_kwargs,
                            batch_size=batch_size,
                            batch_format="pyarrow",
                            num_cpus=op.num_cpus,
                            num_gpus=op.num_gpus,
                            compute=compute,
                            runtime_env=op.runtime_env,
                        )
                finally:
                    # Restore original process method
                    if tracer and should_trace_op(tracer, op._name) and original_process:
                        op.process = original_process
            elif isinstance(op, Filter):
                # Use cached_columns instead of self.data.columns() to avoid breaking pipeline
                if Fields.stats not in cached_columns:

                    def process_batch_arrow(table: pyarrow.Table):
                        new_column_data = [{} for _ in range(len(table))]
                        new_talbe = table.append_column(Fields.stats, [new_column_data])
                        return new_talbe

                    self.data = self.data.map_batches(
                        process_batch_arrow, batch_format="pyarrow", batch_size=DEFAULT_BATCH_SIZE
                    )
                    cached_columns.add(Fields.stats)
                prepare_for_ray_map_batches = getattr(op, "_prepare_for_ray_map_batches", None)
                use_instance_for_ray_tasks = bool(prepare_for_ray_map_batches and prepare_for_ray_map_batches())
                if use_instance_for_ray_tasks and op.use_ray_actor():
                    logger.info(
                        f"{op._name}: overriding ray_execution_mode from actor to task "
                        f"to preserve shared dedup state across workers"
                    )
                if op.use_ray_actor() and not use_instance_for_ray_tasks:
                    compute = _build_actor_pool_strategy(op.num_proc)
                    self.data = self.data.map_batches(
                        op.__class__,
                        fn_args=None,
                        fn_kwargs=None,
                        fn_constructor_args=op._init_args,
                        fn_constructor_kwargs=op._init_kwargs,
                        batch_size=batch_size,
                        num_cpus=op.num_cpus,
                        num_gpus=op.num_gpus,
                        compute=compute,
                        batch_format="pyarrow",
                        runtime_env=op.runtime_env,
                    )
                else:
                    compute = TaskPoolStrategy(size=op.num_proc)
                    self.data = self.data.map_batches(
                        op.compute_stats,
                        batch_size=batch_size,
                        batch_format="pyarrow",
                        num_cpus=op.num_cpus,
                        num_gpus=op.num_gpus,
                        compute=compute,
                        runtime_env=op.runtime_env,
                    )
                    if use_instance_for_ray_tasks:
                        self.data = self.data.materialize()
                if op.stats_export_path is not None:
                    self.data = self.data.materialize()
                    self.data.write_json(op.stats_export_path, force_ascii=False)
                if not stats_only:
                    # Wrap process method with tracer for sample-level collection
                    original_process = None
                    if tracer and should_trace_op(tracer, op._name):
                        from data_juicer.ops.base_op import wrap_filter_with_tracer

                        original_process = op.process
                        op.process = wrap_filter_with_tracer(original_process, op._name, tracer, op.is_batched_op())

                    try:
                        if op.is_batched_op():
                            # The core computation have been done in compute_stats,
                            # and the filter process only performs simple filtering.
                            # cpu and parallelism are not set here
                            self.data = self.data.map_batches(
                                partial(filter_batch, filter_func=op.process),
                                batch_format="pyarrow",
                                zero_copy_batch=True,
                                batch_size=DEFAULT_BATCH_SIZE,
                                runtime_env=op.runtime_env,
                            )
                        else:
                            self.data = self.data.filter(
                                op.process,
                                runtime_env=op.runtime_env,
                            )
                    finally:
                        # Restore original process method
                        if tracer and should_trace_op(tracer, op._name) and original_process:
                            op.process = original_process
            elif isinstance(op, KeyValueGrouper):
                self.data = op.run_ray(self.data)
            elif isinstance(op, (Deduplicator, Pipeline)):
                self.data = op.run(self.data)
        except:  # noqa: E722
            logger.exception(f"An error occurred during Op [{op._name}].")
            raise

        return cached_columns

    def count(self) -> int:
        return self.data.count()

    @classmethod
    def read(cls, data_format: str, paths: Union[str, List[str]], **kwargs) -> ray.data.Dataset:
        if data_format in {"json", "jsonl", "json.gz", "jsonl.gz", "json.zst", "jsonl.zst"}:
            return RayDataset.read_json(paths, **kwargs)
        elif data_format == "webdataset":
            return RayDataset.read_webdataset(paths, **kwargs)
        elif data_format in {
            "parquet",
            "images",
            "parquet_bulk",
            "csv",
            "text",
            "avro",
            "numpy",
            "tfrecords",
            "binary_files",
            "lance",
        }:
            if data_format == "lance":
                from data_juicer.utils.lazy_loader import LazyLoader

                LazyLoader.check_packages(["pylance"])
            return getattr(ray.data, f"read_{data_format}")(paths, **kwargs)

    @classmethod
    def read_json(cls, paths: Union[str, List[str]], **kwargs) -> ray.data.Dataset:
        # Note: a temp solution for reading json stream
        # TODO: replace with ray.data.read_json_stream once it is available
        return read_json_stream(paths, **kwargs)

    @classmethod
    def read_webdataset(cls, paths: Union[str, List[str]], **kwargs) -> ray.data.Dataset:
        return ray.data.read_webdataset(paths, decoder=partial(_custom_default_decoder, format="PIL"), **kwargs)

    def to_list(self) -> list:
        return self.data.to_pandas().to_dict(orient="records")


# Ray renamed ArrowJSONDatasource -> JSONDatasource in newer releases
_read_api = ray.data.read_api
_JSONDatasourceBase = getattr(_read_api, "ArrowJSONDatasource", None) or getattr(_read_api, "JSONDatasource", None)
if _JSONDatasourceBase is None:
    raise ImportError(
        "ray.data.read_api has neither ArrowJSONDatasource nor JSONDatasource; "
        "please upgrade or pin a compatible Ray version."
    )


class JSONStreamDatasource(_JSONDatasourceBase):
    """
    A temp Datasource for reading json stream.

    Note:

        Depends on a customized `pyarrow` with `open_json` method.
    """

    def _read_stream(self, f: "pyarrow.NativeFile", path: str):
        # Check if open_json is available (PyArrow 20.0.0+)
        try:
            from pyarrow.json import open_json
        except ImportError:
            # Fall back to read_json for older PyArrow versions
            # This will read the entire file into memory, but works with older PyArrow
            import pyarrow.json as js

            try:
                # Read the entire file as a table
                table = js.read_json(f, **self.arrow_json_args)
                if table.num_rows > 0:
                    yield table
            except Exception as e:
                raise ValueError(f"Failed to read JSON file: {path}. Error: {e}") from e
            return

        import pyarrow.json as paj

        def _full_file_fallback():
            """Re-read the entire file with paj.read_json which handles
            schema inference across all rows in a single pass."""
            fs = getattr(self, "_filesystem", None)
            if fs is not None:
                with fs.open_input_file(path) as f2:
                    return paj.read_json(
                        f2,
                        read_options=self.read_options,
                        **self.arrow_json_args,
                    )
            return paj.read_json(
                path,
                read_options=self.read_options,
                **self.arrow_json_args,
            )

        try:
            reader = open_json(
                f,
                read_options=self.read_options,
                **self.arrow_json_args,
            )
            schema = None
            batches = []
            schema_evolved = False
            while True:
                try:
                    batch = reader.read_next_batch()
                except StopIteration:
                    break
                batches.append(batch)
                if schema is None:
                    schema = batch.schema
                elif not schema.equals(batch.schema):
                    schema = pyarrow.unify_schemas([schema, batch.schema])
                    schema_evolved = True
            # Yield all batches with consistent schema.
            # Use .cast() when schema evolved (from_batches does NOT cast).
            if schema_evolved:
                for batch in batches:
                    yield pyarrow.Table.from_batches([batch]).cast(schema)
            else:
                for batch in batches:
                    yield pyarrow.Table.from_batches([batch])
        except (pyarrow.lib.ArrowInvalid, pyarrow.lib.ArrowTypeError):
            # PyArrow's streaming reader cannot handle schema evolution
            # across block boundaries (e.g. null -> string). Fall back to
            # paj.read_json() which infers schema across the entire file.
            yield _full_file_fallback()


def read_json_stream(
    paths: Union[str, List[str]],
    *,
    filesystem: Optional["pyarrow.fs.FileSystem"] = None,
    parallelism: int = -1,
    ray_remote_args: Dict[str, Any] = None,
    arrow_open_stream_args: Optional[Dict[str, Any]] = None,
    meta_provider=None,
    partition_filter=None,
    partitioning=ray.data.read_api.Partitioning("hive"),
    include_paths: bool = False,
    ignore_missing_paths: bool = False,
    shuffle: Union[Literal["files"], None] = None,
    file_extensions: Optional[List[str]] = ["json", "jsonl", "json.gz", "jsonl.gz", "json.zst", "jsonl.zst"],
    concurrency: Optional[int] = None,
    override_num_blocks: Optional[int] = None,
    **arrow_json_args,
) -> ray.data.Dataset:
    import pyarrow.json as js

    # Normalize read_options before it reaches PyArrow or Ray's JSON datasource:
    #   - YAML/CLI supply a dictionary, but PyArrow expects a ReadOptions object.
    #   - An unconfigured option arrives as an empty dictionary or None. Ray's
    #     datasource pops this key using ReadOptions(use_threads=False) as its
    #     default, so passing either through would replace that default instead
    #     of falling back to it. Drop the key so Ray's default applies.
    #   - Keep use_threads disabled unless explicitly requested: each Ray read
    #     task is already parallel, so threading inside one oversubscribes CPU.
    if "read_options" in arrow_json_args:
        read_options = arrow_json_args["read_options"]
        if isinstance(read_options, dict):
            if read_options:
                read_options = dict(read_options)
                read_options.setdefault("use_threads", False)
                arrow_json_args["read_options"] = js.ReadOptions(**read_options)
            else:
                del arrow_json_args["read_options"]
        elif read_options is None:
            del arrow_json_args["read_options"]

    # Check if open_json is available (PyArrow 20.0.0+)
    # If not, fall back to ray.data.read_json which works with older PyArrow
    if not hasattr(js, "open_json"):
        # Fall back to standard ray.data.read_json for older PyArrow versions.
        # This works with filesystem parameter for S3.
        # meta_provider is intentionally not forwarded: ray.data.read_json has no
        # such parameter, so it would be absorbed by **arrow_json_args, reach
        # PyArrow, and fail once the blocks are materialized.
        return ray.data.read_json(
            paths,
            filesystem=filesystem,
            parallelism=parallelism,
            ray_remote_args=ray_remote_args,
            arrow_open_stream_args=arrow_open_stream_args,
            partition_filter=partition_filter,
            partitioning=partitioning,
            include_paths=include_paths,
            ignore_missing_paths=ignore_missing_paths,
            shuffle=shuffle,
            file_extensions=file_extensions,
            concurrency=concurrency,
            override_num_blocks=override_num_blocks,
            **arrow_json_args,
        )

    if meta_provider is None:
        meta_provider = ray.data.read_api.DefaultFileMetadataProvider()

    datasource = JSONStreamDatasource(
        paths,
        arrow_json_args=arrow_json_args,
        filesystem=filesystem,
        open_stream_args=arrow_open_stream_args,
        meta_provider=meta_provider,
        partition_filter=partition_filter,
        partitioning=partitioning,
        ignore_missing_paths=ignore_missing_paths,
        shuffle=shuffle,
        include_paths=include_paths,
        file_extensions=file_extensions,
    )
    return ray.data.read_datasource(
        datasource,
        parallelism=parallelism,
        ray_remote_args=ray_remote_args,
        concurrency=concurrency,
        override_num_blocks=override_num_blocks,
    )
