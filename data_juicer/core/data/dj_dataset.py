from __future__ import annotations

import copy
import inspect
import json
import os
import traceback
from abc import ABC, abstractmethod
from contextlib import nullcontext
from functools import wraps
from time import time
from typing import Any, Dict, List, Optional, Union

import pyarrow as pa
from datasets import Dataset, DatasetDict, Value, is_caching_enabled
from datasets.formatting.formatting import LazyBatch

from data_juicer.core.data.schema import Schema
from data_juicer.core.monitor import Monitor
from data_juicer.ops import UNFORKABLE
from data_juicer.utils import cache_utils
from data_juicer.utils.compress import (
    CompressionOff,
    cleanup_compressed_cache_files,
    compress,
    decompress,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.fingerprint_utils import generate_fingerprint
from data_juicer.utils.logger_utils import make_log_summarization
from data_juicer.utils.process_utils import setup_mp


class DJDataset(ABC):
    """Base dataset of DJ"""

    @abstractmethod
    def process(self, operators, *, exporter=None, checkpointer=None, tracer=None) -> DJDataset:  # TODO: add type hint
        """process a list of operators on the dataset."""

    @abstractmethod
    def schema(self) -> Schema:
        """Get dataset schema.

        Returns:
            Schema: Dataset schema containing column names and types
        """

    @abstractmethod
    def get(self, k: int) -> List[Dict[str, Any]]:
        """Get k rows from the dataset.

        Args:
            k: Number of rows to take

        Returns:
            List[Any]: A list of rows from the dataset.
        """

    @abstractmethod
    def get_column(self, column: str, k: Optional[int] = None) -> List[Any]:
        """Get values from a specific column/field, optionally limited to first k rows.

        Args:
            column: Name of the column to retrieve
            k: Optional number of rows to return. If None, returns all rows

        Returns:
            List of values from the specified column

        Raises:
            KeyError: If column doesn't exist in dataset
            ValueError: If k is negative
        """

    @abstractmethod
    def to_list(self) -> list:
        """Convert the current dataset to a Python list."""

    def contain_column(self, column: str) -> bool:
        """Check whether the dataset contains a specific column/field.

        Args:
            column: Name of the column to check

        Returns:
            bool: True if the dataset contains the column, False otherwise
        """
        return column in self.schema().columns

    @abstractmethod
    def count(self) -> int:
        """return the count of the dataset"""


def wrap_func_with_nested_access(f):
    """
    Before conducting actual function `f`, wrap its args and kargs into nested
    ones.

    :param f: function to be wrapped.
    :return: wrapped function
    """

    def wrap_nested_structure(*args, **kargs):
        wrapped_args = [nested_obj_factory(arg) for arg in args]
        wrapped_kargs = {k: nested_obj_factory(arg) for k, arg in kargs.items()}
        return wrapped_args, nested_obj_factory(wrapped_kargs)

    @wraps(f)
    def wrapped_f(*args, **kargs):
        args, kargs = wrap_nested_structure(*args, **kargs)
        # to ensure the args passing to the final calling of f can be nested,
        # in case of deeper-order wrapper funcs de-wrap this nesting behavior
        args = [wrap_func_with_nested_access(arg) if callable(arg) else arg for arg in args]
        kargs = {k: (wrap_func_with_nested_access(arg) if callable(arg) else arg) for (k, arg) in kargs.items()}
        return f(*args, **kargs)

    return wrapped_f


def nested_obj_factory(obj):
    """
    Use nested classes to wrap the input object.

    :param obj: object to be nested.
    :return: nested object
    """
    if isinstance(obj, Dataset):
        return NestedDataset(obj)
    elif isinstance(obj, DatasetDict):
        return NestedDatasetDict(obj)
    elif isinstance(obj, dict):
        return NestedQueryDict(obj)
    elif isinstance(obj, LazyBatch):
        obj.data = NestedQueryDict(obj.data)
        return obj
    elif isinstance(obj, list):
        return [nested_obj_factory(item) for item in obj]
    else:
        return obj


class NestedQueryDict(dict):
    """Enhanced dict for better usability."""

    def __init__(self, *args, **kargs):
        if len(args) == 1 and isinstance(args[0], Dataset):
            # init from another DatasetDict instance
            self.__dict__ = copy.copy(args[0].__dict__)
        else:
            # init from scratch
            super().__init__(*args, **kargs)

        # batched sample, (k & v) are organized by list manner
        for k, v in self.items():
            if isinstance(v, list) and len(v) > 0 and isinstance(v[0], dict):
                self[k] = [NestedQueryDict(item) if isinstance(item, dict) else item for item in v]

    def __getitem__(self, key):
        return nested_query(self, key)


class NestedDatasetDict(DatasetDict):
    """Enhanced HuggingFace-DatasetDict for better usability and efficiency."""

    def __init__(self, *args, **kargs):
        if len(args) == 1 and isinstance(args[0], Dataset):
            # init from another DatasetDict instance
            self.__dict__ = copy.copy(args[0].__dict__)
        else:
            # init from scratch
            super().__init__(*args, **kargs)

    def __getitem__(self, key):
        return nested_query(self, key)

    def map(self, **args):
        """Override the map func, which is called by most common operations,
        such that the processed samples can be accessed by nested manner."""
        if "function" not in args or args["function"] is None:
            args["function"] = lambda x: nested_obj_factory(x)
        else:
            args["function"] = wrap_func_with_nested_access(args["function"])

        return super().map(**args)


class NestedDataset(Dataset, DJDataset):
    """Enhanced HuggingFace-Dataset for better usability and efficiency."""

    # Only inferred in-memory tables with missing stats use sparse cache lookups.
    _sparse_stats = False

    def __init__(self, *args, **kargs):
        if len(args) == 1 and isinstance(args[0], Dataset):
            # init from another Dataset instance
            self.__dict__ = copy.copy(args[0].__dict__)
        else:
            # init from scratch
            super().__init__(*args, **kargs)

        self.need_to_cleanup_caches = not is_caching_enabled()

    def _derived(self, dataset):
        """Keep the cache policy when a datasets operation returns a plain Dataset."""
        result = NestedDataset(dataset)
        result._sparse_stats = self._sparse_stats and isinstance(result.features.get(Fields.stats), dict)
        return result

    def __iter__(self):
        rows = super().__iter__()
        return map(_read_row_stats, rows) if self._sparse_stats and self._format_type is None else rows

    def iter(self, *args, **kwargs):
        batches = super().iter(*args, **kwargs)
        return map(_read_row_stats, batches) if self._sparse_stats and self._format_type is None else batches

    def __getitem__(self, key):
        if isinstance(key, str):
            # to index columns by query as string name(s)
            res = nested_query(self, key)
        else:
            # to index rows by query as integer index, slices,
            # or iter of indices or bools
            res = super().__getitem__(key)
            if self._sparse_stats and self._format_type is None:
                res = _read_row_stats(res)
        return nested_obj_factory(res)

    def schema(self) -> Schema:
        """Get dataset schema."""
        # Get features dictionary from HF dataset
        features = self.features

        return Schema.from_hf_features(features)

    def get(self, k: int) -> List[Dict[str, Any]]:
        """Get k rows from the dataset."""
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")

        if k == 0:
            return []

        k = min(k, len(self))
        return self.take(k).to_list()

    def get_column(self, column: str, k: Optional[int] = None) -> List[Any]:
        """Get column values from HuggingFace dataset.

        Args:
            column: Name of the column to retrieve
            k: Optional number of rows to return. If None, returns all rows

        Returns:
            List of values from the specified column

        Raises:
            KeyError: If column doesn't exist
            ValueError: If k is negative
        """
        if column not in self.column_names:
            raise KeyError(f"Column '{column}' not found in dataset")

        if k is not None:
            if k < 0:
                raise ValueError(f"k must be non-negative, got {k}")
            if k == 0:
                return []
            k = min(k, len(self))
            return self.take(k)[column]

        return self[column]

    def process(
        self,
        operators,
        *,
        work_dir=None,
        exporter=None,
        checkpointer=None,
        tracer=None,
        adapter=None,
        open_monitor=True,
        observe_op=None,
        metrics_path=None,
        on_checkpoint=None,
    ):
        # Local import to avoid logger being serialized in multiprocessing
        from loguru import logger

        if operators is None:
            return self

        if not isinstance(operators, list):
            operators = [operators]
        unforkable_operators = set(UNFORKABLE.modules.keys())

        # resource utilization monitor
        if open_monitor:
            resource_util_list = []

        # whether to enable insight mining
        enable_insight_mining = adapter.enable_insight_mining if adapter else False
        # record the analysis results of the original dataset
        if enable_insight_mining:
            logger.info("Analyze small batch for the original dataset for " "insight mining...")
            adapter.analyze_small_batch(self, "0_original")

        dataset = self
        op_num = len(operators)
        try:
            for idx, op in enumerate(operators, start=1):
                mp_context = ["forkserver", "spawn"] if (op.use_cuda() or op._name in unforkable_operators) else None
                setup_mp(mp_context)

                start = time()
                # run single op
                run_args = {
                    "dataset": dataset,
                    "exporter": exporter,
                    "tracer": tracer,
                }
                # Keep the observer on the driver, outside the objects sent to worker processes.
                observation = observe_op(op._name, idx - 1, op_num, len(dataset)) if observe_op else nullcontext()
                with observation as metrics:
                    if open_monitor:
                        dataset, resource_util_per_op = Monitor.monitor_func(
                            op.run,
                            args=run_args,
                            stream_path=metrics_path,
                            operation_name=op._name,
                            operation_idx=idx - 1,
                        )
                    else:
                        dataset = op.run(**run_args)
                    if metrics is not None:
                        metrics["output_rows"] = len(dataset)
                # record processed ops
                if checkpointer is not None:
                    checkpointer.record(op._op_cfg)
                if open_monitor:
                    resource_util_list.append(resource_util_per_op)
                end = time()
                logger.info(
                    f"[{idx}/{op_num}] OP [{op._name}] Done in " f"{end - start:.3f}s. Left {len(dataset)} samples."
                )

                # record the analysis results of the current dataset
                if enable_insight_mining:
                    logger.info(
                        f"Analyze small batch for the current dataset after " f"OP [{op._name}] for insight mining..."
                    )
                    adapter.analyze_small_batch(dataset, f"{idx}_{op._name}")
        except:  # noqa: E722
            logger.exception(f"An error occurred during Op [{op._name}].")
            raise
        finally:
            if checkpointer and dataset is not self:
                logger.info("Writing checkpoint of dataset processed by " "last op...")
                dataset.cleanup_cache_files()
                saved = checkpointer.save_ckpt(dataset)
                if on_checkpoint and saved and len(dataset):
                    on_checkpoint(saved)
            # make summarization on the monitor results
            if work_dir and open_monitor:
                # get the analyzed version
                resource_util_list = Monitor.analyze_resource_util_list(resource_util_list)
                monitor_dir = os.path.join(work_dir, "monitor")
                os.makedirs(monitor_dir, exist_ok=True)
                with open(os.path.join(monitor_dir, "monitor.json"), "w") as out:
                    json.dump(resource_util_list, out)
                Monitor.draw_resource_util_graph(resource_util_list, monitor_dir)
            # make summarization on the insight mining results
            if work_dir and enable_insight_mining:
                logger.info("Insight mining for each OP...")
                adapter.insight_mining()
            # make summarization on the error/warning logs
            if work_dir:
                try:
                    make_log_summarization()
                except:  # noqa: E722
                    traceback.print_exc()
                    logger.error("Error occurred when making log summarization")
        return dataset

    def count(self) -> int:
        return self.num_rows

    def update_args(self, args, kargs, is_filter=False):
        if args:
            args = list(args)
            # the first positional para is function
            if args[0] is None:
                args[0] = lambda x: nested_obj_factory(x)
            else:
                args[0] = wrap_func_with_nested_access(args[0])
            called_func = args[0]
        else:
            if "function" not in kargs or kargs["function"] is None:
                kargs["function"] = lambda x: nested_obj_factory(x)
            else:
                kargs["function"] = wrap_func_with_nested_access(kargs["function"])
            called_func = kargs["function"]

        # For wrapped function, try to get its unwrapped (bound) method
        while not inspect.ismethod(called_func) and hasattr(called_func, "__wrapped__"):
            called_func = called_func.__wrapped__

        if inspect.ismethod(called_func):
            # batched is required for fault-tolerant or batched OP
            if callable(getattr(called_func.__self__, "is_batched_op", None)) and called_func.__self__.is_batched_op():
                kargs["batched"] = True
                kargs["batch_size"] = kargs.pop("batch_size", 1)
            elif not getattr(called_func.__self__, "turbo", False):
                kargs["batched"] = True
                kargs["batch_size"] = 1
            else:
                kargs["batched"] = False

            # rank is required for cuda model loading for map
            if (
                not is_filter
                and callable(getattr(called_func.__self__, "use_cuda", None))
                and called_func.__self__.use_cuda()
            ):
                kargs["with_rank"] = True

        # HF datasets may create a pool and a manager socket even for one worker.
        # Keep single-process CPU steps in the caller. Ranked jobs need their worker rank.
        if kargs.get("num_proc") == 1 and not kargs.get("with_rank"):
            kargs["num_proc"] = None

        if (
            self._sparse_stats
            and not is_filter
            and inspect.ismethod(called_func)
            and called_func == inspect.unwrap(getattr(called_func.__self__, "compute_stats", None))
        ):
            key = getattr(called_func.__self__, "field_key", None)
            if key and kargs.get("features") is None:
                kargs["features"] = _field_stats_features(self.features, key)
            fields = None if kargs.get("features") is not None else pa.schema(self.data.column(Fields.stats).type)
            if args:
                args[0] = _with_sparse_stats(args[0], fields)
            else:
                kargs["function"] = _with_sparse_stats(kargs["function"], fields)

        if "new_fingerprint" not in kargs or kargs["new_fingerprint"] is None:
            new_fingerprint = generate_fingerprint(self, *args, **kargs)
            kargs["new_fingerprint"] = new_fingerprint

        return args, kargs

    def map(self, *args, **kargs):
        """Override the map func, which is called by most common operations,
        such that the processed samples can be accessed by nested manner."""

        args, kargs = self.update_args(args, kargs)

        if cache_utils.CACHE_COMPRESS:
            decompress(self, kargs["new_fingerprint"], kargs["num_proc"] if "num_proc" in kargs else 1)

        new_ds = self._derived(super().map(*args, **kargs))

        if cache_utils.CACHE_COMPRESS:
            compress(self, new_ds, kargs["num_proc"] if "num_proc" in kargs else 1)

        if self.need_to_cleanup_caches:
            new_ds.cleanup_cache_files()

        return new_ds

    def filter(self, *args, **kargs):
        """Override the filter func, which is called by most common operations,
        such that the processed samples can be accessed by nested manner."""
        args, kargs = self.update_args(args, kargs, is_filter=True)

        # For filter, it involves a map and a filter operations, so the final
        # cache files includes two sets with different fingerprint (before and
        # after). So we need to decompress these two sets of compressed cache
        # files
        if cache_utils.CACHE_COMPRESS:
            decompress(
                self, [kargs["new_fingerprint"], self._fingerprint], kargs["num_proc"] if "num_proc" in kargs else 1
            )

        # Turn off the compression due to it invokes map actually in the filter
        # function. For cache file changes, map: A -> B, filter: A -> A, B. If
        # we compress the caches of map, ops after filter cannot find the cache
        # files A. So we turn off the inner cache compression for filter.
        # Same for cleaning up cache files.
        with CompressionOff():
            prev_state = self.need_to_cleanup_caches
            self.need_to_cleanup_caches = False
            new_ds = self._derived(super().filter(*args, **kargs))
            self.need_to_cleanup_caches = prev_state

        if cache_utils.CACHE_COMPRESS:
            compress(self, new_ds, kargs["num_proc"] if "num_proc" in kargs else 1)

        if self.need_to_cleanup_caches:
            new_ds.cleanup_cache_files()

        return new_ds

    def select(self, *args, **kargs):
        """Override the select func, such that selected samples can be accessed
        by nested manner."""
        return self._derived(super().select(*args, **kargs))

    def to_list(self) -> list:
        return Dataset.to_list(self)

    @classmethod
    def from_dict(cls, *args, **kargs):
        """Override the from_dict func, which is called by most from_xx
        constructors, such that the constructed dataset object is
        NestedDataset."""
        return NestedDataset(super().from_dict(*args, **kargs))

    @classmethod
    def from_list(cls, mapping, features=None, info=None, *args, **kargs):
        """Infer columns in first-seen order, with None for absent values.

        For mixed fresh and cached rows, preserve Arrow types and expose
        uncached stats as empty mappings during in-memory processing.
        Explicit schemas retain the Hugging Face constructor's behavior.
        """
        if features is not None or getattr(info, "features", None) is not None:
            return super().from_list(mapping, features, info, *args, **kargs)

        # Hugging Face from_list infers columns from the first row only.
        columns = {}
        for index, row in enumerate(mapping):
            for key in row:
                if key not in columns:
                    columns[key] = [None] * index
            for key, column in columns.items():
                column.append(row.get(key))

        stats = columns.get(Fields.stats, [])
        mixed = any(stat is None for stat in stats)
        if mixed:
            columns[Fields.stats] = _prepare_row_stats(stats)
        dataset = cls.from_dict(columns, features, info, *args, **kargs)
        dataset._sparse_stats = mixed and isinstance(dataset.features.get(Fields.stats), dict)
        return dataset

    def add_column(self, *args, **kargs):
        """Override the add column func, such that the processed samples
        can be accessed by nested manner."""
        return self._derived(super().add_column(*args, **kargs))

    def select_columns(self, *args, **kargs):
        """Override the select columns func, such that the processed samples
        can be accessed by nested manner."""
        return self._derived(super().select_columns(*args, **kargs))

    def remove_columns(self, *args, **kargs):
        """Override the remove columns func, such that the processed samples
        can be accessed by nested manner."""
        return self._derived(super().remove_columns(*args, **kargs))

    def cleanup_cache_files(self):
        """Override the cleanup_cache_files func, clear raw and compressed
        cache files."""
        cleanup_compressed_cache_files(self)
        return super().cleanup_cache_files()

    @staticmethod
    def load_from_disk(*args, **kargs):
        return NestedDataset(Dataset.load_from_disk(*args, **kargs))


def _prepare_row_stats(stats):
    """Keep native Arrow types when combining new rows with previously computed stats."""
    decoded = []
    for stat in stats:
        if isinstance(stat, str):  # Dataset.to_list() may return serialized stats.
            try:
                stat = json.loads(stat)
            except ValueError:
                return stats
        if stat is not None and not isinstance(stat, dict):
            return stats  # Grouped stats can be lists.
        decoded.append(stat)
    if all(stat is None for stat in decoded):
        return [{} for _ in decoded]
    try:
        return pa.array(decoded)
    except (pa.ArrowInvalid, pa.ArrowTypeError):
        # Honor the caller's mixed-type policy for incompatible metric types.
        return decoded


def _read_row_stats(sample):
    # Missing struct fields are padded with null by Arrow. Filters test for key membership.
    def present(stat):
        return {k: v for k, v in (stat or {}).items() if v is not None}

    if Fields.stats in sample:
        stats = sample[Fields.stats]
        sample[Fields.stats] = [present(s) for s in stats] if isinstance(stats, list) else present(stats)
    return sample


def _field_stats_features(features, key):
    # Field filters copy the source value, which may be null in the first batch.
    source = features
    for part in key.split("."):
        if not isinstance(source, dict) or part not in source:
            return None
        source = source[part]

    stats = features[Fields.stats]
    cached = stats.get(key)
    if cached in (None, Value("null")) or (cached == Value("int64") and source == Value("float64")):
        stats[key] = source
    return features


class _StatsBatch(list):
    """Preserve the schema of cached metrics even if the first batch lacks some of them."""

    def __init__(self, values, fields):
        super().__init__(values)
        self.fields = fields

    def __arrow_array__(self, type=None):
        # Batched map requires lists, but the Arrow writer also needs types for absent siblings.
        array = pa.array(list(self))
        if type is not None:
            return array.cast(type)
        fields = pa.unify_schemas([self.fields, pa.schema(array.type)], promote_options="permissive")
        return array.cast(pa.struct(fields))


def _with_sparse_stats(function, fields):
    @wraps(function)
    def wrapped(batch, *args, **kwargs):
        result = function(_read_row_stats(batch), *args, **kwargs)
        if fields and isinstance(result, (dict, LazyBatch)) and isinstance(result.get(Fields.stats), list):
            result[Fields.stats] = _StatsBatch(result[Fields.stats], fields)
        return result

    return wrapped


def nested_query(root_obj: Union[NestedDatasetDict, NestedDataset, NestedQueryDict], key):
    """
    Find item from a given object, by first checking flatten layer, then
    checking nested layers.

    :param root_obj: the object
    :param key: the stored item to be queried, e.g., "meta" or
        "meta.date"
    :return:
    """
    subkeys = key.split(".")

    tmp = root_obj
    for i in range(len(subkeys)):
        try:
            key_to_query = ".".join(subkeys[i : len(subkeys)])
            if isinstance(tmp, (NestedQueryDict, NestedDataset, NestedDatasetDict)):
                # access field using base_class's func to avoid endless loop
                res = super(type(tmp), tmp).__getitem__(key_to_query)
            elif isinstance(tmp, list):
                # NestedDataset may return multiple rows as list
                res = [nested_query(item, key_to_query) for item in tmp]
            else:
                # NestedQueryDict may return single row
                res = tmp[key_to_query]
            # An exact column match can be null in a sparse row. Do not read its suffix instead.
            return res
        except Exception as outer_get_error:
            exist_in_dict = issubclass(type(tmp), dict) and ".".join(subkeys[i : i + 1]) in tmp
            exist_in_dataset = issubclass(type(tmp), Dataset) and ".".join(subkeys[i : i + 1]) in tmp.features
            if exist_in_dict or exist_in_dataset:
                # dive into next level
                tmp = nested_obj_factory(tmp[".".join(subkeys[i : i + 1])])
            else:
                # Local import to avoid logger being serialized in multiprocessing
                from loguru import logger

                logger.debug(
                    f"cannot find item given key={key} in dataset="
                    f"{root_obj}. For the final caught outer-exception,"
                    f"type is: {type(outer_get_error)}, "
                    f"info is: {outer_get_error}"
                )
                return None

    return None


def add_same_content_to_new_column(sample, new_column_name, initial_value=None):
    """
    A helper function to speed up add_column function. Apply map on this
    function in parallel instead of using add_column.
    :param sample: a single sample to add this new column/field.
    :param new_column_name: the name of this new column/field.
    :param initial_value: the initial value of this new column/field.
    """
    sample[new_column_name] = initial_value
    return sample
