import copy
from abc import ABCMeta
from collections.abc import Mapping
from functools import cache, wraps

import numpy as np
import pyarrow as pa
from datasets.formatting.formatting import LazyBatch, PythonFormatter

from data_juicer.utils.constant import Fields
from data_juicer.utils.mm_utils import size_to_bytes
from data_juicer.utils.model_utils import free_models
from data_juicer.utils.process_utils import calculate_np
from data_juicer.utils.ray_utils import is_ray_mode
from data_juicer.utils.registry import Registry
from data_juicer.utils.resource_utils import is_cuda_available

from .op_env import (
    OPEnvSpec,
    analyze_lazy_loaded_requirements_for_code_file,
    op_requirements_to_op_env_spec,
)

OPERATORS = Registry("Operators")
UNFORKABLE = Registry("Unforkable")
NON_STATS_FILTERS = Registry("Non-stats Filters")
TAGGING_OPS = Registry("Tagging Operators")
ATTRIBUTION_FILTERS = Registry("Attribution Filters")
DEFAULT_BATCH_SIZE = 1000


@cache
def _empty_stats_scalar():
    from datasets.arrow_writer import ArrowWriter

    # Let the same writer as Dataset.map infer the empty dictionary type.
    # Datasets versions differ in whether they use an empty struct or JSON.
    sink = pa.BufferOutputStream()
    with ArrowWriter(stream=sink) as writer:
        writer.write({Fields.stats: {}})
        writer.finalize()
    with pa.ipc.open_stream(sink.getvalue()) as reader:
        return reader.read_next_batch().column(0)[0]


def convert_list_dict_to_dict_list(samples):
    # reconstruct samples from "list of dicts" to "dict of lists"
    keys = samples[0].keys()
    res_samples = {}
    for key in keys:
        res_samples[key] = [s[key] for s in samples]
    return res_samples


def convert_dict_list_to_list_dict(samples):
    # reconstruct samples from "dict of lists" to "list of dicts"
    reconstructed_samples = []
    keys = list(samples.keys())
    # take any key, since they should be of same length
    for i in range(len(samples[keys[0]])):
        reconstructed_samples.append({key: samples[key][i] for key in samples})
    return reconstructed_samples


def convert_arrow_to_python(method):
    @wraps(method)
    def wrapper(sample, *args, **kwargs):
        if isinstance(sample, pa.Table):
            sample = sample.to_pydict()
        return method(sample, *args, **kwargs)

    return wrapper


def pass_through_untouched_columns(method):
    """Give batched ops the LazyBatch that ``Dataset.map`` gives them locally.

    Input Arrow columns the op neither reads nor writes are returned as they are.
    """

    @wraps(method)
    def wrapper(samples, *args, **kwargs):
        if not isinstance(samples, pa.Table):
            return method(samples, *args, **kwargs)
        result = method(LazyBatch(samples, PythonFormatter()), *args, **kwargs)
        if not isinstance(result, LazyBatch):
            return result
        untouched = result.keys_to_format
        if not untouched:
            return dict(result)
        table = samples.select([name for name in samples.column_names if name in untouched])
        touched = {key: value for key, value in result.data.items() if key not in untouched}
        if touched:
            from ray.data.block import BlockAccessor

            block = BlockAccessor.for_block(BlockAccessor.batch_to_block(touched)).to_arrow()
            for field in block.schema:
                table = table.append_column(field, block[field.name])
        return table.select(list(result))

    return wrapper


def catch_map_batches_exception(method, skip_op_error=False, op_name=None):
    """
    For batched-map sample-level fault tolerance.
    """

    if op_name is None:
        op_name = method.__name__

    @wraps(method)
    @pass_through_untouched_columns
    def wrapper(samples, *args, **kwargs):
        try:
            return method(samples, *args, **kwargs)
        except Exception as e:
            if not skip_op_error:
                raise
            import traceback

            from loguru import logger

            logger.error(f"An error occurred in {op_name}: {e} -- {traceback.format_exc()}")
            ret = {key: [] for key in samples.keys()}
            ret[Fields.stats] = []
            ret[Fields.source_file] = []
            return ret

    return wrapper


def sample_to_dict(sample):
    """
    Convert sample to dict.
    """
    from datasets.formatting.formatting import LazyDict

    if isinstance(sample, dict) or isinstance(sample, LazyDict):
        return sample
    elif isinstance(sample, pa.Table):
        return sample.to_pydict()
    else:
        raise ValueError(f"Unknown sample type: {type(sample)}")


def wrap_mapper_with_tracer(process_method, op_name, text_key, tracer, is_batched_op):
    """
    Wrap a mapper's process method to collect sample-level changes.

    :param process_method: the original process method (single or batched)
    :param op_name: the operator name
    :param text_key: the text key to compare
    :param tracer: the tracer instance
    :param is_batched_op: whether this is a batched operator
    :return: wrapped process method
    """
    from data_juicer.core.tracer import should_trace_op

    if tracer is None or not should_trace_op(tracer, op_name):
        return process_method

    @wraps(process_method)
    def wrapped_process(sample, *args, **kwargs):
        from data_juicer.core.tracer import (
            check_tracer_collect_complete,
            collect_for_mapper,
        )

        # Check if collection is already complete (early exit for performance)
        if check_tracer_collect_complete(tracer, op_name):
            return process_method(sample, *args, **kwargs)

        sample_dict = sample_to_dict(sample)

        if is_batched_op:
            # Batched processing: sample is dict of lists
            import copy

            keys = list(sample_dict.keys())
            num_samples = len(sample_dict[keys[0]])

            # Make a deep copy of original samples for comparison
            original_samples = []
            for i in range(num_samples):
                orig_sample = {key: sample_dict[key][i] for key in keys}
                original_samples.append(copy.deepcopy(orig_sample))

            # Process the batch
            processed_batch = process_method(sample, *args, **kwargs)

            processed_batch_dict = sample_to_dict(processed_batch)

            # Rows can only be paired by position when the op kept the number
            # of rows. An op that splits or drops samples, or a batch emptied
            # by a skipped op error, has no such pairs.
            num_processed = len(next(iter(processed_batch_dict.values()), []))
            if num_processed != num_samples:
                return processed_batch

            # Collect changes for each sample
            for i in range(num_samples):
                if check_tracer_collect_complete(tracer, op_name):
                    break

                orig_sample = original_samples[i]
                proc_sample = {key: processed_batch_dict[key][i] for key in processed_batch_dict.keys()}
                collect_for_mapper(tracer, op_name, orig_sample, proc_sample, text_key)

            return processed_batch
        else:
            # Single sample processing
            import copy

            original_sample_dict = copy.deepcopy(sample_dict)
            processed_sample = process_method(sample, *args, **kwargs)
            processed_sample_dict = sample_to_dict(processed_sample)

            # Collect sample-level change
            if not check_tracer_collect_complete(tracer, op_name):
                collect_for_mapper(tracer, op_name, original_sample_dict, processed_sample_dict, text_key)

            return processed_sample

    return wrapped_process


def wrap_filter_with_tracer(process_method, op_name, tracer, is_batched_op):
    """
    Wrap a filter's process method to collect sample-level changes.

    :param process_method: the original process method (single or batched)
    :param op_name: the operator name
    :param tracer: the tracer instance
    :param is_batched_op: whether this is a batched operator
    :return: wrapped process method
    """
    from data_juicer.core.tracer import should_trace_op

    if tracer is None or not should_trace_op(tracer, op_name):
        return process_method

    @wraps(process_method)
    def wrapped_process(sample, *args, **kwargs):
        from data_juicer.core.tracer import (
            check_tracer_collect_complete,
            collect_for_filter,
        )

        # Check if collection is already complete (early exit for performance)
        if check_tracer_collect_complete(tracer, op_name):
            return process_method(sample, *args, **kwargs)

        if is_batched_op:
            # Batched processing: process returns iterable of booleans
            results = process_method(sample, *args, **kwargs)
            results_list = list(results) if not isinstance(results, (list, tuple)) else results

            # Collect filtered samples
            keys = list(sample.keys())
            num_samples = len(sample[keys[0]])
            for i in range(num_samples):
                if check_tracer_collect_complete(tracer, op_name):
                    break

                should_keep = results_list[i] if i < len(results_list) else True
                if not should_keep:
                    sample_dict = {key: sample[key][i] for key in keys}
                    collect_for_filter(tracer, op_name, sample_dict, should_keep)

            # return the results_list because the map object results
            # has been calculated and empty when getting results_list
            return results_list
        else:
            # Single sample processing
            should_keep = process_method(sample, *args, **kwargs)

            # Collect filtered sample
            if not check_tracer_collect_complete(tracer, op_name) and not should_keep:
                collect_for_filter(tracer, op_name, sample, should_keep)
            return should_keep

    return wrapped_process


def catch_map_single_exception(method, return_sample=True, skip_op_error=False, op_name=None):
    """
    For single-map sample-level fault tolerance.
    The input sample is expected batch_size = 1.
    """

    if op_name is None:
        op_name = method.__name__

    def is_batched(sample):
        val_iter = iter(sample.values())
        first_val = next(val_iter)
        if not isinstance(first_val, list):
            return False
        first_len = len(first_val)
        return all(isinstance(val, list) and len(val) == first_len for val in val_iter)

    @wraps(method)
    @convert_arrow_to_python
    def wrapper(sample, *args, **kwargs):
        if is_batched(sample):
            try:
                sample = convert_dict_list_to_list_dict(sample)[0]
                res = method(sample, *args, **kwargs)
                if return_sample:
                    return convert_list_dict_to_dict_list([res])
                else:
                    return [res]
            except Exception as e:
                if not skip_op_error:
                    raise
                import traceback

                from loguru import logger

                logger.error(f"An error occurred in {op_name}: {e} -- {traceback.format_exc()}")
                ret = {key: [] for key in sample.keys()}
                ret[Fields.stats] = []
                ret[Fields.source_file] = []
                return ret
        else:
            # without fault tolerance
            return method(sample, *args, **kwargs)

    return wrapper


class OPMetaClass(ABCMeta):
    def __call__(cls, *args, **kwargs):
        instance = super().__call__(*args, **kwargs)
        instance._init_args = args
        instance._init_kwargs = kwargs
        return instance


class OP(metaclass=OPMetaClass):
    # the name of this operator. Automatically set by the registry
    _name = ""

    # the accelerator to run this operator. Either "cpu" or "cuda"
    _accelerator = "cpu"

    # whether this operator is a batched operator
    _batched_op = False

    # executor modes this operator supports: "default", "ray", "ray_partitioned"
    _supported_exec_modes = ("default",)

    # Optional data-flow contract used by dependency-aware optimizers.  ``None``
    # means that the operator has not declared its reads/writes; an explicitly
    # empty collection means that it reads/writes no dataset columns.  Nested
    # paths such as ``__dj__meta__.quality_score`` are supported by consumers.
    # Keep these conservative by default so existing and third-party operators
    # are never assumed independent merely because metadata is absent.
    _input_columns = None
    _output_columns = None

    # extra requirements for this operator. Should be:
    #   1. a list of packages
    #   2. a string of the path to the requirements.txt file
    _requirements = None

    # Centralized declaration of all parameters accepted by the OP base class.
    # Format: {param_name: (type_or_None, default_value)}
    # This serves as the authoritative source for:
    #   - preflight parameter name validation
    #   - preflight parameter type checking
    #   - documentation generation
    _BASE_PARAMS = {
        # Data keys
        "text_key": (str, "text"),
        "image_key": (str, "images"),
        "audio_key": (str, "audios"),
        "video_key": (str, "videos"),
        "image_bytes_key": (str, "image_bytes"),
        "system_key": (str, "system"),
        "instruction_key": (str, "instruction"),
        "prompt_key": (str, "prompt"),
        "query_key": (str, "query"),
        "response_key": (str, "response"),
        "history_key": (str, "history"),
        "index_key": (None, None),
        "work_dir": (None, None),
        "input_columns": (None, None),
        "output_columns": (None, None),
        # Behavior control
        "skip_op_error": (bool, False),
        "adaptive_batching": (bool, None),
        "auto_op_parallelism": (bool, True),
        "batch_mode": (None, None),
        "accelerator": (None, None),
        "batch_size": (int, DEFAULT_BATCH_SIZE),
        "num_proc": (None, None),
        "turbo": (bool, False),
        # Resource declarations
        "cpu_required": (None, None),
        "gpu_required": (None, None),
        "mem_required": (None, None),
        "num_cpus": (None, None),
        "num_gpus": (None, None),
        "memory": (None, None),
        "runtime_env": (None, None),
        "ray_execution_mode": (None, None),
    }

    # Attributes excluded from cache fingerprinting only (not from
    # pickling/dill serialization).  These do not affect data
    # transformation output, so they must not contribute to cache keys.
    # Only ``work_dir`` actually poisons caches (contains a per-run UUID);
    # the others are included defensively since they are execution-policy
    # settings that should not invalidate cached results.
    _NON_FINGERPRINT_ATTRS = frozenset(
        {
            # root cause: contains a per-run UUID via job_id
            "work_dir",
            # raw constructor args stashed by OPMetaClass for Ray actor
            # reconstruction — the kwargs dict embeds work_dir
            "_init_args",
            "_init_kwargs",
            "_elastic_juicer_stage_identity",
        }
    )

    def _fingerprint_bytes(self):
        """Return deterministic bytes for cache-key hashing.

        Unlike ``dill.dumps(self)`` (which honours ``__getstate__`` and is
        also used for worker serialization), this method is called *only*
        by ``Hasher`` when computing dataset fingerprints.  It strips
        attributes listed in ``_NON_FINGERPRINT_ATTRS`` so that
        execution-only values (e.g. the per-run ``work_dir``) do not
        poison the cache.  Callable attributes (bound/wrapped methods like
        ``process``, ``compute_stats``) are also excluded because they
        close over ``self`` and would re-introduce the excluded attrs.

        Nested OP instances (e.g. ``FusedFilter.fused_filters``) are
        recursively fingerprinted via their own ``_fingerprint_bytes``
        so that their ``work_dir`` is also excluded.
        """
        import dill

        def _sanitize(v):
            """Recursively replace OP instances with their fingerprint bytes."""
            if isinstance(v, OP) and hasattr(v, "_fingerprint_bytes"):
                return v._fingerprint_bytes()
            if isinstance(v, (list, tuple)):
                converted = [_sanitize(item) for item in v]
                return type(v)(converted)
            return v

        def _sanitize_recipe(recipe):
            # Loaded operators retain {name: arguments} for checkpoints.
            # A fused operator retains a sequence of those recipe entries.
            if not isinstance(recipe, Mapping):
                return recipe
            sanitized = {}
            for name, arguments in recipe.items():
                if isinstance(arguments, Mapping):
                    arguments = {key: value for key, value in arguments.items() if key != "work_dir"}
                elif isinstance(arguments, (list, tuple)):
                    arguments = type(arguments)(_sanitize_recipe(child) for child in arguments)
                sanitized[name] = arguments
            return sanitized

        state = {}
        for k, v in self.__dict__.items():
            if k in self._NON_FINGERPRINT_ATTRS or callable(v):
                continue
            state[k] = _sanitize_recipe(v) if k == "_op_cfg" else _sanitize(v)
        return dill.dumps(state)

    def __init__(self, *args, **kwargs):
        """
        Base class of operators.

        :param text_key: the key name of field that stores sample texts
            to be processed.
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        :param prompt_key: the key name of the field that stores prompts
        :param system_key: the key name of field that stores system prompts
        :param instruction_key: the key name of field that stores instruction
        :param index_key: the key name of field that stores index
        :param batch_size: the batch size for processing
        :param work_dir: the working directory for this operator
        :param input_columns: optional input-column contract for dependency-aware planning
        :param output_columns: optional output-column contract for dependency-aware planning
        :param skip_op_error: whether to skip the error when processing samples

        :param adaptive_batching: override adaptive batching for this operator
        :param auto_op_parallelism: enable automatic operator parallelism
        :param batch_mode: override whether the operator processes samples in batches
        :param accelerator: override the operator's preferred accelerator
        :param num_proc: number of worker processes for this operator
        :param turbo: enable the operator's turbo processing mode
        :param cpu_required: CPU resource requirement per worker
        :param gpu_required: GPU resource requirement per worker
        :param mem_required: memory requirement per worker
        :param num_cpus: number of CPUs required for this operator, only used when
            running in Ray mode
        :param num_gpus: number of GPUs required for this operator, only used when
            running in Ray mode
        :param memory: memory size required for this operator, only used when
            running in Ray mode
        :param runtime_env: runtime environment for this operator, only used when
            running in Ray mode. More details can be found in Ray documentation.
        :param ray_execution_mode: execution mode in Ray, can be "actor" or "task" or None,
            if None, the "actor" mode is used when the operator is a CUDA operator,
            and the "task" mode is used if the operator is a CPU operator.

        """
        # init data keys
        self.text_key = kwargs.get("text_key", "text")
        self.image_key = kwargs.get("image_key", "images")
        self.audio_key = kwargs.get("audio_key", "audios")
        self.video_key = kwargs.get("video_key", "videos")

        # extra mm bytes keys
        self.image_bytes_key = kwargs.get("image_bytes_key", "image_bytes")

        self.system_key = kwargs.get("system_key", "system")
        self.instruction_key = kwargs.get("instruction_key", "instruction")
        self.prompt_key = kwargs.get("prompt_key", "prompt")
        self.query_key = kwargs.get("query_key", "query")
        self.response_key = kwargs.get("response_key", "response")
        self.history_key = kwargs.get("history_key", "history")

        self.index_key = kwargs.get("index_key", None)
        self.work_dir = kwargs.get("work_dir", None)

        # A recipe can provide the same dependency contract as class-level
        # declarations without requiring changes to a custom operator module.
        # Preserve a class declaration when the corresponding recipe option is
        # omitted.  Strings represent one column rather than an iterable of
        # characters.
        if "input_columns" in kwargs:
            value = kwargs["input_columns"]
            self._input_columns = [value] if isinstance(value, str) else value
        if "output_columns" in kwargs:
            value = kwargs["output_columns"]
            self._output_columns = [value] if isinstance(value, str) else value

        # for unittest, do not skip the error.
        # It would be set to be True in config init.
        self.skip_op_error = kwargs.get("skip_op_error", False)
        self.adaptive_batching = kwargs.get("adaptive_batching", None)
        if self.adaptive_batching is not None and not isinstance(self.adaptive_batching, bool):
            raise TypeError("adaptive_batching must be a boolean or None")
        self.auto_op_parallelism = kwargs.get("auto_op_parallelism", True)

        # whether to enable batch processing
        self.batch_mode = kwargs.get("batch_mode", None)

        # whether the model can be accelerated using cuda
        _accelerator = kwargs.get("accelerator", None)
        if _accelerator is not None:
            self.accelerator = _accelerator
        else:
            self.accelerator = self._accelerator

        if self.accelerator == "cuda":
            self.batch_size = kwargs.get("batch_size", 10)
        else:
            self.batch_size = kwargs.get("batch_size", DEFAULT_BATCH_SIZE)

        # parameters to determine the number of procs for this op
        if not self.auto_op_parallelism:
            self.num_proc = kwargs.get("num_proc", None)
        else:
            self.num_proc = kwargs.get("num_proc", -1)  # -1 means automatic calculation of concurrency

        self.cpu_required = kwargs.get("cpu_required", None)
        self.gpu_required = kwargs.get("gpu_required", None)
        self.mem_required = kwargs.get("mem_required", None)
        if isinstance(self.mem_required, str):
            self.mem_required = size_to_bytes(self.mem_required) / 1024**3

        self.num_cpus = kwargs.get("num_cpus", None)
        self.num_gpus = kwargs.get("num_gpus", None)
        self.memory = kwargs.get("memory", None)
        if self.memory and isinstance(self.memory, str):
            self.memory = size_to_bytes(self.memory) / 1024**3
        # Optional[Union[Dict[str, Any], "RuntimeEnv"]]
        self.runtime_env = kwargs.get("runtime_env", None)
        self.ray_execution_mode = kwargs.get("ray_execution_mode", None)
        assert self.ray_execution_mode in [None, "actor", "task"]

        # Local import to avoid logger being serialized in multiprocessing
        from loguru import logger

        if self.cpu_required:
            logger.warning(
                "The argument ``cpu_required`` will be deprecated. Please specify argument ``num_cpus`` instead."
            )
            if self.num_cpus is None:
                self.num_cpus = self.cpu_required
        if self.gpu_required:
            logger.warning(
                "The argument ``gpu_required`` will be deprecated. Please specify argument ``num_gpus`` instead."
            )
            if self.num_gpus is None:
                self.num_gpus = self.gpu_required
        if self.mem_required:
            logger.warning(
                "The argument ``mem_required`` will be deprecated. Please specify argument ``memory`` instead."
            )
            if self.memory is None:
                self.memory = self.mem_required

        self.turbo = kwargs.get("turbo", False)

        # nested wrappers
        from data_juicer.core.data import wrap_func_with_nested_access

        for name in ["process", "compute_stats", "compute_hash"]:
            method = getattr(self, name, None)
            if method and callable(method):
                setattr(self, f"_{name}", method)
                method = wrap_func_with_nested_access(method)
                setattr(self, name, method)

    @classmethod
    def _infer_requirements(cls):
        import inspect

        return analyze_lazy_loaded_requirements_for_code_file(inspect.getfile(cls), include_optional_imports=True)

    def get_env_spec(self) -> OPEnvSpec:
        return op_requirements_to_op_env_spec(self._name, self._requirements, self._infer_requirements())

    def use_auto_proc(self):
        if is_ray_mode() and not self.use_ray_actor():  # ray task
            return self.num_proc == -1
        else:
            return not self.num_proc or self.num_proc == -1

    def is_batched_op(self):
        if self.batch_mode is not None:
            if not self.batch_mode and self._batched_op:
                raise ValueError(
                    f"Op [{self._name}] is implemented as a batched op, " f"but batch_mode is set to False."
                )
            return self._batched_op or self.batch_mode
        return self._batched_op

    def use_ray_actor(self):
        if self.ray_execution_mode:
            return self.ray_execution_mode == "actor"

        return self.use_cuda()

    def process(self, *args, **kwargs):
        raise NotImplementedError

    def use_cuda(self):
        return self.accelerator == "cuda" and is_cuda_available()

    def runtime_np(self):
        # Local import to avoid logger being serialized in multiprocessing
        from loguru import logger

        if self.auto_op_parallelism:
            op_proc = calculate_np(self._name, self.memory, self.num_cpus or 1, self.use_cuda(), self.num_gpus)
            if not self.use_auto_proc():
                op_proc = min(op_proc, self.num_proc)
        else:
            op_proc = self.num_proc

        logger.debug(f"Op [{self._name}] running with number of procs:{op_proc}")
        return op_proc

    def remove_extra_parameters(self, param_dict, keys=None):
        """
        at the beginning of the init of the mapper op, call
        self.remove_extra_parameters(locals())
        to get the init parameter dict of the op for convenience

        """
        if keys is None:
            param_dict = {k: v for k, v in param_dict.items() if not k.startswith("_")}
            param_dict.pop("self", None)
        else:
            param_dict = {k: v for k, v in param_dict.items() if k not in keys}
        return param_dict

    def add_parameters(self, init_parameter_dict, **extra_param_dict):
        """
        add parameters for each sample, need to keep extra_param_dict
        and init_parameter_dict unchanged.
        """
        related_parameters = copy.deepcopy(init_parameter_dict)
        related_parameters.update(extra_param_dict)
        return related_parameters

    def run(self, dataset):
        from data_juicer.core.data import NestedDataset

        if not isinstance(dataset, NestedDataset):
            dataset = NestedDataset(dataset)
        # add meta field for OPs that produce tags
        from data_juicer.core.data import add_same_content_to_new_column

        if self._name in TAGGING_OPS.modules and Fields.meta not in dataset.features:
            dataset = dataset.map(
                add_same_content_to_new_column,
                fn_kwargs={"new_column_name": Fields.meta, "initial_value": {}},
                num_proc=self.runtime_np(),
                batch_size=self.batch_size,
                desc="Adding new column for meta",
            )
        # add stats field for Filters that produce stats
        if (
            isinstance(self, Filter)
            and self._name not in NON_STATS_FILTERS.modules
            and Fields.stats not in dataset.features
        ):
            dataset_format = dataset.format
            if (
                dataset.num_rows
                and dataset._indices is None
                and dataset_format["type"] is None
                and dataset_format["columns"] == dataset.column_names
            ):
                dataset = dataset.add_column(Fields.stats, pa.repeat(_empty_stats_scalar(), dataset.num_rows))
            else:
                dataset = dataset.map(
                    add_same_content_to_new_column,
                    fn_kwargs={"new_column_name": Fields.stats, "initial_value": {}},
                    num_proc=self.runtime_np(),
                    batch_size=self.batch_size,
                    desc="Adding new column for stats",
                )
        if self.index_key is not None and self.index_key not in dataset.features:

            def add_index(sample, idx):
                sample[self.index_key] = idx
                return sample

            dataset = dataset.map(add_index, with_indices=True)

        return dataset

    def empty_history(self):
        if is_ray_mode():
            return []

        return np.empty((0, 0), dtype=str)


class Mapper(OP):
    # Opt-in contract: row/order preserving, slice independent and retry safe.
    _supports_adaptive_batching = False
    # Output features may depend on types that are absent from individual Ray blocks.
    _requires_shared_arrow_schema = False

    _supported_exec_modes = ("default", "ray", "ray_partitioned")

    def __init__(self, *args, **kwargs):
        """
        Base class that conducts data editing.

        :param text_key: the key name of field that stores sample texts
            to be processed.
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        """
        super(Mapper, self).__init__(*args, **kwargs)

        # runtime wrappers
        if self.is_batched_op():
            self.process = catch_map_batches_exception(
                self.process_batched, skip_op_error=self.skip_op_error, op_name=self._name
            )
        else:
            self.process = catch_map_single_exception(
                self.process_single, skip_op_error=self.skip_op_error, op_name=self._name
            )
        if self._declares_output_features():
            self.process = self._preserve_arrow_schema(self.process)

    def _preserve_arrow_schema(self, process):
        @wraps(process)
        def wrapped(sample, *args, _output_schema=None, **kwargs):
            if not isinstance(sample, pa.Table):
                return process(sample, *args, **kwargs)

            schema = _output_schema if _output_schema is not None else self._get_arrow_output_schema(sample.schema)
            if schema is None:
                return process(sample, *args, **kwargs)
            if sample.num_rows == 0:
                return schema.empty_table()
            return self._arrow_result(process(sample, *args, **kwargs), schema)

        return wrapped

    @staticmethod
    def _arrow_result(result, schema):
        if isinstance(result, pa.Table):
            result = dict(zip(result.column_names, result.columns))
        num_rows = len(next(iter(result.values()), []))
        if num_rows == 0:
            return schema.empty_table()
        columns = {name: result[name] if name in result else pa.nulls(num_rows) for name in schema.names}
        return pa.Table.from_pydict(columns, schema=schema)

    def _declares_output_features(self):
        return type(self)._get_output_features is not Mapper._get_output_features

    def _get_arrow_output_schema(self, input_schema):
        from datasets import Features

        output_features = self._get_output_features(Features.from_arrow_schema(input_schema))
        if not output_features:
            return None
        fields = {field.name: field for field in input_schema}
        fields.update({field.name: field for field in Features(output_features).arrow_schema})
        return pa.schema(fields.values())

    # set the process method is not allowed to be overridden
    @classmethod
    def __init_subclass__(cls, **kwargs):
        not_allowed_list = ["process"]
        for method_name in not_allowed_list:
            if method_name in cls.__dict__:
                raise TypeError(
                    f"Method {method_name} cannot be overridden by subclass "
                    f"{cls.__name__}. Please implement {method_name}_single "
                    f"or {method_name}_batched."
                )

    def __call__(self, *args, **kwargs):
        return self.process(*args, **kwargs)

    def process_batched(self, samples, *args, **kwargs):
        keys = samples.keys()
        first_key = next(iter(keys))
        num_samples = len(samples[first_key])

        if getattr(self, "drop_text", False):
            # Rebuild the columns so fields removed by process_single stay removed.
            # Some rows can retain a parent field that other rows no longer need.
            processed_samples = [
                self.process_single({key: samples[key][i] for key in keys}, *args, **kwargs) for i in range(num_samples)
            ]
            if not processed_samples:
                return {key: [] for key in keys}
            output_keys = dict.fromkeys(key for row in processed_samples for key in row)
            return {key: [row.get(key) for row in processed_samples] for key in output_keys}

        new_keys = {}
        for i in range(num_samples):
            this_sample = {key: samples[key][i] for key in keys}
            res_sample = self.process_single(this_sample, *args, **kwargs)
            res_keys = res_sample.keys()
            for key in res_keys:
                if key not in keys:
                    if key not in new_keys:
                        new_keys.update({key: []})
                    new_keys[key].append(res_sample[key])
                else:
                    samples[key][i] = res_sample[key]

        for k, v in new_keys.items():
            samples[k] = v

        return samples

    def process_single(self, sample):
        """
        For sample level, sample --> sample

        :param sample: sample to process
        :return: processed sample
        """
        raise NotImplementedError

    def _get_output_features(self, input_features):
        """Return features for columns the mapper adds or replaces."""
        return {}

    def run(self, dataset, *, exporter=None, tracer=None):
        dataset = super(Mapper, self).run(dataset)
        source_features = dataset.features if getattr(self, "drop_text", False) else None
        map_kwargs = {}
        if self._declares_output_features():
            features = dataset.features
            output_features = self._get_output_features(features)
            if output_features:
                features.update(output_features)
                map_kwargs["features"] = features

        # Wrap process method with tracer for sample-level collection
        from data_juicer.core.tracer import should_trace_op

        original_process = None
        if tracer and should_trace_op(tracer, self._name):
            # Store original process method
            original_process = self.process
            # Wrap with tracer
            self.process = wrap_mapper_with_tracer(
                original_process, self._name, self.text_key, tracer, self.is_batched_op()
            )

        try:
            new_dataset = dataset.map(
                self.process,
                num_proc=self.runtime_np(),
                with_rank=self.use_cuda(),
                batch_size=self.batch_size,
                desc=self._name + "_process",
                **map_kwargs,
            )
        finally:
            # Restore original process method
            if tracer and should_trace_op(tracer, self._name) and original_process:
                self.process = original_process

        free_models()
        if source_features is not None:
            from data_juicer.utils.text_field_utils import remove_text_from_dataset

            # Keep the original path when a literal dotted key was already removed.
            new_dataset = remove_text_from_dataset(new_dataset, self.text_key, source_features)
        return new_dataset


class Filter(OP):
    _supported_exec_modes = ("default", "ray", "ray_partitioned")

    _BASE_PARAMS = {
        **OP._BASE_PARAMS,
        "stats_export_path": (None, None),
        "min_closed_interval": (bool, True),
        "max_closed_interval": (bool, True),
        "reversed_range": (bool, False),
    }

    def __init__(self, *args, **kwargs):
        """
        Base class that removes specific info.

        :param text_key: the key name of field that stores sample texts
            to be processed
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses

        :param min_closed_interval: whether the min_val of the specified filter range is a closed interval. It's True
            by default.
        :param max_closed_interval: whether the max_val of the specified filter range is a closed interval. It's True
            by default.
        :param reversed_range: whether to reverse the target range [min_val, max_val] to (-∞, min_val) or (max_val, +∞).
            It's False by default.
        """
        super(Filter, self).__init__(*args, **kwargs)
        self.stats_export_path = kwargs.get("stats_export_path", None)

        # filter strategy related
        self.min_closed_interval = kwargs.get("min_closed_interval", True)
        self.max_closed_interval = kwargs.get("max_closed_interval", True)
        self.reversed_range = kwargs.get("reversed_range", False)
        if self.reversed_range:
            self.min_closed_interval = not self.min_closed_interval
            self.max_closed_interval = not self.max_closed_interval

        # runtime wrappers
        if self.is_batched_op():
            self.compute_stats = catch_map_batches_exception(
                self.compute_stats_batched, skip_op_error=self.skip_op_error, op_name=self._name
            )
            self.process = catch_map_batches_exception(
                self.process_batched, skip_op_error=self.skip_op_error, op_name=self._name
            )
        else:
            self.compute_stats = catch_map_single_exception(
                self.compute_stats_single, skip_op_error=self.skip_op_error, op_name=self._name
            )
            self.process = catch_map_single_exception(
                self.process_single, return_sample=False, skip_op_error=self.skip_op_error, op_name=self._name
            )

    # set the process method is not allowed to be overridden
    @classmethod
    def __init_subclass__(cls, **kwargs):
        not_allowed_list = ["compute_stats", "process"]
        for method_name in not_allowed_list:
            if method_name in cls.__dict__:
                raise TypeError(
                    f"Method {method_name} cannot be overridden by subclass "
                    f"{cls.__name__}. Please implement {method_name}_single "
                    f"or {method_name}_batched."
                )

    def __call__(self, *args, **kwargs):
        return self.compute_stats(*args, **kwargs)

    def get_keep_boolean(self, val, min_val=None, max_val=None):
        res_bool = True
        if min_val is not None:
            res_bool = res_bool and (val >= min_val if self.min_closed_interval else val > min_val)
        if max_val is not None:
            res_bool = res_bool and (val <= max_val if self.max_closed_interval else val < max_val)
        if self.reversed_range:
            res_bool = not res_bool
        return res_bool

    def compute_stats_batched(self, samples, *args, **kwargs):
        keys = samples.keys()
        num_samples = len(samples[Fields.stats])
        for i in range(num_samples):
            this_sample = {key: samples[key][i] for key in keys}
            res_sample = self.compute_stats_single(this_sample, *args, **kwargs)
            samples[Fields.stats][i] = res_sample[Fields.stats]
            if "context" in kwargs and kwargs["context"]:
                samples[Fields.context][i] = res_sample[Fields.context]

        return samples

    def process_batched(self, samples):
        return map(lambda stat: self.process_single({Fields.stats: stat}), samples[Fields.stats])

    def compute_stats_single(self, sample, context=False):
        """
        Compute stats for the sample which is used as a metric to decide
        whether to filter this sample.

        :param sample: input sample.
        :param context: whether to store context information of intermediate
            vars in the sample temporarily.
        :return: sample with computed stats
        """
        raise NotImplementedError

    def process_single(self, sample):
        """
        For sample level, sample --> Boolean.

        :param sample: sample to decide whether to filter
        :return: true for keeping and false for filtering
        """
        raise NotImplementedError

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        dataset = super(Filter, self).run(dataset)
        new_dataset = dataset.map(
            self.compute_stats,
            num_proc=self.runtime_np(),
            with_rank=self.use_cuda(),
            batch_size=self.batch_size,
            desc=self._name + "_compute_stats",
        )
        if exporter and self.stats_export_path is not None:
            exporter.export_compute_stats(new_dataset, self.stats_export_path)
        if reduce:
            # Wrap process method with tracer for sample-level collection
            from data_juicer.core.tracer import should_trace_op

            original_process = None
            if tracer and should_trace_op(tracer, self._name):
                # Store original process method
                original_process = self.process
                # Wrap with tracer
                self.process = wrap_filter_with_tracer(original_process, self._name, tracer, self.is_batched_op())

            try:
                new_dataset = new_dataset.filter(
                    self.process, num_proc=self.runtime_np(), batch_size=self.batch_size, desc=self._name + "_process"
                )
            finally:
                # Restore original process method
                if tracer and should_trace_op(tracer, self._name) and original_process:
                    self.process = original_process

        free_models()
        return new_dataset


def produces_stats(op):
    """Apply the same filter selection to registered classes and runtime instances."""
    cls = op if isinstance(op, type) else type(op)
    return issubclass(cls, Filter) and op._name not in NON_STATS_FILTERS.modules


def produces_meta(op):
    """Fused instances can contain tagging operators even when the wrapper is unregistered."""
    return op._name in TAGGING_OPS.modules or getattr(op, "_contains_tagging_ops", False)


class Deduplicator(OP):
    _supported_exec_modes = ("default",)
    _inline_single_cpu_hash = False

    def __init__(self, *args, **kwargs):
        """
        Base class that conducts deduplication.

        :param text_key: the key name of field that stores sample texts
            to be processed
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        """
        super(Deduplicator, self).__init__(*args, **kwargs)

        # runtime wrappers
        if self.is_batched_op():
            self.compute_hash = catch_map_batches_exception(
                self.compute_hash, skip_op_error=self.skip_op_error, op_name=self._name
            )
        else:
            self.compute_hash = catch_map_single_exception(
                self.compute_hash, skip_op_error=self.skip_op_error, op_name=self._name
            )

    def compute_hash(self, sample):
        """
        Compute hash values for the sample.

        :param sample: input sample
        :return: sample with computed hash value.
        """
        raise NotImplementedError

    def process(self, dataset, show_num=0):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :return: deduplicated dataset and the sampled duplicate pairs.
        """
        raise NotImplementedError

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        dataset = super(Deduplicator, self).run(dataset)
        num_proc = self.runtime_np()
        use_cuda = self.use_cuda()
        if self._inline_single_cpu_hash and num_proc == 1 and not use_cuda and not dataset.cache_files:
            # Avoid transferring the in-memory Arrow table to a single worker.
            num_proc = None
        new_dataset = dataset.map(
            self.compute_hash, num_proc=num_proc, with_rank=use_cuda, desc=self._name + "_compute_hash"
        )
        if reduce:
            show_num = tracer.show_num if tracer else 0
            new_dataset, dup_pairs = self.process(new_dataset, show_num)
            if tracer:
                tracer.trace_deduplicator(self._name, dup_pairs)
        free_models()
        return new_dataset


class Selector(OP):
    def __init__(self, *args, **kwargs):
        """
        Base class that conducts selection in dataset-level.

        :param text_key: the key name of field that stores sample texts
            to be processed
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        """
        super(Selector, self).__init__(*args, **kwargs)

    def process(self, dataset):
        """
        Dataset --> dataset.

        :param dataset: input dataset
        :return: selected dataset.
        """
        raise NotImplementedError

    def run(self, dataset, *, exporter=None, tracer=None):
        dataset = super(Selector, self).run(dataset)
        new_dataset = self.process(dataset)
        if tracer:
            from loguru import logger

            logger.warning("Selector OPs are not supported for tracing for now.")
        free_models()
        return new_dataset


class Grouper(OP):
    def __init__(self, *args, **kwargs):
        """
        Base class that group samples.

        :param text_key: the key name of field that stores sample texts
            to be processed
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        """
        super(Grouper, self).__init__(*args, **kwargs)

    def process(self, dataset):
        """
        Dataset --> dataset.

        :param dataset: input dataset
        :return: dataset of batched samples.
        """
        raise NotImplementedError

    def run(self, dataset, *, exporter=None, tracer=None):
        dataset = super(Grouper, self).run(dataset)
        batched_samples = self.process(dataset)
        from data_juicer.core.data import NestedDataset

        new_dataset = NestedDataset.from_list(batched_samples)
        if tracer:
            from loguru import logger

            logger.warning("Grouper OPs are not supported for tracing for now.")
        free_models()
        return new_dataset


class Aggregator(OP):
    def __init__(self, *args, **kwargs):
        """
        Base class that group samples.

        :param text_key: the key name of field that stores sample texts
            to be processed
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        """
        super(Aggregator, self).__init__(*args, **kwargs)
        self.process = catch_map_single_exception(
            self.process_single, skip_op_error=self.skip_op_error, op_name=self._name
        )

    def process_single(self, sample):
        """
        For sample level, batched sample --> sample,
        the input must be the output of some Grouper OP.

        :param sample: batched sample to aggregate
        :return: aggregated sample
        """
        raise NotImplementedError

    def run(self, dataset, *, exporter=None, tracer=None):
        dataset = super(Aggregator, self).run(dataset)
        # add batched meta field for OPs that produce aggregations
        if Fields.batch_meta not in dataset.features:
            from data_juicer.core.data import add_same_content_to_new_column

            dataset = dataset.map(
                add_same_content_to_new_column,
                fn_kwargs={"new_column_name": Fields.batch_meta, "initial_value": {}},
                num_proc=self.runtime_np(),
                batch_size=self.batch_size,
                desc="Adding new column for aggregation",
            )
        new_dataset = dataset.map(
            self.process,
            num_proc=self.runtime_np(),
            with_rank=self.use_cuda(),
            batch_size=self.batch_size,
            desc=self._name + "_process",
        )
        if tracer:
            from loguru import logger

            logger.warning("Aggregator OPs are not supported for tracing for now.")
        free_models()
        return new_dataset


class Pipeline(OP):
    """Base class for Operators that represent a data processing pipeline."""

    _supported_exec_modes = ("default", "ray", "ray_partitioned")

    def __init__(self, *args, **kwargs):
        """
        Base class of operators.

        :param text_key: the key name of field that stores sample texts
            to be processed.
        :param image_key: the key name of field that stores sample image list
            to be processed
        :param audio_key: the key name of field that stores sample audio list
            to be processed
        :param video_key: the key name of field that stores sample video list
            to be processed
        :param image_bytes_key: the key name of field that stores sample image bytes list
            to be processed
        :param query_key: the key name of field that stores sample queries
        :param response_key: the key name of field that stores responses
        :param history_key: the key name of field that stores history of
            queries and responses
        :param index_key: index the samples before process if not None
        :param batch_size: the batch size for processing
        """
        super(Pipeline, self).__init__(*args, **kwargs)

    def run(self, dataset):
        raise NotImplementedError
