import inspect
import os
import shlex
from dataclasses import dataclass, field
from typing import Any, List, Tuple

import datasets as hf_datasets
import numpy as np
import pyarrow as pa
from datasets import Dataset, Features, concatenate_datasets
from datasets.table import InMemoryTable
from jsonargparse import Namespace
from loguru import logger

from data_juicer.core.data import DJDataset, NestedDataset
from data_juicer.core.data.config_validator import ConfigValidationError
from data_juicer.core.data.data_validator import (
    DataValidationError,
    DataValidatorRegistry,
)
from data_juicer.core.data.load_strategy import DataLoadStrategyRegistry
from data_juicer.utils.config_utils import redact_sensitive_config
from data_juicer.utils.file_utils import is_absolute_path
from data_juicer.utils.sample import random_sample


def deprecated_load_data_np_kwargs(load_data_np, executor_type: str) -> dict:
    """Translate the deprecated ``load_data_np`` run argument into loader kwargs.

    ``load_data_np`` predates the global configuration for loader parallelism and
    is declared on every ``run()`` signature, but only the default executor and
    the Analyzer ever acted on it: ``num_proc`` is read by the ``Default*`` load
    strategies alone, so the Ray executors silently dropped it. The warning says
    which of the two happened, since a caller cannot tell from the argument.

    :param load_data_np: the value received by ``run()``, or None when unset.
    :param executor_type: the type the ``DatasetBuilder`` was created with, which
        is what decides whether ``num_proc`` reaches a load strategy that reads it.
    :return: keyword arguments to forward to ``DatasetBuilder.load_dataset()``.
    """
    if load_data_np is None:
        return {}
    if executor_type == "default":
        logger.warning(
            f"The `load_data_np` argument will be deprecated; loading with "
            f"{load_data_np} processes as requested. Set "
            f"`load_dataset_kwargs.num_proc` in the configuration instead, or "
            f"`np` to load with the same parallelism as processing."
        )
    else:
        logger.warning(
            "The `load_data_np` argument will be deprecated, and the Ray load "
            "strategies have never applied it: read parallelism comes from "
            "`override_num_blocks` and the cluster. Remove the argument."
        )
    return {"num_proc": load_data_np}


def validate_dataset_config(ds_configs):
    """Check the structure shared by dataset builders and recipe preflight."""
    if not isinstance(ds_configs, dict):
        raise ConfigValidationError("Dataset config should be a dictionary")
    if "configs" not in ds_configs:
        raise ConfigValidationError('Dataset config should have a "configs" key', "configs")
    if not isinstance(ds_configs["configs"], list) or len(ds_configs["configs"]) == 0:
        raise ConfigValidationError('Dataset config "configs" should be a non-empty list', "configs")
    if "max_sample_num" in ds_configs and (
        not isinstance(ds_configs["max_sample_num"], int) or ds_configs["max_sample_num"] <= 0
    ):
        raise ConfigValidationError('Dataset config "max_sample_num" should be a positive integer', "max_sample_num")
    for ds_config in ds_configs["configs"]:
        if not isinstance(ds_config, dict):
            raise ConfigValidationError("Dataset configs should be dictionaries")
    types = [ds_config.get("type", None) for ds_config in ds_configs["configs"]]
    if any(kind != types[0] for kind in types):
        raise ConfigValidationError("Mixture of diff types (LOCAL/REMOTE/...) are not supported")
    if types[0] == "remote" and len(ds_configs["configs"]) > 1:
        raise ConfigValidationError("Multiple remote datasets are not supported")


def dataset_source(cfg):
    """Select the input specification using the builder's precedence."""
    for key in ("generated_dataset_config", "dataset_path", "dataset"):
        if getattr(cfg, key, None):
            return key
    return None


def data_backend(executor_type):
    """Partitioned jobs use Ray's dataset readers and exporters."""
    return "ray" if executor_type == "ray_partitioned" else executor_type


def resolve_loader(config, executor_type):
    kind, source = config.get("type"), config.get("source")
    if not isinstance(kind, str) or (source is not None and not isinstance(source, str)):
        raise ValueError("Expected a dataset type and an optional source string.")
    backend = data_backend(executor_type)
    strategy = DataLoadStrategyRegistry.get_strategy_class(backend, kind, source)
    if strategy is None or not strategy.implemented:
        raise ValueError(f"No data load strategy found for {kind} {source} on {backend}")
    return strategy


def resolve_formatter(config):
    from data_juicer.format.formatter import FORMATTERS

    name = config.get("type")
    formatter = FORMATTERS.get(name) if isinstance(name, str) else None
    if formatter is None:
        raise ValueError(f"Unknown formatter {name!r}.")
    kwargs = {key: value for key, value in config.items() if key != "type"}
    inspect.signature(formatter.__init__).bind(None, **kwargs)
    return formatter, kwargs


@dataclass
class DatasetInput:
    """Resolved input components. Construction and I/O remain the builder's responsibility."""

    source: str | None
    validators: list[tuple[type, dict]] = field(default_factory=list)
    loaders: list[tuple[type, dict]] = field(default_factory=list)
    formatter: tuple[type, dict] | None = None
    max_sample_num: int | None = None


def resolve_dataset_input(cfg, executor_type, *, issues=None):
    """Resolve the effective input without loading data. Collect diagnostics or raise the first error."""

    def report(code, path, error):
        if issues is None:
            raise error
        issues.append(dict(code=code, path=path, message=str(error)))

    source = dataset_source(cfg)
    result = DatasetInput(source)
    for i, config in enumerate(getattr(cfg, "validators", None) or []):
        path = f"validators[{i}]"
        try:
            validator = DataValidatorRegistry.resolve(config)
        except ValueError as exc:
            report("unknown_validator", f"{path}.type", exc)
            continue
        try:
            validator.prepare_config(config)
        except (ValueError, TypeError, DataValidationError, AttributeError) as exc:
            report("invalid_parameters", path, exc)
            continue
        result.validators.append((validator, config))

    if source is None:
        return result
    if source == "generated_dataset_config":
        try:
            result.formatter = resolve_formatter(cfg.generated_dataset_config)
        except ValueError as exc:
            report("unknown_formatter", f"{source}.type", exc)
        except TypeError as exc:
            report("invalid_parameters", source, exc)
        return result

    if source == "dataset_path":
        try:
            if issues is not None:
                # The execution filesystem determines whether a path denotes local data or a Hub dataset.
                paths, _ = parse_cli_datapath(cfg.dataset_path)
                if not paths:
                    report("invalid_dataset", source, ValueError("Expected a dataset path."))
                return result
            dataset = rewrite_cli_datapath(cfg.dataset_path)
        except ValueError as exc:
            report("invalid_value", source, exc)
            return result
    else:
        dataset = cfg.dataset
    try:
        validate_dataset_config(dataset)
    except ConfigValidationError as exc:
        path = f"dataset.{exc.field}" if source == "dataset" and exc.field else source
        report("invalid_dataset", path, exc)
        return result

    for i, config in enumerate(dataset["configs"]):
        path = f"dataset.configs[{i}]" if source == "dataset" else source
        try:
            strategy = resolve_loader(config, executor_type)
        except ValueError as exc:
            report("unsupported_dataset", path, exc)
            continue
        try:
            strategy.validate_rules(config, strategy.CONFIG_VALIDATION_RULES)
        except ConfigValidationError as exc:
            report("invalid_dataset", f"{path}.{exc.field}" if source == "dataset" and exc.field else path, exc)
            continue
        result.loaders.append((strategy, config))

    result.max_sample_num = dataset.get("max_sample_num")
    # Without sampling every configured source is loaded. With sampling only
    # the instantiated strategies know the weights that determine the allocation.
    if result.max_sample_num is None and data_backend(executor_type) == "ray" and len(dataset["configs"]) > 1:
        config_path = "dataset.configs" if source == "dataset" else source
        report("unsupported_dataset", config_path, ValueError("Ray setup only supports one dataset now"))
    return result


class DatasetBuilder(object):
    """Build and load the input selected by the recipe."""

    def __init__(self, cfg: Namespace, executor_type: str = "default", *, sample_seed: int | None = None):
        self.cfg = cfg
        self.executor_type = executor_type
        self.sample_seed = sample_seed
        resolved = resolve_dataset_input(cfg, executor_type)
        self.validators = [validator(config) for validator, config in resolved.validators]
        self.use_generated_dataset_config = resolved.source == "generated_dataset_config"
        self.require_dataset_arg = resolved.source is None
        if self.use_generated_dataset_config:
            self.generated_dataset_config = cfg.generated_dataset_config
            self._formatter = resolved.formatter
            return
        if self.require_dataset_arg:
            logger.warning("No dataset configured. Expecting a dataset argument to run().")
            return
        self.load_strategies = [strategy(config, cfg=cfg) for strategy, config in resolved.loaders]
        self.max_sample_num = resolved.max_sample_num
        if self.max_sample_num:
            self.weights = [strategy.weight for strategy in self.load_strategies]
            self.sample_numbers = get_sample_numbers(self.weights, self.max_sample_num)
        else:
            self.weights = [1.0] * len(self.load_strategies)
            self.sample_numbers = [None] * len(self.load_strategies)

    def load_dataset(self, **kwargs) -> DJDataset:
        if self.require_dataset_arg:
            # should not get into this method
            raise ValueError(
                "Unable to load dataset; should have one of "
                "generated_dataset_config, dataset_path, or dataset "
                "in configurations, or pass the `dataset` object through `run`"
                " method"
            )

        # if generated_dataset_config present, prioritize
        if self.use_generated_dataset_config:
            formatter, kwargs = self._formatter
            return formatter(**kwargs).load_dataset()

        # Apply global reader defaults here so execution and analysis share the
        # same loading behavior. Explicit call arguments take precedence.
        if self.executor_type == "default":
            load_kwargs = dict(getattr(self.cfg, "load_dataset_kwargs", None) or {})
        else:
            load_kwargs = {
                "read_options": getattr(self.cfg, "read_options", None),
                "override_num_blocks": getattr(self.cfg, "override_num_blocks", None),
            }
        load_kwargs.update(kwargs)

        # `np` is the global default for loader parallelism, so seed it last and
        # only when nothing more specific asked for a value: the `Default*` load
        # strategies fall back to a single process, not to `np`. Callers keep the
        # final say through an explicit argument, and a recipe can decouple
        # loading from processing through `load_dataset_kwargs.num_proc`.
        if self.executor_type == "default":
            load_kwargs.setdefault("num_proc", getattr(self.cfg, "np", None) or 1)

        _datasets = []
        # load datasets with sample numbers
        for stra, weight, sample_num in zip(self.load_strategies, self.weights, self.sample_numbers):
            # random_sample treats 0 as "unset" and falls back to the raw weight,
            # so a dataset allotted no samples must be skipped, not sampled
            if self.max_sample_num and sample_num <= 0:
                continue

            # load dataset with its load strategy
            dataset = stra.load_data(**load_kwargs)

            # do data validation
            for validator in self.validators:
                validator.validate(dataset)

            # do data sampling, if necessary
            if self.max_sample_num:
                dataset = random_sample(dataset, weight, sample_num, seed=self.sample_seed)

            _datasets.append(dataset)

        # handle data mixture
        if self.executor_type == "default":
            return NestedDataset(_concatenate_datasets_with_alignment(_datasets))
        elif self.executor_type == "ray":
            assert len(_datasets) == 1, "Ray setup only supports one dataset now"
            return _datasets[0]

    @classmethod
    def load_dataset_by_generated_config(cls, generated_dataset_config):
        """
        load dataset by generated config
        """
        formatter, args = resolve_formatter(generated_dataset_config)
        return formatter(**args).load_dataset()


def rewrite_cli_datapath(dataset_path, max_sample_num=None) -> List:
    """
    rewrite the dataset_path from CLI into proper dataset config format
    that is compatible with YAML config style; retrofitting CLI input
    of local files and huggingface path

    :param dataset_path: a dataset file or a dataset dir or a list of
        them, e.g. `<w1> ds1.jsonl <w2> ds2_dir <w3> ds3_file.json`
    :param max_sample_num: the maximum number of samples to load
    :return: list of dataset configs
    """
    paths, weights = parse_cli_datapath(dataset_path)
    ret = {"configs": [], "max_sample_num": max_sample_num} if max_sample_num else {"configs": []}
    for p, w in zip(paths, weights):
        if os.path.isdir(p) or os.path.isfile(p):
            # local files
            ret["configs"].append({"type": "local", "path": p, "weight": w})
        elif not is_absolute_path(p) and not p.startswith(".") and p.count("/") <= 1:
            # remote huggingface, in the type/source form the load strategies
            # are registered under
            ret["configs"].append({"type": "remote", "source": "huggingface", "path": p, "split": "train"})
        else:
            raise ValueError(
                f"Unable to load the dataset from [{redact_sensitive_config(dataset_path)}]. "
                f"Data-Juicer CLI mode only supports local files "
                f"w or w/o weights, or huggingface path"
            )
    return ret


def parse_cli_datapath(dataset_path) -> Tuple[List[str], List[float]]:
    """
    Split every dataset path and its weight.

    :param dataset_path: a dataset file or a dataset dir or a list of
        them, e.g. `<w1> ds1.jsonl <w2> ds2_dir <w3> ds3_file.json`
    :return: list of dataset path and list of weights
    """
    # Handle empty input
    if not dataset_path or not dataset_path.strip():
        return [], []

    # A single existing local path is already resolved by the CLI. Preserve
    # spaces and Windows separators before tokenizing weighted path lists.
    if os.path.exists(dataset_path):
        return [dataset_path], [1.0]

    # Use shlex to properly handle quoted strings
    try:
        lexer = shlex.shlex(dataset_path, posix=True)
        lexer.whitespace_split = True
        lexer.commenters = ""
        if os.name == "nt":
            # On Windows a backslash is a path separator, even in weighted lists.
            lexer.escape = ""
        tokens = list(lexer)
    except ValueError as e:
        raise ValueError(f"Invalid dataset path format: {e}")

    prefixes = []
    weights = []

    for i in range(len(tokens)):
        try:
            value = max(float(tokens[i]), 0.0)
            weights.append(value)
        except:  # noqa: E722
            value = tokens[i].strip()
            # if not set weight, use 1.0 as default
            if i == 0 or len(weights) == len(prefixes):
                weights.append(1.0)
            prefixes.append(value)

    return prefixes, weights


def get_sample_numbers(weights, max_sample_num):
    sample_numbers = [0] * len(weights)

    # Normalize weights
    weights = np.array(weights, dtype=np.float64)
    sum_weights = np.sum(weights)
    assert sum_weights > 0.0
    weights /= sum_weights
    sample_num_per_dataset = [int(np.ceil(max_sample_num * weight)) for weight in weights]

    # Adjust
    acc_sample_numbers = 0
    for i in range(len(sample_num_per_dataset)):
        sample_numbers[i] = min(sample_num_per_dataset[i], max_sample_num - acc_sample_numbers)
        acc_sample_numbers += sample_numbers[i]

    return sample_numbers


def _pick_attrs(obj: Any, names: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(attr for n in names if (attr := getattr(obj, n, None)) is not None)


_PLAIN_HF = _pick_attrs(hf_datasets, ("Value", "List", "LargeList", "Sequence"))
_STR_P = _pick_attrs(pa.types, ("is_string", "is_large_string", "is_string_view"))
_BIN_P = _pick_attrs(pa.types, ("is_binary", "is_large_binary", "is_fixed_size_binary", "is_binary_view"))
_LIST_P = (pa.types.is_list, pa.types.is_large_list, pa.types.is_fixed_size_list)


def _is_scalar_type(dtype: pa.DataType) -> bool:
    return not isinstance(dtype, pa.BaseExtensionType) and not pa.types.is_nested(dtype)


def _has_special_hf_feature(feature: Any) -> bool:
    if isinstance(feature, dict):
        return any(_has_special_hf_feature(v) for v in feature.values())
    if isinstance(feature, _PLAIN_HF):
        inner = getattr(feature, "feature", None)
        return inner is not None and _has_special_hf_feature(inner)
    return True


def _has_string_binary_coercion(src: pa.DataType, dst: pa.DataType) -> bool:
    s1, b1 = any(p(src) for p in _STR_P), any(p(src) for p in _BIN_P)
    s2, b2 = any(p(dst) for p in _STR_P), any(p(dst) for p in _BIN_P)
    if (s1 and b2) or (b1 and s2):
        return True
    fn = _has_string_binary_coercion
    if pa.types.is_struct(src) and pa.types.is_struct(dst):
        return any(fn(src.field(n).type, dst.field(n).type) for n in src.names if n in dst.names)
    if pa.types.is_dictionary(src) and pa.types.is_dictionary(dst):
        return fn(src.value_type, dst.value_type)
    return any(p(src) for p in _LIST_P) and any(p(dst) for p in _LIST_P) and fn(src.value_type, dst.value_type)


def _normalize_null_scalars(array: pa.ChunkedArray) -> pa.ChunkedArray:
    dtype = array.type
    if not len(array):
        return array
    if _is_scalar_type(dtype) and array.null_count == len(array):
        return pa.chunked_array([pa.nulls(len(c)) for c in array.chunks], type=pa.null())
    if pa.types.is_struct(dtype) and dtype.num_fields > 0:
        # Infer nullability across the column, not independently in each chunk.
        # flatten() propagates the parent null mask to the child arrays.
        children = [_normalize_null_scalars(child) for child in array.flatten()]
        fields = [field.with_type(child.type) for field, child in zip(dtype, children)]
        if pa.struct(fields) != dtype:
            return pa.chunked_array(
                [
                    pa.StructArray.from_arrays(
                        [child.chunk(i) for child in children], fields=fields, mask=chunk.is_null()
                    )
                    for i, chunk in enumerate(array.chunks)
                ]
            )
    return array


def _concatenate_datasets_with_alignment(datasets_list: list[Dataset]) -> Dataset:
    """Concatenate local datasets, aligning compatible cross-source schema differences."""
    if len(datasets_list) <= 1 or not all(isinstance(ds, Dataset) for ds in datasets_list):
        return concatenate_datasets(datasets_list)
    try:
        return concatenate_datasets(datasets_list)
    except (ValueError, AttributeError, pa.ArrowInvalid, pa.ArrowTypeError) as exc:
        tokens = ("can't be aligned", "'Value' object has no attribute 'items'")
        if not (isinstance(exc, (pa.ArrowInvalid, pa.ArrowTypeError)) or any(t in str(exc) for t in tokens)):
            raise

    non_empty = [ds for ds in datasets_list if ds.num_rows > 0]
    if len(non_empty) <= 1:
        return non_empty[0] if non_empty else datasets_list[0]

    col_order = list(dict.fromkeys(n for ds in non_empty for n in ds._data.column_names))
    raw_tables = [ds._data.table for ds in non_empty]
    norm_tables = []
    for t in raw_tables:
        cols = [_normalize_null_scalars(t[f.name]) for f in t.schema]
        same = all(c.type == t.schema[i].type for i, c in enumerate(cols))
        norm_tables.append(t if same else pa.table(cols, names=t.column_names))

    def is_untyped(feat: Any, col: pa.ChunkedArray) -> bool:
        if isinstance(feat, _PLAIN_HF) and (getattr(feat, "dtype", None) == "null" or getattr(feat, "feature", None)):
            return getattr(feat, "dtype", None) == "null" or is_untyped(feat.feature, col)
        return not _has_special_hf_feature(feat) and _is_scalar_type(col.type) and col.null_count == len(col)

    preserved: dict[str, Any] = {}
    locked: dict[str, pa.DataType] = {}
    for name in col_order:
        pairs = [
            (ds.features[name], t[name])
            for ds, t in zip(non_empty, norm_tables)
            if name in t.column_names and name in ds.features
        ]
        if not any(_has_special_hf_feature(f) for f, _ in pairs):
            continue
        concrete = [f for f, c in pairs if not is_untyped(f, c)]
        if not concrete or not all(f == concrete[0] for f in concrete):
            raise ValueError(f"Cannot align column {name!r} with conflicting feature definitions.")
        preserved[name] = concrete[0]
        locked[name] = Features({name: concrete[0]}).arrow_schema.field(name).type

    schemas = []
    for t in norm_tables:
        dtypes = [locked.get(n, t.schema.field(n).type if n in t.column_names else pa.null()) for n in col_order]
        schemas.append(pa.schema([pa.field(n, dt) for n, dt in zip(col_order, dtypes)]))
    try:
        unified_schema = pa.unify_schemas(schemas, promote_options="permissive")
    except (pa.ArrowTypeError, pa.ArrowInvalid) as exc:
        raise ValueError(f"Cannot align incompatible schemas across dataset sources: {exc}") from exc

    fn_sb = _has_string_binary_coercion
    if any(fn_sb(f.type, unified_schema.field(f.name).type) for t in norm_tables for f in t.schema):
        raise ValueError("Cannot align incompatible string and binary types without conversion.")

    unified_features = Features.from_arrow_schema(unified_schema)
    unified_features.update(preserved)

    aligned_datasets = []
    for ds, raw_tbl, tbl in zip(non_empty, raw_tables, norm_tables):
        aligned_tbl = tbl
        if not tbl.schema.remove_metadata().equals(unified_schema):
            pfields = [f for f in unified_schema if f.name in tbl.column_names]
            try:
                aligned_tbl = tbl.select([f.name for f in pfields]).cast(pa.schema(pfields))
            except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError) as exc:
                raise ValueError(f"Cannot align column types across dataset sources: {exc}") from exc
            for f in unified_schema:
                if f.name not in tbl.column_names:
                    aligned_tbl = aligned_tbl.append_column(f.name, pa.nulls(len(aligned_tbl), type=f.type))
            aligned_tbl = aligned_tbl.select(unified_schema.names)
        if aligned_tbl is raw_tbl and ds.features == unified_features:
            aligned_datasets.append(ds)
            continue
        info = ds.info.copy()
        info.features = unified_features
        stripped = aligned_tbl.replace_schema_metadata(None)
        aligned_datasets.append(Dataset(InMemoryTable(stripped), info=info, split=ds.split, indices_table=ds._indices))
    return concatenate_datasets(aligned_datasets)
