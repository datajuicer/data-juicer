import inspect
import os
import shlex
from dataclasses import dataclass, field
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from datasets import concatenate_datasets
from jsonargparse import Namespace
from loguru import logger

from data_juicer.core.data import DJDataset, NestedDataset
from data_juicer.core.data.config_validator import ConfigValidationError
from data_juicer.core.data.data_validator import DataValidationError, DataValidatorRegistry
from data_juicer.core.data.load_strategy import DataLoadStrategyRegistry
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


def resolve_loader(config, executor_type):
    kind, source = config.get("type"), config.get("source")
    if not isinstance(kind, str) or (source is not None and not isinstance(source, str)):
        raise ValueError("Expected a dataset type and an optional source string.")
    backend = "ray" if executor_type == "ray_partitioned" else executor_type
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
    sample_numbers: list[int | None] = field(default_factory=list)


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
            dataset = rewrite_cli_datapath(cfg.dataset_path, allow_missing_local=issues is not None)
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
    config_path = "dataset.configs" if source == "dataset" else source
    try:
        counts = dataset_sample_numbers(dataset)
    except ValueError as exc:
        report("invalid_combination", config_path, exc)
        return result
    result.sample_numbers = counts if counts is not None else [None] * len(dataset["configs"])
    # Sources assigned zero samples are skipped by the loader.
    if executor_type in ("ray", "ray_partitioned") and sum(n != 0 for n in result.sample_numbers) > 1:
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
        self.sample_numbers = resolved.sample_numbers
        self.weights = [s.weight if self.max_sample_num else 1.0 for s in self.load_strategies]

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
            return NestedDataset(concatenate_datasets(_datasets))
        elif self.executor_type == "ray":
            return _datasets[0]

    @classmethod
    def load_dataset_by_generated_config(cls, generated_dataset_config):
        """
        load dataset by generated config
        """
        formatter, args = resolve_formatter(generated_dataset_config)
        return formatter(**args).load_dataset()


def rewrite_cli_datapath(dataset_path, max_sample_num=None, *, allow_missing_local=False) -> List:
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
        elif allow_missing_local and "://" not in p:
            # An explicitly local path may be mounted only in the execution environment.
            ret["configs"].append({"type": "local", "path": p, "weight": w})
        else:
            raise ValueError(
                f"Unable to load the dataset from [{dataset_path}]. "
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


def dataset_sample_numbers(dataset):
    # Structural errors are reported by validate_dataset_config.
    if not isinstance(dataset, dict):
        return
    limit = dataset.get("max_sample_num")
    sources = dataset.get("configs")
    if not isinstance(limit, int) or limit <= 0:
        return
    if isinstance(sources, list) and sources and all(isinstance(source, dict) for source in sources):
        return get_sample_numbers([source.get("weight", 1.0) for source in sources], limit)


def get_sample_numbers(weights, max_sample_num):
    try:
        weights = tuple(float(weight) for weight in weights)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("dataset.configs: sampling weights must be numeric") from exc
    return list(_sample_counts(weights, max_sample_num))


@lru_cache(maxsize=32)
def _sample_counts(weights, max_sample_num):
    """Reuse the immutable allocation for identical weights and sample limit."""
    sample_numbers = [0] * len(weights)

    # Normalize weights
    weights = np.array(weights, dtype=np.float64)
    sum_weights = np.sum(weights)
    if not np.isfinite(sum_weights) or sum_weights <= 0 or (weights < 0).any():
        raise ValueError("dataset.configs: sampling weights must be finite, non-negative, and have a positive sum")
    weights /= sum_weights
    sample_num_per_dataset = [int(np.ceil(max_sample_num * weight)) for weight in weights]

    # Adjust
    acc_sample_numbers = 0
    for i in range(len(sample_num_per_dataset)):
        sample_numbers[i] = min(sample_num_per_dataset[i], max_sample_num - acc_sample_numbers)
        acc_sample_numbers += sample_numbers[i]

    return tuple(sample_numbers)
