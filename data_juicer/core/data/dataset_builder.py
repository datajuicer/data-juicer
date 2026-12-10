import os
import shlex
from functools import lru_cache
from typing import List, Tuple

import numpy as np
from datasets import concatenate_datasets
from jsonargparse import Namespace
from loguru import logger

from data_juicer.core.data import DJDataset, NestedDataset
from data_juicer.core.data.config_validator import ConfigValidationError
from data_juicer.core.data.data_validator import DataValidatorRegistry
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
    if len(set(types)) > 1:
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
    return formatter, {key: value for key, value in config.items() if key != "type"}


class DatasetBuilder(object):
    """
    DatasetBuilder is a class that builds a dataset from a configuration.
    """

    def __init__(self, cfg: Namespace, executor_type: str = "default", *, sample_seed: int | None = None):
        self.use_generated_dataset_config = False
        self.cfg = cfg
        self.executor_type = executor_type
        self.sample_seed = sample_seed
        self.require_dataset_arg = False

        # initialize data validators
        self.validators = []
        if hasattr(cfg, "validators"):
            for validator_config in cfg.validators or []:
                validator_cls = DataValidatorRegistry.resolve(validator_config)
                self.validators.append(validator_cls(validator_config))

        source = dataset_source(cfg)
        if source == "generated_dataset_config":
            self.use_generated_dataset_config = True
            self.generated_dataset_config = cfg.generated_dataset_config
            return
        elif source == "dataset_path":
            logger.info(f"found dataset_path setting: {cfg.dataset_path}")
            ds_configs = rewrite_cli_datapath(cfg.dataset_path)
        elif source == "dataset":
            logger.info(f"found dataset setting: {cfg.dataset}")
            ds_configs = cfg.dataset
        else:
            logger.warning(
                "No dataset setting found in configurations. Will " "check the dataset argument before loading dataset."
            )
            self.require_dataset_arg = True
            return

        validate_dataset_config(ds_configs)

        # initialize the data load strategies
        self.load_strategies = []
        for ds_config in ds_configs["configs"]:
            # initialize data loading strategy
            strategy = resolve_loader(ds_config, self.executor_type)
            stra = strategy(ds_config, cfg=self.cfg)
            self.load_strategies.append(stra)

        # failed to initialize any load strategy
        if not self.load_strategies:
            logger.error(f"No data load strategies found for {ds_configs}")
            raise ConfigValidationError("No data load strategies found")

        # initialzie the sample numbers
        self.max_sample_num = ds_configs.get("max_sample_num", None)
        # get weights and sample numbers
        if self.max_sample_num:
            self.weights = [stra.weight for stra in self.load_strategies]
            self.sample_numbers = get_sample_numbers(self.weights, self.max_sample_num)
        else:
            self.weights = [1.0 for stra in self.load_strategies]
            self.sample_numbers = [None for stra in self.load_strategies]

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
            return DatasetBuilder.load_dataset_by_generated_config(self.generated_dataset_config)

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
            # TODO: support multiple datasets and mixing for ray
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
            #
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
