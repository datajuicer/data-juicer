import fnmatch
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from functools import partial
from typing import Dict, Optional, Type

import datasets
from jsonargparse import Namespace
from loguru import logger

from data_juicer.core.data import DJDataset
from data_juicer.core.data.config_validator import ConfigValidator
from data_juicer.download.downloader import validate_snapshot_format
from data_juicer.format.formatter import unify_format
from data_juicer.format.load import load_formatter
from data_juicer.utils.constant import Fields
from data_juicer.utils.hdfs_utils import (
    create_pyarrow_hdfs_filesystem,
    strip_hdfs_scheme,
    validate_hdfs_path,
)
from data_juicer.utils.s3_utils import create_pyarrow_s3_filesystem, validate_s3_path

# based on executor type and data source type, use different
# data load strategy to product corresponding datasets
# DJDataset, RayDataset, DaskDataset, etc


@dataclass(frozen=True)
class StrategyKey:
    """
    Immutable key for strategy registration with wildcard support
    """

    executor_type: str
    data_type: str
    data_source: str

    def matches(self, other: "StrategyKey") -> bool:
        """
        Check if this key matches another key with wildcard support

        Supports Unix-style wildcards:
        - '*' matches any string
        - '?' matches any single character
        - '[seq]' matches any character in seq
        - '[!seq]' matches any character not in seq
        """
        return (
            fnmatch.fnmatch(other.executor_type, self.executor_type)
            and fnmatch.fnmatch(other.data_type, self.data_type)
            and fnmatch.fnmatch(other.data_source, self.data_source)
        )


def _ray_csv_options(data_format):
    if data_format == "tsv":
        from pyarrow.csv import ParseOptions

        return {"parse_options": ParseOptions(delimiter="\t")}
    return {}


class DataLoadStrategy(ABC, ConfigValidator):
    """
    abstract class for data load strategy
    """

    implemented = True
    DEFAULT_WEIGHT = 1.0

    def __init__(self, ds_config: Dict, cfg: Namespace):
        self.validate_config(ds_config)
        self.ds_config = ds_config
        self.cfg = cfg
        self.weight = ds_config.get("weight", self.DEFAULT_WEIGHT)

    @abstractmethod
    def load_data(self, **kwargs) -> DJDataset:
        """Need to be implemented in the"""


class DataLoadStrategyRegistry:
    """
    Flexible strategy registry with wildcard matching
    """

    _strategies: Dict[StrategyKey, Type[DataLoadStrategy]] = {}

    @classmethod
    def get_strategy_class(
        cls, executor_type: str, data_type: str, data_source: str
    ) -> Optional[Type[DataLoadStrategy]]:
        """
        Retrieve the most specific matching strategy

        Matching priority:
        1. Exact match
        2. Wildcard matches from most specific to most general
        """
        logger.info(
            f"Getting strategy class for "
            f"exec: {executor_type}, "
            f"data_type: {data_type}, "
            f"data_source: {data_source}"
        )

        # default to wildcard if not provided
        executor_type = executor_type or "*"
        data_type = data_type or "*"
        data_source = data_source or "*"

        # Create the lookup key
        lookup_key = StrategyKey(executor_type, data_type, data_source)

        # First, check for exact match
        exact_match = cls._strategies.get(lookup_key)
        if exact_match:
            return exact_match

        # Find all matching wildcard strategies
        matching_strategies = []
        for registered_key, strategy in cls._strategies.items():
            if registered_key.matches(lookup_key):
                matching_strategies.append((registered_key, strategy))

        # Sort matching strategies by specificity (fewer wildcards first)
        if matching_strategies:

            def specificity_score(key: StrategyKey) -> int:
                """
                Calculate specificity score (lower is more specific)
                Exact match: 0
                One wildcard: 1
                Two wildcards: 2
                All wildcards: 3
                """
                return sum(1 for part in [key.executor_type, key.data_type, key.data_source] if part == "*")

            matching_strategies.sort(key=lambda x: specificity_score(x[0]))
            found = matching_strategies[0][1]
            logger.info(f"Found matching strategies: {found}")
            return found

        # No matching strategy found
        logger.warning(
            f"No matching strategy found for combination "
            f"exec: {executor_type}, "
            f"data_type: {data_type}, "
            f"data_source: {data_source}"
        )
        return None

    @classmethod
    def register(cls, executor_type: str, data_type: str, data_source: str):
        """
        Decorator for registering data load strategies with wildcard support

        :param executor_type: Type of executor (e.g., 'default', 'ray')
        :param data_type: Type of data (e.g., 'local', 'remote')
        :param data_source: Specific data source (e.g., 'arxiv', 's3')
        :return: Decorator function
        """

        def decorator(strategy_class: Type[DataLoadStrategy]):
            """
            Register the strategy class for the given key

            :param strategy_class: Strategy class to register
            :return: Original strategy class
            """
            key = StrategyKey(executor_type, data_type, data_source)
            cls._strategies[key] = strategy_class
            return strategy_class

        return decorator


class RayDataLoadStrategy(DataLoadStrategy):
    """
    abstract class for data load strategy for RayExecutor
    """

    @abstractmethod
    def load_data(self, **kwargs) -> DJDataset:
        """Need to be implemented in the"""


class DefaultDataLoadStrategy(DataLoadStrategy):
    """
    abstract class for data load strategy for LocalExecutor
    """

    @abstractmethod
    def load_data(self, **kwargs) -> DJDataset:
        """Need to be implemented in the"""


# TODO dask support
# class DaskDataLoadStrategy(DataLoadStrategy):
#     @abstractmethod
#     def load_data(self) -> Union[DaskDataset]:
#         pass

# TODO nemo support
# class NemoDataLoadStrategy(DataLoadStrategy):
#     @abstractmethod
#     def load_data(self) -> Union[NemoDataset]:
#         pass


def _has_suffix_filter(cfg) -> bool:
    """Whether the process list contains suffix_filter, which needs Fields.suffix."""
    for op in getattr(cfg, "process", None) or []:
        if isinstance(op, dict) and "suffix_filter" in op:
            return True
    return False


def _source_file_suffix(path: str) -> str:
    """Suffix of the source file at ``path``.

    ``path`` may be a directory (e.g. explicit ``source: jsonl`` with a
    ``records/`` directory), in which case the suffix comes from an actual
    file inside it rather than from the directory name.
    """
    if not os.path.isdir(path):
        return os.path.splitext(path)[1].lower()
    for root, dirs, files in os.walk(path):
        dirs.sort()
        for name in sorted(files):
            suffix = os.path.splitext(name)[1].lower()
            if suffix:
                return suffix
    return ""


def _add_suffix_column(batch, suffix: str):
    import pyarrow

    if Fields.suffix in batch.column_names:
        return batch
    return batch.append_column(Fields.suffix, pyarrow.array([suffix] * batch.num_rows))


@DataLoadStrategyRegistry.register("ray", "local", "*")
class RayLocalJsonDataLoadStrategy(RayDataLoadStrategy):
    # TODO ray defaults to json

    CONFIG_VALIDATION_RULES = {"required_fields": ["path"], "field_types": {"path": str}, "custom_validators": {}}

    def load_data(self, **kwargs):
        from data_juicer.core.data.ray_dataset import RayDataset

        override_num_blocks = kwargs.pop("override_num_blocks", None)

        path = self.ds_config["path"]

        # Convert to absolute path if relative
        if not os.path.isabs(path):
            # Try multiple base paths
            possible_paths = [
                # Current working directory
                os.path.abspath(path),
                # Original DJ root directory relative to script location
                os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", path)),
                # User's home directory
                os.path.expanduser(os.path.join("~", path)),
            ]

            # Ray work directory
            ray_work_dir = getattr(self.cfg, "work_dir", None) if self.cfg else None
            if ray_work_dir:
                possible_paths.append(os.path.abspath(os.path.join(ray_work_dir, path)))

            # Try each path
            for abs_path in possible_paths:
                if os.path.exists(abs_path):
                    path = abs_path
                    break
            else:
                # No valid path found
                raise FileNotFoundError(
                    f"Could not find file '{path}' in any location. "
                    f"Tried: {possible_paths}. "
                    f"Current working directory: {os.getcwd()}"
                )

        logger.info(f"Using resolved path for loading ray dataset: {path}")

        file_extension_map = {
            ".json": "json",
            ".jsonl": "json",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".parquet": "parquet",
            ".npy": "numpy",
            ".tfrecords": "tfrecords",
            ".lance": "lance",
        }
        auto_detect = False
        data_source = self.ds_config.get("source", None)
        if data_source is None:
            auto_detect = True
        else:
            suffix = os.path.splitext(data_source)[1]
            if suffix in file_extension_map:
                data_format = file_extension_map[suffix]
            elif "." + data_source in file_extension_map:
                data_format = file_extension_map["." + data_source]
            else:
                auto_detect = True
        if auto_detect:
            item_path = path
            if os.path.isdir(item_path):
                # The first file encountered in the directory
                # determines which data reader to use.
                path_list = [path]
                not_found = True
                while not_found and len(path_list) > 0:
                    cur_path = path_list.pop()
                    for item in os.listdir(cur_path):
                        item_path = os.path.join(cur_path, item)
                        if os.path.isdir(item_path):
                            path_list.append(item_path)
                        elif os.path.isfile(item_path):
                            not_found = False
                            break
            file_extension = os.path.splitext(item_path)[1]
            # by default, we use json type to load data
            data_format = file_extension_map.get(file_extension, "json")
            logger.info(f"Try to load data as {data_format}.")
        else:
            logger.info(f"Loading {data_format} data.")
        try:
            read_kwargs = {"override_num_blocks": override_num_blocks}
            if data_format == "json":
                # Only forward a configured value: an unset option must leave
                # the reader's own default in place.
                read_options = kwargs.get("read_options")
                if read_options:
                    read_kwargs["read_options"] = read_options
            if data_format == "tsv":
                read_kwargs.update(_ray_csv_options(data_format))
                data_format = "csv"
            dataset = RayDataset.read(data_format, path, **read_kwargs)
            # Mirror DefaultLocalDataLoadStrategy: suffix_filter expects the
            # source file suffix in Fields.suffix, so add it during loading
            # instead of requiring users to provide this internal field.
            if _has_suffix_filter(self.cfg) and Fields.suffix not in dataset.columns():
                suffix = _source_file_suffix(item_path if auto_detect else path)
                dataset = dataset.map_batches(
                    partial(_add_suffix_column, suffix=suffix),
                    batch_format="pyarrow",
                    zero_copy_batch=True,
                )
            return RayDataset(dataset, dataset_path=path, cfg=self.cfg)
        except Exception as e:
            if auto_detect:
                raise RuntimeError(
                    f"Failed to load data from {path}. "
                    f"Please check data format and set the correct `dataset.configs.source`. "
                    f"Current working directory: {os.getcwd()}. "
                    f"Error: {str(e)}"
                )
            else:
                raise RuntimeError(
                    f"Failed to load {data_format} data from {path}. "
                    f"Current working directory: {os.getcwd()}. "
                    f"Error: {str(e)}"
                )


@DataLoadStrategyRegistry.register("ray", "remote", "huggingface")
class RayHuggingfaceDataLoadStrategy(RayDataLoadStrategy):
    implemented = False

    CONFIG_VALIDATION_RULES = {"required_fields": ["path"], "field_types": {"path": str}, "custom_validators": {}}

    def load_data(self, **kwargs):
        raise NotImplementedError("Huggingface data load strategy for Ray is not implemented")


@DataLoadStrategyRegistry.register("default", "local", "*")
class DefaultLocalDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for on disk data for LocalExecutor
    rely on AutoFormatter for actual data loading
    """

    CONFIG_VALIDATION_RULES = {"required_fields": ["path"], "field_types": {"path": str}, "custom_validators": {}}

    def load_data(self, **kwargs):
        # Get config values with defaults
        text_keys = getattr(self.cfg, "text_keys", ["text"])  # Default to ['text']
        suffixes = getattr(self.cfg, "suffixes", None)  # Default to None
        # if there is suffix_filter op, turn on the add_suffix flag
        add_suffix = _has_suffix_filter(self.cfg)
        load_data_np = kwargs.get("num_proc", 1)

        # use proper formatter to load data
        formatter = load_formatter(
            dataset_path=self.ds_config["path"], text_keys=text_keys, suffixes=suffixes, add_suffix=add_suffix, **kwargs
        )
        # TODO more sophiscated localformatter routing
        return formatter.load_dataset(load_data_np, self.cfg)


def validate_limit(limit: Optional[int]) -> None:
    """
    Validate that a dataset row limit is a non-negative integer.

    Args:
        limit: Maximum number of rows to keep, or None for no limit

    Raises:
        ValueError: If limit is not a non-negative integer
    """
    if limit is None:
        return
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"limit must be a non-negative integer, got {limit!r}")


@DataLoadStrategyRegistry.register("default", "remote", "huggingface")
class DefaultHuggingfaceDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for Huggingface dataset for LocalExecutor
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": ["split", "limit", "name", "data_files", "data_dir"],
        "field_types": {"path": str},
        "custom_validators": {"limit": validate_limit},
    }

    @staticmethod
    def _apply_limit(ds, limit):
        """
        Keep at most ``limit`` rows of a loaded dataset (per split for dataset dicts).
        """
        if isinstance(ds, datasets.DatasetDict):
            return datasets.DatasetDict({k: v.select(range(min(limit, len(v)))) for k, v in ds.items()})
        if isinstance(ds, datasets.IterableDatasetDict):
            return datasets.IterableDatasetDict({k: v.take(limit) for k, v in ds.items()})
        if isinstance(ds, datasets.IterableDataset):
            return ds.take(limit)
        return ds.select(range(min(limit, len(ds))))

    def load_data(self, **kwargs):
        num_proc = kwargs.pop("num_proc", 1)
        ds = datasets.load_dataset(
            self.ds_config["path"],
            split=self.ds_config.get("split", None),
            data_files=self.ds_config.get("data_files", None),
            data_dir=self.ds_config.get("data_dir", None),
            name=self.ds_config.get("name", None),
            num_proc=num_proc,
            **kwargs,
        )
        limit = self.ds_config.get("limit", None)
        if limit is not None:
            ds = self._apply_limit(ds, limit)
        return unify_format(ds, text_keys=self.cfg.text_keys, num_proc=num_proc, global_cfg=self.cfg)


@DataLoadStrategyRegistry.register("default", "remote", "modelscope")
class DefaultModelScopeDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for ModelScope dataset for LocalExecutor
    """

    implemented = False

    def load_data(self, **kwargs):
        raise NotImplementedError("ModelScope data load strategy is not implemented")


@DataLoadStrategyRegistry.register("default", "remote", "arxiv")
class DefaultArxivDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for arxiv dataset for LocalExecutor
    """

    implemented = False

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "field_types": {"path": (str)},  # has to be a string
        "custom_validators": {},
    }

    def load_data(self, **kwargs):
        raise NotImplementedError("Arxiv data load strategy is not implemented")


@DataLoadStrategyRegistry.register("default", "remote", "wiki")
class DefaultWikiDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for wiki dataset for LocalExecutor
    """

    implemented = False

    CONFIG_VALIDATION_RULES = {"required_fields": ["path"], "field_types": {"path": str}, "custom_validators": {}}

    def load_data(self, **kwargs):
        raise NotImplementedError("Wiki data load strategy is not implemented")


@DataLoadStrategyRegistry.register("default", "remote", "commoncrawl")
class DefaultCommonCrawlDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for commoncrawl dataset for LocalExecutor
    """

    implemented = False

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["start_snapshot", "end_snapshot"],
        "optional_fields": ["aws", "url_limit"],
        "field_types": {"start_snapshot": str, "end_snapshot": str},
        "custom_validators": {
            "start_snapshot": validate_snapshot_format,
            "end_snapshot": validate_snapshot_format,
            "url_limit": lambda x: x > 0,
        },
    }

    def load_data(self, **kwargs):
        raise NotImplementedError("CommonCrawl data load strategy is not implemented")


@DataLoadStrategyRegistry.register("default", "remote", "s3")
class DefaultS3DataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for S3 datasets for LocalExecutor
    Uses fsspec/s3fs to access S3 files
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
            "aws_region",
            "endpoint_url",
        ],
        "field_types": {"path": str},
        "custom_validators": {
            "path": validate_s3_path,
        },
    }

    def load_data(self, **kwargs):
        import os

        import datasets

        from data_juicer.format.formatter import unify_format
        from data_juicer.utils.s3_utils import get_aws_credentials

        path = self.ds_config["path"]
        validate_s3_path(path)

        load_data_np = kwargs.get("num_proc", 1)

        # Get config values with defaults
        text_keys = getattr(self.cfg, "text_keys", ["text"])

        logger.info(f"Loading dataset from S3: {path}")

        # Determine file format from extension (reuse logic from RayLocalJsonDataLoadStrategy)
        file_extension = os.path.splitext(path)[1].lower()
        file_extension_map = {
            ".json": "json",
            ".jsonl": "json",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".parquet": "parquet",
        }
        data_format = file_extension_map.get(file_extension, "json")  # Default to json
        logger.info(f"Detected format: {data_format} for S3 path: {path}")

        # Create S3FileSystem with credentials from config
        # Get credentials with priority order (env vars first, then config)
        aws_access_key_id, aws_secret_access_key, aws_session_token, _ = get_aws_credentials(self.ds_config)
        # Region is auto-detected from S3 path for HuggingFace datasets, don't need it from credentials

        # Build storage_options for S3FileSystem
        # Note: region should NOT be in storage_options for HuggingFace datasets
        # as it causes issues with AioSession. Region is auto-detected from S3 path.
        storage_options = {}
        if aws_access_key_id:
            storage_options["key"] = aws_access_key_id
        if aws_secret_access_key:
            storage_options["secret"] = aws_secret_access_key
        if aws_session_token:
            storage_options["token"] = aws_session_token
        # Region is auto-detected from S3 path, don't pass it in storage_options
        # If explicit region is needed, it should be set via AWS_REGION env var
        if "endpoint_url" in self.ds_config:
            storage_options["endpoint_url"] = self.ds_config["endpoint_url"]

        # HuggingFace datasets uses storage_options (not fs parameter) for filesystem configuration
        # storage_options are passed to fsspec/s3fs internally
        # For public buckets without credentials, use anonymous access
        # HuggingFace datasets uses storage_options for filesystem configuration.
        # If storage_options is empty, s3fs will use its default credential chain (e.g., IAM role, ~/.aws/credentials).
        if storage_options.get("key") or storage_options.get("secret"):
            logger.info("Using explicit AWS credentials for S3 access")
        else:
            logger.info("Using default AWS credential chain for S3 access")

        # Allow explicit anonymous access via config
        if self.ds_config.get("anon"):
            storage_options["anon"] = True
            logger.info("Anonymous access for public S3 bucket enabled via config.")

        try:
            if data_format == "tsv":
                data_format = "csv"
                kwargs.setdefault("sep", "\t")
            # Pass storage_options to load_dataset (not fs parameter)
            # storage_options are used by fsspec/s3fs internally
            ds = datasets.load_dataset(
                data_format,
                data_files=path,  # Direct S3 path
                storage_options=storage_options,  # Pass storage_options for S3 filesystem configuration
                **kwargs,
            )
            # Handle DatasetDict (multiple splits) vs Dataset (single)
            if isinstance(ds, datasets.DatasetDict):
                from data_juicer.core.data import NestedDataset

                ds = NestedDataset(datasets.concatenate_datasets([d for d in ds.values()]))
            else:
                from data_juicer.core.data import NestedDataset

                ds = NestedDataset(ds)

            # Unify format
            ds = unify_format(ds, text_keys=text_keys, num_proc=load_data_np, global_cfg=self.cfg)
            return ds
        except Exception as e:
            raise RuntimeError(
                f"Failed to load dataset from S3 path {path}. "
                f"Ensure s3fs is installed and your AWS credentials are configured. "
                f"Error: {str(e)}"
            )


@DataLoadStrategyRegistry.register("default", "remote", "hdfs")
class DefaultHdfsDataLoadStrategy(DefaultDataLoadStrategy):
    """
    data load strategy for HDFS datasets for LocalExecutor (default executor).

    Creates a PyArrow HadoopFileSystem with user-supplied config (host, port,
    user, kerb_ticket, extra_conf), wraps it via fsspec ArrowFSWrapper, and
    passes it as ``filesystem`` in storage_options — consistent with how the
    Exporter handles HDFS export paths.
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [
            "format",
            "hdfs_host",
            "hdfs_port",
            "hdfs_user",
            "hdfs_kerb_ticket",
            "hdfs_extra_conf",
        ],
        "field_types": {"path": str},
        "custom_validators": {
            "path": validate_hdfs_path,
        },
    }

    def load_data(self, **kwargs):
        import datasets
        from fsspec.implementations.arrow import ArrowFSWrapper

        from data_juicer.format.formatter import unify_format
        from data_juicer.utils.hdfs_utils import (
            create_pyarrow_hdfs_filesystem,
            validate_hdfs_path,
        )

        path = self.ds_config["path"]
        validate_hdfs_path(path)

        load_data_np = kwargs.get("num_proc", 1)

        # Get config values with defaults
        text_keys = getattr(self.cfg, "text_keys", ["text"])

        logger.info(f"Loading dataset from HDFS: {path}")

        # Determine file format from extension or config
        file_extension_map = {
            ".json": "json",
            ".jsonl": "json",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".parquet": "parquet",
        }
        data_format = self.ds_config.get("format", None)
        valid_formats = set(file_extension_map.values())
        if data_format is None or data_format not in valid_formats:
            # try to interpret it as an extension/suffix, else auto-detect from path
            suffix = None
            if data_format is not None:
                suffix = os.path.splitext(data_format)[1] or ("." + data_format)
            if suffix in file_extension_map:
                data_format = file_extension_map[suffix]
            else:
                file_extension = os.path.splitext(path)[1].lower()
                data_format = file_extension_map.get(file_extension, "json")
        logger.info(f"Detected format: {data_format} for HDFS path: {path}")

        # Build storage_options using ArrowFSWrapper, consistent with
        # Exporter's HDFS handling (exporter.py L139-158).
        # create_pyarrow_hdfs_filesystem constructs a configured
        # pyarrow.fs.HadoopFileSystem; ArrowFSWrapper adapts it for fsspec.
        hdfs_pyarrow_fs = create_pyarrow_hdfs_filesystem(self.ds_config)
        wrapped_fs = ArrowFSWrapper(hdfs_pyarrow_fs)
        storage_options = {"filesystem": wrapped_fs}

        logger.info(f"Using HDFS ArrowFSWrapper for path: {path}")

        try:
            if data_format == "tsv":
                data_format = "csv"
                kwargs.setdefault("sep", "\t")
            ds = datasets.load_dataset(
                data_format,
                data_files=path,
                storage_options=storage_options,
                **kwargs,
            )
            # Handle DatasetDict (multiple splits) vs Dataset (single)
            if isinstance(ds, datasets.DatasetDict):
                from data_juicer.core.data import NestedDataset

                ds = NestedDataset(datasets.concatenate_datasets([d for d in ds.values()]))
            else:
                from data_juicer.core.data import NestedDataset

                ds = NestedDataset(ds)

            # Unify format
            ds = unify_format(ds, text_keys=text_keys, num_proc=load_data_np, global_cfg=self.cfg)
            return ds
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {data_format} data from HDFS path {path}. "
                f"Ensure your Hadoop environment (HADOOP_HOME, JAVA_HOME, CLASSPATH, "
                f"ARROW_LIBHDFS_DIR) is configured on the machine running the local executor. "
                f"Error: {str(e)}"
            )


@DataLoadStrategyRegistry.register("ray", "remote", "s3")
class RayS3DataLoadStrategy(RayDataLoadStrategy):
    """
    data load strategy for S3 datasets for RayExecutor
    Uses PyArrow's filesystem to read from S3
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
            "aws_region",
            "endpoint_url",
            "format",
        ],
        "field_types": {"path": str},
        "custom_validators": {
            "path": validate_s3_path,
        },
    }

    def load_data(self, **kwargs):
        from data_juicer.core.data.ray_dataset import RayDataset

        override_num_blocks = kwargs.pop("override_num_blocks", None)

        path = self.ds_config["path"]
        validate_s3_path(path)

        # Create S3 filesystem using utility function
        s3_fs = create_pyarrow_s3_filesystem(self.ds_config)

        logger.info(f"Loading dataset from S3: {path}")

        # Determine file format from extension or config
        file_extension_map = {
            ".json": "json",
            ".jsonl": "json",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".parquet": "parquet",
            ".npy": "numpy",
            ".tfrecords": "tfrecords",
            ".lance": "lance",
        }

        auto_detect = False
        data_format = self.ds_config.get("format", None)
        if data_format is None:
            auto_detect = True
        else:
            # First check if it's already a valid format name
            valid_formats = set(file_extension_map.values())
            if data_format in valid_formats:
                pass  # It's a valid format name, use it as is
            else:
                # Try to interpret as an extension or filename
                suffix = os.path.splitext(data_format)[1]
                if suffix in file_extension_map:
                    data_format = file_extension_map[suffix]
                elif "." + data_format in file_extension_map:
                    data_format = file_extension_map["." + data_format]
                else:
                    auto_detect = True

        if auto_detect:
            # Extract extension from path
            file_extension = os.path.splitext(path)[1]
            if file_extension in file_extension_map:
                data_format = file_extension_map[file_extension]
                logger.info(f"Auto-detected data format: {data_format} from extension: {file_extension}")
            else:
                data_format = "parquet"
                logger.warning(
                    f"Could not determine data format from path '{path}' "
                    f"(extension: '{file_extension or '(none)'}'), "
                    f"defaulting to 'parquet'. "
                    f"Consider explicitly specifying 'format' field in dataset config."
                )
        else:
            logger.info(f"Using specified data format: {data_format}")

        try:
            import ray.data

            # Use ray.data functions directly with PyArrow filesystem support
            # Ray's read functions support filesystem parameter via PyArrow
            if data_format in {"json", "jsonl", "json.gz", "jsonl.gz", "json.zst", "jsonl.zst"}:
                # For JSON, we need to use read_json_stream with filesystem
                from data_juicer.core.data.ray_dataset import read_json_stream

                read_options = kwargs.get("read_options")
                dataset = read_json_stream(
                    path, filesystem=s3_fs, read_options=read_options, override_num_blocks=override_num_blocks
                )
            elif data_format == "parquet":
                dataset = ray.data.read_parquet(path, filesystem=s3_fs, override_num_blocks=override_num_blocks)
            elif data_format in {"csv", "tsv"}:
                dataset = ray.data.read_csv(
                    path, filesystem=s3_fs, override_num_blocks=override_num_blocks, **_ray_csv_options(data_format)
                )
            elif data_format == "text":
                dataset = ray.data.read_text(path, filesystem=s3_fs, override_num_blocks=override_num_blocks)
            elif data_format == "numpy":
                dataset = ray.data.read_numpy(path, filesystem=s3_fs, override_num_blocks=override_num_blocks)
            elif data_format == "tfrecords":
                dataset = ray.data.read_tfrecords(path, filesystem=s3_fs, override_num_blocks=override_num_blocks)
            elif data_format == "lance":
                # use lazy loader to check pylance installation
                from data_juicer.utils.lazy_loader import LazyLoader

                LazyLoader.check_packages(["pylance"])
                dataset = ray.data.read_lance(path, filesystem=s3_fs, override_num_blocks=override_num_blocks)
            else:
                raise ValueError(f"Unsupported data format for S3: {data_format}")

            return RayDataset(dataset, dataset_path=path, cfg=self.cfg)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {data_format} data from S3 path {path}. "
                f"Ensure your AWS credentials are configured. "
                f"Error: {str(e)}"
            )


@DataLoadStrategyRegistry.register("ray", "remote", "hdfs")
class RayHdfsDataLoadStrategy(RayDataLoadStrategy):
    """
    data load strategy for HDFS datasets for RayExecutor.
    Uses PyArrow's HadoopFileSystem to read from HDFS.

    Requires a working Hadoop/JVM environment on every Ray node
    (HADOOP_HOME, JAVA_HOME, CLASSPATH, ARROW_LIBHDFS_DIR).
    """

    CONFIG_VALIDATION_RULES = {
        "required_fields": ["path"],
        "optional_fields": [
            "format",
            "hdfs_host",
            "hdfs_port",
            "hdfs_user",
            "hdfs_kerb_ticket",
            "hdfs_extra_conf",
        ],
        "field_types": {"path": str},
        "custom_validators": {
            "path": validate_hdfs_path,
        },
    }

    def load_data(self, **kwargs):
        from data_juicer.core.data.ray_dataset import RayDataset

        override_num_blocks = kwargs.pop("override_num_blocks", None)

        path = self.ds_config["path"]
        validate_hdfs_path(path)

        # Create HDFS filesystem using utility function
        hdfs_fs = create_pyarrow_hdfs_filesystem(self.ds_config)

        logger.info(f"Loading dataset from HDFS: {path}")

        # Determine file format from extension or config
        file_extension_map = {
            ".json": "json",
            ".jsonl": "json",
            ".txt": "text",
            ".csv": "csv",
            ".tsv": "tsv",
            ".parquet": "parquet",
            ".npy": "numpy",
            ".tfrecords": "tfrecords",
            ".lance": "lance",
        }

        auto_detect = False
        data_format = self.ds_config.get("format", None)
        if data_format is None:
            auto_detect = True
        else:
            # First check if it's already a valid format name
            valid_formats = set(file_extension_map.values())
            if data_format in valid_formats:
                pass  # It's a valid format name, use it as is
            else:
                # Try to interpret as an extension or filename
                suffix = os.path.splitext(data_format)[1]
                if suffix in file_extension_map:
                    data_format = file_extension_map[suffix]
                elif "." + data_format in file_extension_map:
                    data_format = file_extension_map["." + data_format]
                else:
                    auto_detect = True

        if auto_detect:
            # Extract extension from path
            file_extension = os.path.splitext(path)[1]
            if file_extension in file_extension_map:
                data_format = file_extension_map[file_extension]
                logger.info(f"Auto-detected data format: {data_format} from extension: {file_extension}")
            else:
                data_format = "json"
                logger.warning(
                    f"Could not determine data format from path '{path}' "
                    f"(extension: '{file_extension or '(none)'}'), "
                    f"defaulting to 'json'. "
                    f"Consider explicitly specifying 'format' field in dataset config."
                )
        else:
            logger.info(f"Using specified data format: {data_format}")

        # PyArrow's HadoopFileSystem expects paths WITHOUT the hdfs:// scheme,
        # since the host/port is provided when constructing the filesystem.
        # Strip the scheme+authority, keeping the absolute path.
        fs_path = strip_hdfs_scheme(path)

        try:
            import ray.data

            if data_format in {"json", "jsonl", "json.gz", "jsonl.gz", "json.zst", "jsonl.zst"}:
                from data_juicer.core.data.ray_dataset import read_json_stream

                # read_json_stream normalizes dict/None read_options itself.
                read_options = kwargs.get("read_options")
                dataset = read_json_stream(
                    fs_path, filesystem=hdfs_fs, read_options=read_options, override_num_blocks=override_num_blocks
                )
            elif data_format == "parquet":
                dataset = ray.data.read_parquet(fs_path, filesystem=hdfs_fs, override_num_blocks=override_num_blocks)
            elif data_format in {"csv", "tsv"}:
                dataset = ray.data.read_csv(
                    fs_path,
                    filesystem=hdfs_fs,
                    override_num_blocks=override_num_blocks,
                    **_ray_csv_options(data_format),
                )
            elif data_format == "text":
                dataset = ray.data.read_text(fs_path, filesystem=hdfs_fs, override_num_blocks=override_num_blocks)
            elif data_format == "numpy":
                dataset = ray.data.read_numpy(fs_path, filesystem=hdfs_fs, override_num_blocks=override_num_blocks)
            elif data_format == "tfrecords":
                dataset = ray.data.read_tfrecords(fs_path, filesystem=hdfs_fs, override_num_blocks=override_num_blocks)
            elif data_format == "lance":
                from data_juicer.utils.lazy_loader import LazyLoader

                LazyLoader.check_packages(["pylance"])
                dataset = ray.data.read_lance(fs_path, filesystem=hdfs_fs, override_num_blocks=override_num_blocks)
            else:
                raise ValueError(f"Unsupported data format for HDFS: {data_format}")

            return RayDataset(dataset, dataset_path=path, cfg=self.cfg)
        except Exception as e:
            raise RuntimeError(
                f"Failed to load {data_format} data from HDFS path {path}. "
                f"Ensure your Hadoop environment (HADOOP_HOME, JAVA_HOME, CLASSPATH, "
                f"ARROW_LIBHDFS_DIR) is configured on all Ray nodes. "
                f"Error: {str(e)}"
            )
