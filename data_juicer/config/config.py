import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
import uuid
from argparse import ArgumentError
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from difflib import get_close_matches
from functools import partial
from importlib.machinery import PathFinder
from typing import Dict, List, Literal, Optional, Union
from urllib.parse import urlparse

import yaml
from jsonargparse import ActionConfigFile, ArgumentParser, Namespace, namespace_to_dict
from jsonargparse._formatters import get_env_var
from jsonargparse.typing import ClosedUnitInterval, NonNegativeInt, PositiveInt
from loguru import logger

from data_juicer.config import option_sources
from data_juicer.config.operator_parameters import (
    add_operator_arguments,
    operator_schema,
)
from data_juicer.config.recipe_snapshot import mapping_backups, record_mapping_recipe
from data_juicer.ops.base_op import OPERATORS
from data_juicer.ops.op_fusion import FUSION_STRATEGIES
from data_juicer.utils.config_utils import redact_sensitive_config
from data_juicer.utils.constant import RAY_JOB_ENV_VAR
from data_juicer.utils.logger_utils import setup_logger
from data_juicer.utils.mm_utils import SpecialTokens
from data_juicer.utils.ray_utils import is_ray_mode

global_cfg = None
global_parser = None


@contextmanager
def timing_context(description):
    start_time = time.time()
    yield
    elapsed_time = time.time() - start_time
    # Use a consistent format that won't be affected by logger reconfiguration
    logger.debug(f"{description} took {elapsed_time:.2f} seconds")


def _generate_module_name(abs_path):
    """Generate a module name based on the absolute path of the file."""
    return os.path.splitext(os.path.basename(abs_path))[0]


def load_custom_operators(paths):
    """Dynamically load custom operator modules or packages in the specified path."""
    for path in paths:
        abs_path = os.path.abspath(path)
        if os.path.isfile(abs_path):
            module_name = _generate_module_name(abs_path)
            source_file = abs_path
        elif os.path.isdir(abs_path):
            module_name = os.path.basename(abs_path)
            source_file = os.path.join(abs_path, "__init__.py")
            if not os.path.isfile(source_file):
                raise ValueError(f"Package directory '{abs_path}' must contain __init__.py")
        else:
            raise ValueError(f"Path '{abs_path}' is neither a file nor a directory")

        if module_name in sys.modules:
            existing_path = getattr(sys.modules[module_name], "__file__", None)
            raise RuntimeError(
                f"Module '{module_name}' already loaded from '{existing_path}'. "
                f"Conflict detected while loading '{abs_path}'."
            )

        # Spawn workers resolve serialized operators by module name. Keep the
        # supplied import root available without overriding installed modules.
        import_root = os.path.dirname(abs_path)
        root_added = import_root not in sys.path
        search_path = [*sys.path, import_root] if root_added else sys.path
        spec = PathFinder.find_spec(module_name, search_path)
        if spec is None or spec.origin is None or os.path.realpath(spec.origin) != os.path.realpath(source_file):
            origin = spec.origin if spec else None
            raise RuntimeError(f"Cannot import custom operator '{abs_path}' as '{module_name}': resolved to {origin!r}")

        if root_added:
            sys.path.append(import_root)
        try:
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as e:
            sys.modules.pop(module_name, None)
            if root_added:
                sys.path.remove(import_root)
            raise RuntimeError(f"Error loading '{abs_path}' as '{module_name}': {e}") from e


RECIPE_GROUPS = ("input", "pipeline", "output", "execution", "job", "observability", "analysis")


def build_base_parser() -> ArgumentParser:
    parser = ArgumentParser(default_env=True, default_config_files=None, usage=argparse.SUPPRESS)

    # required but mutually exclusive args group
    required_group = parser.add_mutually_exclusive_group(required=True)
    required_group.add_argument("--config", action=ActionConfigFile, help="Path to a dj basic configuration file.")
    required_group.add_argument(
        "--auto",
        action="store_true",
        help="Whether to use an auto analyzing "
        "strategy instead of a specific data "
        "recipe. If a specific config file is "
        "given by --config arg, this arg is "
        "disabled. Only available for Analyzer.",
    )

    groups = {name: parser.add_argument_group(name) for name in RECIPE_GROUPS}

    groups["analysis"].add_argument(
        "--auto_num",
        type=PositiveInt,
        default=1000,
        help="Maximum number of input samples analyzed in Analyzer auto mode (--auto).",
    )

    groups["analysis"].add_argument(
        "--hpo_config", type=str, help="Path to a configuration file when using auto-HPO tool.", required=False
    )
    groups["analysis"].add_argument(
        "--data_probe_algo",
        type=str,
        default="uniform",
        help="Sampling algorithm consumed by the external Data-Juicer Sandbox model probe. Options: uniform, "
        "frequency_specified_field_selector, topk_specified_field_selector.",
        required=False,
    )
    groups["analysis"].add_argument(
        "--data_probe_ratio",
        type=ClosedUnitInterval,
        default=1.0,
        help="Sampling ratio consumed by the external Data-Juicer Sandbox model probe. Default 1.0 uses the "
        "full input for that probe.",
        required=False,
    )

    groups["input"].add_argument(
        "--load_jsonl_lenient",
        type=bool,
        default=False,
        help="Use the default executor/Analyzer's lenient JSONL loader to skip malformed lines. "
        "Supports .jsonl, .jsonl.gz and .jsonl.zst; when these are present, other JSON files are skipped. "
        "DATA_JUICER_JSONL_LENIENT=1 also enables this loader.",
    )
    groups["execution"].add_argument(
        "--use_dag",
        type=Optional[bool],
        default=None,
        help="Enable execution-plan generation and DAG monitoring. None uses the executor default: "
        "enabled for ray and ray_partitioned, disabled for default.",
    )
    groups["job"].add_argument(
        "--project_name", type=str, default="hello_world", help="Name of your data process project."
    )
    executor_arg = groups["execution"].add_argument(
        "--executor_type",
        type=str,
        default="default",
        choices=["default", "ray", "ray_partitioned"],
        help='Type of executor, support "default", "ray", or "ray_partitioned".',
    )
    executor_arg.option_source = ("", partial(option_sources.executors, executor_arg.choices))
    groups["execution"].add_argument(
        "--strict_preflight",
        type=bool,
        default=True,
        help="Whether to run preflight validation before pipeline execution. "
        "Set to False to skip preflight checks (not recommended).",
    )
    groups["input"].add_argument(
        "--dataset_path",
        type=str,
        default="",
        help="Local file/directory or HuggingFace dataset path. Legacy syntax accepts optional nonnegative "
        "relative weights: <w1> <path1> <w2> <path2>. Use dataset.configs with dataset.max_sample_num "
        "to configure weighted sampling.",
    )
    dataset_arg = groups["input"].add_argument(
        "--dataset",
        type=Union[List[Dict], Dict],
        default=[],
        help="Dataset configuration mapping with a configs list and optional max_sample_num sampling budget. "
        "See the DatasetCfg documentation for local and remote source fields.",
    )
    # For registry-backed options, set option_source to (path suffix, provider). config.describe appends
    # the suffix to the field name ([] marks list items) and calls provider() for a mapping of names to details.
    dataset_arg.option_source = (".configs[].type", option_sources.dataset_types)

    generated_dataset_config_arg = groups["input"].add_argument(
        "--generated_dataset_config",
        type=Dict,
        default=None,
        help="Configuration for generating a dataset. The type field selects a registered formatter; other "
        "fields are passed to its constructor.",
    )
    generated_dataset_config_arg.option_source = (".type", option_sources.formatters)

    validators_arg = groups["input"].add_argument(
        "--validators",
        type=List[Dict],
        default=[],
        help="List of validators to apply to the dataset. Each validator "  # noqa: E251
        "must have a `type` field specifying the validator type.",
    )
    validators_arg.option_source = ("[].type", option_sources.validators)

    groups["input"].add_argument(
        "--load_dataset_kwargs",
        type=Dict,
        default={},
        help="Extra keyword arguments for HuggingFace dataset loading in the default executor and Analyzer, "
        "such as columns (Parquet) or delimiter (CSV), or num_proc to load with a parallelism other than "
        "np. Explicit DatasetBuilder.load_dataset() arguments override these defaults.",
    )
    groups["input"].add_argument(
        "--read_options",
        type=Dict,
        default={},
        help="PyArrow JSON ReadOptions for Ray JSON input, including block_size. Used by ray, ray_partitioned "
        "and RayAnalyzer.",
    )
    groups["input"].add_argument(
        "--override_num_blocks",
        type=Optional[PositiveInt],
        default=None,
        help="Override the number of output blocks for Ray Data read "
        "operations. Useful for controlling parallelism when reading "
        "large datasets.",
    )
    groups["job"].add_argument(
        "--work_dir",
        type=str,
        default=None,
        help="Base directory for job artifacts. A job_id suffix is appended unless already present. Defaults "
        "to the local export directory, or ./outputs for S3/HDFS exports.",
    )
    groups["output"].add_argument(
        "--export_path",
        type=str,
        default="./outputs/hello_world/hello_world.jsonl",
        help="Output dataset path. When work_dir is omitted, its local parent directory is used as the base "
        "work directory.",
    )
    groups["output"].add_argument(
        "--export_type",
        type=str,
        default=None,
        help="The export format type. If it's not specified, Data-Juicer will parse from the export_path. The "
        "supported types are listed by dj.config.describe('executor_type').",
    )
    groups["output"].add_argument(
        "--export_shard_size",
        type=NonNegativeInt,
        default=0,
        help="Target output shard size in bytes. The default 0 exports one file in standalone mode; Ray uses "
        "its dataset block layout. Positive values guide shard sizing; encoded file sizes can differ from "
        "estimates.",
    )
    groups["output"].add_argument(
        "--export_in_parallel",
        type=bool,
        default=False,
        help="Export a standalone dataset to a single file using parallel workers. Used by the default "
        "executor and Analyzer when export_shard_size is 0; worker count follows np.",
    )
    groups["output"].add_argument(
        "--export_extra_args",
        type=Dict,
        default={},
        help="Other optional arguments for exporting in dict. For example, the key mapping info for exporting "
        "the WebDataset format.",
    )
    groups["output"].add_argument(
        "--export_aws_credentials",
        type=Dict,
        default=None,
        help="Optional AWS credentials for S3 export: aws_access_key_id, aws_secret_access_key, aws_region, "
        "and optionally aws_session_token and endpoint_url. Environment variables take precedence over these "
        "values. Without access keys, exporters use the AWS default credential chain.",
    )
    groups["input"].add_argument(
        "--decrypt_after_reading",
        type=bool,
        default=False,
        help="Whether to decrypt input dataset files after reading. When True, "
        "each input file is decrypted in memory using a Fernet key before "
        "being loaded by HuggingFace datasets. No plaintext file is written "
        "to disk. HuggingFace cache is automatically disabled to prevent "
        "plaintext Arrow files from being persisted. Default: False.",
    )
    groups["output"].add_argument(
        "--encrypt_before_export",
        type=bool,
        default=False,
        help="Whether to encrypt output dataset files before writing to disk. "
        "When True, each exported file is encrypted in-place with a Fernet "
        "key immediately after being written. Default: False.",
    )
    groups["output"].add_argument(
        "--encryption_key_path",
        type=Optional[str],
        default=None,
        help="Path to a file containing the Fernet encryption key (base64 "
        "url-safe string). If not provided, the key is read from the "
        "environment variable DJ_ENCRYPTION_KEY. Required when either "
        "decrypt_after_reading or encrypt_before_export is True.",
    )
    groups["output"].add_argument(
        "--keep_stats_in_res_ds",
        type=bool,
        default=False,
        help="Whether to keep the computed stats in the result dataset. If "  # noqa: E251
        "it's False, the intermediate fields to store the stats "
        "computed by Filters will be removed. Default: False.",
    )
    groups["output"].add_argument(
        "--keep_hashes_in_res_ds",
        type=bool,
        default=False,
        help="Whether to keep the computed hashes in the result dataset. If "  # noqa: E251
        "it's False, the intermediate fields to store the hashes "
        "computed by Deduplicators will be removed. Default: False.",
    )
    groups["execution"].add_argument(
        "--np", type=PositiveInt, default=4, help="Number of processes to process dataset."
    )
    groups["input"].add_argument(
        "--text_keys",
        type=Union[str, List[str]],
        default="text",
        help="Key name of field where the sample texts to be processed, e.g., "  # noqa: E251
        "`text`, `text.instruction`, `text.output`, ... Note: currently, "
        "we support specify only ONE key for each op, for cases "
        "requiring multiple keys, users can specify the op multiple "
        "times.  We will only use the first key of `text_keys` when you "
        "set multiple keys. Set `text_keys: []` to skip text-column validation when loading data.",
    )
    groups["input"].add_argument(
        "--image_key",
        type=str,
        default="images",
        help="Key name of field to store the list of sample image paths.",  # noqa: E251
    )
    groups["input"].add_argument(
        "--image_bytes_key",
        type=str,
        default="image_bytes",
        help="Key name of field to store the list of sample image bytes.",  # noqa: E251
    )
    groups["input"].add_argument(
        "--image_special_token",
        type=str,
        default=SpecialTokens.image,
        help="The special token that represents an image in the text. In "  # noqa: E251
        'default, it\'s "<__dj__image>". You can specify your own special'
        " token according to your input dataset.",
    )
    groups["input"].add_argument(
        "--audio_key",
        type=str,
        default="audios",
        help="Key name of field to store the list of sample audio paths.",  # noqa: E251
    )
    groups["input"].add_argument(
        "--audio_special_token",
        type=str,
        default=SpecialTokens.audio,
        help="The special token that represents an audio in the text. In "  # noqa: E251
        'default, it\'s "<__dj__audio>". You can specify your own special'
        " token according to your input dataset.",
    )
    groups["input"].add_argument(
        "--video_key",
        type=str,
        default="videos",
        help="Key name of field to store the list of sample video paths.",  # noqa: E251
    )
    groups["input"].add_argument(
        "--video_special_token",
        type=str,
        default=SpecialTokens.video,
        help="The special token that represents a video in the text. In "
        'default, it\'s "<__dj__video>". You can specify your own special'
        " token according to your input dataset.",
    )
    groups["input"].add_argument(
        "--eoc_special_token",
        type=str,
        default=SpecialTokens.eoc,
        help="The special token that represents the end of a chunk in the "  # noqa: E251
        'text. In default, it\'s "<|__dj__eoc|>". You can specify your '
        "own special token according to your input dataset.",
    )
    groups["input"].add_argument(
        "--suffixes",
        type=Union[str, List[str]],
        default=[],
        help="Suffixes of files that will be found and loaded. If not set, we "  # noqa: E251
        "will find all suffix files, and select a suitable formatter "
        "with the most files as default.",
    )
    groups["execution"].add_argument(
        "--turbo",
        type=bool,
        default=False,
        help="Enable Turbo mode to maximize processing speed when batch size " "is 1.",  # noqa: E251
    )
    groups["pipeline"].add_argument(
        "--skip_op_error",
        type=bool,
        default=True,
        help="Skip errors in OPs caused by unexpected invalid samples.",  # noqa: E251
    )
    groups["job"].add_argument(
        "--use_cache",
        type=bool,
        default=True,
        help="Whether to use the cache management of huggingface datasets. It "  # noqa: E251
        "might take up lots of disk space when using cache",
    )
    groups["job"].add_argument(
        "--ds_cache_dir",
        type=str,
        default=None,
        help="Cache dir for HuggingFace datasets. In default it's the same "  # noqa: E251
        "as the environment variable `HF_DATASETS_CACHE`, whose default "
        'value is usually "~/.cache/huggingface/datasets". If this '
        "argument is set to a valid path by users, it will override the "
        "default cache dir. Modifying this arg might also affect the other two"
        " paths to store downloaded and extracted datasets that depend on "
        "`HF_DATASETS_CACHE`",
    )
    groups["job"].add_argument(
        "--cache_compress",
        type=str,
        default=None,
        help="The compression method of the cache file, which can be"
        'specified in ["gzip", "zstd", "lz4"]. If this parameter is'
        "None, the cache file will not be compressed.",
    )
    groups["observability"].add_argument(
        "--open_monitor",
        type=bool,
        default=False,
        help="Whether to open the monitor to trace resource utilization for "  # noqa: E251
        "each OP during data processing. It's False in default.",
    )
    groups["job"].add_argument(
        "--use_checkpoint",
        type=bool,
        default=False,
        help="Enable checkpointing in the default executor. Saves the latest dataset under work_dir/ckpt and "
        "disables the HuggingFace cache. Reusing the same job directory reloads the checkpoint and skips "
        "unchanged completed operators.",
    )
    # Enhanced checkpoint configuration for PartitionedRayExecutor
    groups["job"].add_argument(
        "--checkpoint.enabled",
        type=bool,
        default=True,
        help="Enable enhanced checkpointing for PartitionedRayExecutor",
    )
    groups["job"].add_argument(
        "--checkpoint.strategy",
        type=str,
        default="every_n_ops",
        choices=["every_op", "every_n_ops", "manual", "disabled"],
        help="Checkpoint strategy: every_n_ops (default, balanced), every_op (max protection), "
        "manual (after specific ops), disabled (best performance)",
    )
    groups["job"].add_argument(
        "--checkpoint.n_ops",
        type=PositiveInt,
        default=5,
        help="Number of operations between checkpoints for every_n_ops strategy. "
        "Default 5 balances fault tolerance with Ray optimization.",
    )
    groups["job"].add_argument(
        "--checkpoint.op_names",
        type=List[str],
        default=[],
        help="List of operation names to checkpoint for manual strategy",
    )
    # Event logging configuration
    groups["observability"].add_argument(
        "--event_logging.enabled",
        type=bool,
        default=True,
        help="Enable event logging for job tracking and resumption",
    )
    # Storage configuration
    groups["observability"].add_argument(
        "--event_log_dir",
        type=str,
        default=None,
        help="Directory for human-readable application logs. Defaults to work_dir/logs after job directory "
        "resolution. Machine-readable event JSONL files are written directly under work_dir.",
    )
    groups["job"].add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Directory for ray_partitioned Parquet checkpoints. Defaults to work_dir/checkpoints after job "
        "directory resolution.",
    )
    # Job management
    groups["job"].add_argument(
        "--job_id",
        type=str,
        default=None,
        help="Custom job ID for resumption and tracking. If not provided, a unique ID will be auto-generated.",
    )
    groups["job"].add_argument(
        "--resume",
        type=str,
        default=None,
        help=(
            "Resume a ray_partitioned job using the job ID printed by its "
            "original run. The saved partition boundaries and content hashes "
            "are used to reconstruct and validate the original partitions."
        ),
    )
    groups["job"].add_argument(
        "--temp_dir",
        type=str,
        default=None,
        help="Path to the temp directory to store intermediate caches when "  # noqa: E251
        "cache is disabled. In default it's None, so the temp dir will "
        "be specified by system. NOTICE: you should be caution when "
        "setting this argument because it might cause unexpected program "
        "behaviors when this path is set to an unsafe directory.",
    )
    groups["observability"].add_argument(
        "--open_tracer",
        type=bool,
        default=False,
        help="Whether to open the tracer to trace samples changed during "  # noqa: E251
        "process. It might take more time when opening tracer.",
    )
    groups["observability"].add_argument(
        "--op_list_to_trace",
        type=List[str],
        default=[],
        help="Which ops will be traced by tracer. If it's empty, all ops in "  # noqa: E251
        "cfg.process will be traced. Only available when open_tracer is "
        "true.",
    )
    groups["observability"].add_argument(
        "--trace_num",
        type=int,
        default=10,
        help="Number of samples extracted by tracer to show the dataset "
        "difference before and after a op. Only available when "
        "open_tracer is true.",
    )
    groups["observability"].add_argument(
        "--trace_keys",
        type=List[str],
        default=[],
        help="List of field names to include in trace output. If set, the "
        "specified fields' values will be included in each trace entry. "
        "Only available when open_tracer is true.",
    )
    groups["analysis"].add_argument(
        "--open_insight_mining",
        type=bool,
        default=False,
        help="Whether to open insight mining to trace the OP-wise stats/tags "  # noqa: E251
        "changes during process. It might take more time when opening "
        "insight mining.",
    )
    groups["analysis"].add_argument(
        "--op_list_to_mine",
        type=List[str],
        default=[],
        help="Which OPs will be applied on the dataset to mine the insights "  # noqa: E251
        "in their stats changes. Only those OPs that produce stats or "
        "meta are valid. If it's empty, all OPs that produce stats and "
        "meta will be involved. Only available when open_insight_mining "
        "is true.",
    )
    groups["execution"].add_argument(
        "--min_common_dep_num_to_combine",
        type=int,
        default=-1,
        help="The minimum number of common dependencies required to determine whether to merge two operation "
        "environment specifications. If set to -1, it means no combination of operation environments, where "
        "every OP has its own runtime environment during processing without any merging. If set to >= 0, "
        "environments of OPs that share at least min_common_dep_num_to_combine common dependencies will be "
        "merged. It will open the operator environment manager to automatically analyze and merge runtime "
        "environment for different OPs. It helps different OPs share and reuse the same runtime environment to "
        "reduce resource utilization. It's -1 in default. Only available in ray mode. ",
    )
    groups["execution"].add_argument(
        "--conflict_resolve_strategy",
        type=str,
        default="split",
        choices=["split", "overwrite", "latest"],
        help="Strategy for resolving dependency conflicts, default is 'split' strategy. 'split': Keep the two "
        "specs split when there is a conflict. 'overwrite': Overwrite the existing dependency with one "
        "from the later OP. 'latest': Use the latest version of all specified dependency versions. "
        "Only available when min_common_dep_num_to_combine >= 0.",
    )
    groups["execution"].add_argument(
        "--op_fusion",
        type=bool,
        default=False,
        help="Whether to fuse operators that share the same intermediate "  # noqa: E251
        "variables automatically. Op fusion might reduce the memory "
        "requirements slightly but speed up the whole process.",
    )
    fusion_arg = groups["execution"].add_argument(
        "--fusion_strategy",
        type=str,
        default="probe",
        help='OP fusion strategy. Support ["greedy", "probe"] now. "greedy" '  # noqa: E251
        "means keep the basic OP order and put the fused OP to the last "
        'of each fused OP group. "probe" means Data-Juicer will probe '
        "the running speed for each OP at the beginning and reorder the "
        "OPs and fused OPs according to their probed speed (fast to "
        'slow). It\'s "probe" in default.',
    )
    fusion_arg.option_source = ("", FUSION_STRATEGIES.copy)
    groups["execution"].add_argument(
        "--mapper_fusion",
        type=bool,
        default=True,
        help="Whether to fuse consecutive independent GPU Mappers into "
        "FusedSequentialBatchOp for single-stage execution. Only effective when "
        "op_fusion is True.",
    )
    groups["execution"].add_argument(
        "--mapper_fusion_vram_limit",
        type=float,
        default=0.9,
        help="Max aggregate estimated VRAM fraction for a fused mapper group. "
        "Each mapper class must declare estimated_vram_fraction. Default 0.9.",
    )
    groups["execution"].add_argument(
        "--adaptive_batch_size",
        type=bool,
        default=False,
        help="Use probe results to adjust batch sizes for batched operators in the default executor.",
    )
    groups["pipeline"].add_argument(
        "--process",
        type=List[Dict],
        default=[],
        help="List of several operators with their arguments, these ops will "  # noqa: E251
        "be applied to dataset in order",
    )
    groups["analysis"].add_argument(
        "--percentiles",
        type=List[float],
        default=[],
        help="Percentiles to analyze the dataset distribution. Only used in " "Analysis.",  # noqa: E251
    )
    groups["analysis"].add_argument(
        "--summary_only",
        type=bool,
        default=False,
        help="Stream numeric summaries with approximate quantiles and skip plots and correlations.",
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_k", type=PositiveInt, default=800, help="KLL sketch size parameter (at least 8)."
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_backend",
        type=str,
        default="auto",
        choices=["auto", "builtin", "datasketches"],
        help="KLL backend for summary-only analysis.",
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_chunk_size", type=PositiveInt, default=65536, help="Maximum rows per summary chunk."
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_fields",
        type=Optional[List[str]],
        default=None,
        help="Numeric fields to summarize, e.g. stats.text_len or meta.__dj__score.",
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_seed", type=Optional[int], default=42, help="Random seed for the built-in KLL sketch."
    )
    groups["analysis"].add_argument(
        "--streaming_quantile_fan_in",
        type=PositiveInt,
        default=8,
        help="Bounded fan-in (>= 2) for distributed Ray quantile tree reduction.",
    )
    groups["analysis"].add_argument(
        "--export_original_dataset",
        type=bool,
        default=False,
        help="whether to export the original dataset with stats. If you only "  # noqa: E251
        "need the stats of the dataset, setting it to false could speed "
        "up the exporting.",
    )
    groups["analysis"].add_argument(
        "--save_stats_in_one_file",
        type=bool,
        default=False,
        help="Whether to save all stats to only one file. Only used in " "Analysis.",
    )
    groups["execution"].add_argument("--ray_address", type=str, default="auto", help="The address of the Ray cluster.")

    # Partitioning configuration for PartitionedRayExecutor
    groups["execution"].add_argument(
        "--partition_size",
        type=Optional[PositiveInt],
        default=None,
        help="Deprecated; use --partition.size. Number of samples per partition.",
    )

    # partition configuration
    groups["execution"].add_argument(
        "--partition.mode",
        type=str,
        default="auto",
        choices=["manual", "auto"],
        help="Partition mode: manual (specify num_of_partitions) or auto (use partition size optimizer)",
    )
    groups["execution"].add_argument(
        "--partition.size",
        type=Optional[PositiveInt],
        default=None,
        help=(
            "Optional samples-per-partition target. In manual mode, the executor derives the partition count "
            "after loading the dataset. In auto mode, this is used only when the optimizer cannot recommend "
            "a valid sample count."
        ),
    )
    groups["execution"].add_argument(
        "--partition.num_of_partitions",
        type=Optional[Union[PositiveInt, Literal["auto"]]],
        default=None,
        help=(
            "Number of partitions for manual mode (default: 4 when neither this nor partition.size is set). "
            "In auto mode, 'auto' derives a cluster-aware count; a positive "
            "integer acts as the data-driven ceiling for the cluster-aware "
            "adjustment."
        ),
    )
    groups["execution"].add_argument(
        "--partition.partitions_per_node",
        type=Union[PositiveInt, Literal["auto"]],
        default="auto",
        help=(
            "Per-node partition multiplier used by the cluster-aware auto "
            "partition count. 'auto' uses per-node GPU slots for GPU "
            "pipelines (2x for CPU-only pipelines); set a positive integer "
            "to override."
        ),
    )
    groups["execution"].add_argument(
        "--partition.max_concurrent_partitions",
        type=Union[PositiveInt, Literal["auto"]],
        default="auto",
        help=(
            "Maximum number of partition jobs submitted concurrently by the driver. "
            "The default 'auto' derives a resource-aware limit from the Ray cluster "
            "and operator requirements."
        ),
    )
    groups["execution"].add_argument(
        "--partition.max_gpu_workers_per_device",
        type=PositiveInt,
        default=5,
        help=(
            "Maximum number of auto-probed GPU model workers scheduled on one physical GPU. "
            "The measured memory fraction is retained separately; the default of 5 prevents "
            "tiny models from overloading one GPU with excessive actors."
        ),
    )
    groups["execution"].add_argument(
        "--partition.max_concurrent_gpu_probes",
        type=Union[PositiveInt, Literal["auto"]],
        default="auto",
        help=(
            "Maximum number of dependency-safe GPU preflight tasks running concurrently. "
            "The default 'auto' probes one target at a time, because concurrent probes "
            "load several models from shared storage at once and storage bandwidth is not "
            "a Ray resource. Set a positive integer to opt into parallel probing when "
            "checkpoints are local or the I/O headroom is known; every probe reserves one "
            "full GPU, so the cap is also bounded by the available GPU and CPU slots."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_preflight_enabled",
        type=bool,
        default=True,
        help=(
            "Whether to profile CUDA Mapper/Filter operators before formal partitioned "
            "execution. Disable only when GPU resources and actor counts are configured "
            "explicitly."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_profile_configured_ops",
        type=bool,
        default=True,
        help=(
            "Profile CUDA Mapper/Filter operators even when resource hints are supplied. "
            "Set false to use explicit memory/num_gpus across non-replayable Pipeline stages; "
            "operators without resource hints still require preflight."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_oom_policy",
        type=Literal["fail", "adaptive"],
        default="fail",
        help=(
            "Preflight OOM policy. Adaptive retries eligible retry-safe CUDA Mappers at smaller "
            "batches and caps runtime execution at the measured batch. Requires "
            "elastic_juicer_adaptive_batching=true and skip_op_error=false."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_timeout_seconds",
        type=Optional[float],
        default=None,
        help=(
            "Optional timeout in seconds for each dependency-safe GPU preflight task. "
            "The default None disables termination while 30-second progress heartbeats "
            "remain enabled."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_warmup_batches",
        type=NonNegativeInt,
        default=1,
        help="Number of unmeasured warmup batches before GPU steady-state throughput sampling.",
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_steady_batches",
        type=PositiveInt,
        default=3,
        help="Number of batches used to estimate steady-state GPU operator throughput.",
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_sample_offset",
        type=NonNegativeInt,
        default=0,
        help=(
            "Number of leading dataset rows skipped when collecting the GPU preflight sample. "
            "Use it when the first rows are not representative; the skipped prefix is streamed, "
            "not materialized, for dataset types that support row iteration."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_sample_shuffle",
        type=bool,
        default=False,
        help=(
            "Whether to randomize dataset block order before taking the GPU preflight sample. "
            "Reads a random block instead of the first one, which avoids biased memory and "
            "throughput measurements on datasets ordered by size or source."
        ),
    )
    groups["execution"].add_argument(
        "--partition.gpu_probe_sample_seed",
        type=Optional[int],
        default=42,
        help=(
            "Seed for the shuffled GPU preflight sample, keeping repeated runs and cached probe "
            "reports comparable. Set null for a different sample on every run."
        ),
    )
    groups["execution"].add_argument(
        "--compute_flow",
        type=Optional[Dict],
        default=None,
        help="Resident GPU scheduling for ray and ray_partitioned. See docs/elasticjuicer_compute_flow.md.",
    )
    groups["execution"].add_argument(
        "--partition.execution_group_size",
        type=Union[PositiveInt, Literal["auto"]],
        default="auto",
        help=(
            "Number of logical checkpoint partitions processed by one GPU actor-pool lifecycle. "
            "'auto' uses preflight initialization and throughput measurements."
        ),
    )
    groups["execution"].add_argument(
        "--partition.max_initialization_overhead_ratio",
        type=float,
        default=0.1,
        help=(
            "Maximum estimated fraction of execution-group time spent initializing GPU models; "
            "must be between 0 and 1."
        ),
    )
    groups["execution"].add_argument(
        "--partition.target_size_mb",
        type=int,
        default=256,
        help="Target partition size in MB for the auto-mode optimizer, e.g. 128, 256, 512 or 1024. "
        "Values that produce a recommendation below an optimizer minimum are accepted and clamped with a warning. "
        "This is an estimate used for planning, not a hard memory or output-file size limit.",
    )

    groups["job"].add_argument(
        "--partition_dir",
        type=str,
        default=None,
        help="Resolved path recorded for partition metadata and external integrations. Defaults to "
        "work_dir/partitions. The built-in ray_partitioned executor splits Ray datasets directly and does "
        "not write input partition files here.",
    )

    groups["pipeline"].add_argument(
        "--custom-operator-paths", nargs="+", help="Paths to custom operator scripts or directories."
    )
    groups["execution"].add_argument(
        "--elastic_juicer_adaptive_batching",
        type=bool,
        default=False,
        help="Enable actor-local adaptive microbatches for opted-in, retry-safe CUDA Mappers in Ray mode.",
    )
    groups["observability"].add_argument("--debug", action="store_true", help="Whether to run in debug mode.")
    groups["execution"].add_argument(
        "--elastic_juicer_profile_seed",
        type=bool,
        default=False,
        help="Reuse compatible stage batch profiles within one ray_partitioned run. Requires adaptive batching.",
    )
    groups["execution"].add_argument(
        "--auto_op_parallelism",
        type=bool,
        default=True,
        help="Whether to automatically set operator parallelism.",
    )

    return parser


def _normalize_partition_size_config(cfg):
    """Validate partition-size choices and bridge the deprecated flat field."""
    flat_size = getattr(cfg, "partition_size", None)
    partition_cfg = getattr(cfg, "partition", None)
    if partition_cfg is None:
        return

    import warnings

    if isinstance(partition_cfg, dict):
        mode = partition_cfg.get("mode", "auto")
        nested_size = partition_cfg.get("size")
        configured_count = partition_cfg.get("num_of_partitions")
    else:
        mode = getattr(partition_cfg, "mode", "auto")
        nested_size = getattr(partition_cfg, "size", None)
        configured_count = getattr(partition_cfg, "num_of_partitions", None)

    manual_count_mode = mode == "manual" and configured_count != "auto"
    if manual_count_mode and nested_size is not None and configured_count is not None:
        raise ValueError(
            "partition.size and partition.num_of_partitions are mutually exclusive in manual mode; "
            "configure either a samples-per-partition target or an explicit partition count."
        )

    if flat_size is not None:
        warnings.warn(
            "--partition_size is deprecated and will be removed in a future version. Use --partition.size instead.",
            DeprecationWarning,
            stacklevel=3,
        )
        if manual_count_mode and configured_count is not None and nested_size is None:
            warnings.warn(
                "Ignoring deprecated partition_size because partition.num_of_partitions is explicitly configured "
                "in manual mode.",
                UserWarning,
                stacklevel=3,
            )
        elif nested_size is None:
            nested_size = flat_size

    should_default_count = configured_count is None and not (mode == "manual" and nested_size is not None)
    if isinstance(partition_cfg, dict):
        partition_cfg["size"] = nested_size
        if should_default_count:
            partition_cfg["num_of_partitions"] = 4
    else:
        partition_cfg.size = nested_size
        if should_default_count:
            partition_cfg.num_of_partitions = 4


def _static_recipe_fields(parser, document, destinations, issues):
    """Keep parser-declared recipe fields and defer class resolution to execution."""
    from data_juicer.core.preflight import has_class_reference, iter_config_fields

    names = {a.dest for group in parser._action_groups if group.title in RECIPE_GROUPS for a in group._group_actions}
    names.update(destinations)
    fields = {}
    for key, value in iter_config_fields(document, names):
        if key not in names:
            message = f"Unknown field {key!r}."
            matches = get_close_matches(key, names, n=1)
            if matches:
                message += f" Did you mean {matches[0]!r}?"
            issues.append(dict(code="unknown_field", path=key, message=message))
        elif key != "process" and has_class_reference(value):
            issues.append(
                dict(code="unresolved_class", path=key, message="Class references require runtime resolution.")
            )
        else:
            fields[key] = value
    return fields


def resolve_recipe_config(parser, document, *, args=None, issues=None, env=False):
    """Parse a recipe and apply global rules before initializing a job.

    CLI invocations use the parser's normal config/env/argument precedence.
    For a mapping, diagnostics can collect independent failures in one call.
    """
    from data_juicer.core.preflight import iter_config_fields

    document = document if isinstance(document, dict) else {}
    steps = document.get("process")
    steps = steps if isinstance(steps, list) else []
    used = {name for step in steps if isinstance(step, dict) for name in step if isinstance(name, str)}
    groups = _collect_config_info_from_class_docs(
        [(name, cls) for name, cls in OPERATORS.modules.items() if name in used], parser
    )
    destinations = {dest for keys in groups.values() for dest in keys}
    if issues is not None:
        document = _static_recipe_fields(parser, document, destinations, issues)
    if args is not None:
        cfg = parser.parse_args(args=args)
    else:
        try:
            cfg = parser.parse_object(deepcopy(document), env=env)
        except (TypeError, ValueError, ArgumentError) as exc:
            if issues is None:
                raise
            # Only an invalid document needs field-by-field error recovery.
            cfg = parser.get_defaults()
            names = {action.dest for action in parser._actions}
            before = len(issues)
            for key, value in iter_config_fields(document, names):
                try:
                    field = parser.parse_object({key: deepcopy(value)}, defaults=False, env=False)
                    cfg[key] = field[key]
                except (TypeError, ValueError, ArgumentError, KeyError) as error:
                    issues.append(dict(code="invalid_value", path=key, message=str(error)))
            if len(issues) == before:
                issues.append(dict(code="invalid_value", path="$", message=str(exc)))

    # Only explicit operator-wide values override the global defaults applied during setup.
    # Read their parsed values so dotted keys and nested YAML groups have identical behavior.
    overrides = Namespace()
    for key, _ in iter_config_fields(document, destinations):
        if key in destinations and key in cfg:
            overrides[key] = cfg[key]
    if issues is not None:
        # Validate the same sequence without injecting constructor or job defaults.
        update_op_process(cfg, parser, defaults=overrides)
    else:
        # Setup fills shared fields on every step. Other operator-wide options
        # seed the first occurrence only, through the parsed defaults below.
        shared = _global_op_attrs(cfg)
        for step in cfg.process or []:
            if not isinstance(step, dict) or len(step) != 1:
                continue
            name, values = next(iter(step.items()))
            if name in overrides and (values is None or isinstance(values, dict)):
                explicit = {k: v for k, v in overrides[name].items() if k in shared}
                step[name] = {**explicit, **(values or {})}
    return _normalize_recipe_config(cfg, issues)


def _normalize_fusion_config(cfg):
    cfg.fusion_strategy = normalize_fusion_strategy(cfg.fusion_strategy)


def _normalize_recipe_config(cfg, issues=None):
    from data_juicer.core.elasticjuicer.compute_flow import compute_flow_config

    def apply(path, rule, *args):
        try:
            return rule(cfg, *args)
        except (AttributeError, TypeError, ValueError, NotImplementedError) as exc:
            if issues is None:
                raise
            if str(exc).startswith("elastic_juicer_profile_seed"):
                path = "elastic_juicer_profile_seed"
            issues.append(dict(code="invalid_combination", path=getattr(exc, "path", path), message=str(exc)))

    apply("partition", _normalize_partition_size_config)
    options = apply("compute_flow", compute_flow_config)
    apply("elastic_juicer_adaptive_batching", validate_adaptive_batching_config)
    # Plain Ray only probes inside Compute Flow. Partitioned Ray also probes ordinary jobs.
    if options is not None and (cfg.get("executor_type") == "ray_partitioned" or options.enabled):
        from data_juicer.core.executor.ray_gpu_resources import (
            validate_gpu_probe_oom_policy,
        )

        partition = cfg.get("partition") or {}
        if partition.get("gpu_preflight_enabled", True):
            apply("partition.gpu_probe_oom_policy", validate_gpu_probe_oom_policy, partition, options)
    if cfg.get("op_fusion", False):
        apply("fusion_strategy", _normalize_fusion_config)

    apply("resume", resolve_job_id)
    apply("work_dir", _resolve_work_dir)
    if cfg.get("job_id") and cfg.get("work_dir") is not None:
        apply("work_dir", _expand_job_directories)
    return cfg


def _resolve_work_dir(cfg):
    if cfg.work_dir is None:
        remote = urlparse(cfg.export_path).scheme.lower() in ("s3", "hdfs")
        cfg.work_dir = os.path.abspath("./outputs") if remote else os.path.dirname(os.path.abspath(cfg.export_path))
    if urlparse(cfg.export_path).scheme.lower() not in ("s3", "hdfs"):
        cfg.export_path = os.path.abspath(cfg.export_path)
    validate_work_dir_config(cfg.work_dir)


def init_configs(
    args: Optional[List[str]] = None, allow_auto: bool = False, load_configs_only=False, *, exit_on_error=True, **kwargs
):
    """
    initialize the jsonargparse parser and parse configs from one of:
        1. POSIX-style commands line args;
        2. config files in yaml (json and jsonnet supersets);
        3. environment variables
        4. hard-coded defaults

    :param args: list of params, e.g., ['--config', 'cfg.yaml'], default None.
    :param allow_auto: whether --auto is allowed (only True for analyzer entries)
    :param load_configs_only: whether to load the configs only, not including backing up config files, display them, and
        setting up logger.
    :return: a global cfg object used by the DefaultExecutor or Analyzer
    """
    # Backwards compatibility: accept deprecated `which_entry` keyword
    if "which_entry" in kwargs:
        import warnings

        warnings.warn(
            "The 'which_entry' parameter is deprecated. " "Use 'allow_auto=True' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        which_entry = kwargs.pop("which_entry")
        if not allow_auto and which_entry is not None:
            from data_juicer.core.analyzer import Analyzer

            allow_auto = isinstance(which_entry, Analyzer)
    if kwargs:
        raise TypeError(f"init_configs() got unexpected keyword arguments: " f"{list(kwargs.keys())}")
    return _init_configs(sys.argv[1:] if args is None else args, allow_auto, load_configs_only, exit_on_error)


def _init_configs(args, allow_auto, load_configs_only, exit_on_error, *, mapping=None):
    # Optional: stdlib json for HF datasets JSONL (avoids ujson "Value is too big!")
    from data_juicer.utils.datasets_json_compat import (
        apply_stdlib_json_patch_for_datasets,
    )

    apply_stdlib_json_patch_for_datasets()

    with timing_context("Total config initialization time"):
        with timing_context("Initializing parser"):
            parser = build_base_parser()
            parser.exit_on_error = exit_on_error
            if mapping is None:
                selector = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
                config_action = next(action for action in parser._actions if action.dest == "config")
                selector.add_argument("--config", default=os.environ.get(get_env_var(parser, config_action)))
                selected, _ = selector.parse_known_args(args)
                document = {}
                if selected.config and os.path.isfile(selected.config):
                    try:
                        with open(selected.config, encoding="utf-8") as stream:
                            document = yaml.safe_load(stream)
                    except yaml.YAMLError as exc:
                        parser.error(str(exc))
                cfg = resolve_recipe_config(parser, document, args=args)
            else:
                document = mapping
                cfg = resolve_recipe_config(parser, document, env=parser.default_env)

        if cfg.auto and not allow_auto:
            raise NotImplementedError("--auto argument can only be used for analyzer!")
        if cfg.executor_type == "ray":
            os.environ[RAY_JOB_ENV_VAR] = "1"
        if cfg.custom_operator_paths:
            load_custom_operators(cfg.custom_operator_paths)

        with timing_context("Initializing setup from config"):
            cfg = _setup_resolved_config(cfg, load_configs_only)

        with timing_context("Updating operator process"):
            cfg = update_op_process(cfg, parser)

        if not load_configs_only:
            _record_job_recipe(cfg, document, args, from_mapping=mapping is not None)
            display_config(cfg)

        global global_cfg, global_parser
        global_cfg = cfg
        global_parser = parser

        if cfg.get("debug", False):
            logger.debug("In DEBUG mode.")

        return cfg


def update_ds_cache_dir_and_related_vars(new_ds_cache_path):
    from pathlib import Path

    from datasets import config

    # update the HF_DATASETS_CACHE
    config.HF_DATASETS_CACHE = Path(new_ds_cache_path)
    # and two more PATHS that depend on HF_DATASETS_CACHE
    # - path to store downloaded datasets (e.g. remote datasets)
    config.DEFAULT_DOWNLOADED_DATASETS_PATH = os.path.join(config.HF_DATASETS_CACHE, config.DOWNLOADED_DATASETS_DIR)
    config.DOWNLOADED_DATASETS_PATH = Path(config.DEFAULT_DOWNLOADED_DATASETS_PATH)
    # - path to store extracted datasets (e.g. xxx.jsonl.zst)
    config.DEFAULT_EXTRACTED_DATASETS_PATH = os.path.join(
        config.DEFAULT_DOWNLOADED_DATASETS_PATH, config.EXTRACTED_DATASETS_DIR
    )
    config.EXTRACTED_DATASETS_PATH = Path(config.DEFAULT_EXTRACTED_DATASETS_PATH)


def normalize_fusion_strategy(value):
    strategy = value.lower()
    if strategy not in FUSION_STRATEGIES:
        raise NotImplementedError(f"Unsupported OP fusion strategy [{strategy}]. Should be one of {FUSION_STRATEGIES}.")
    return strategy


def validate_adaptive_batching_config(cfg):
    if cfg.get("elastic_juicer_adaptive_batching", False):
        if cfg.get("executor_type", "default") not in ("ray", "ray_partitioned"):
            raise ValueError("elastic_juicer_adaptive_batching requires a Ray executor")
        if cfg.get("op_fusion", False):
            raise ValueError("elastic_juicer_adaptive_batching currently requires op_fusion=false")

    if cfg.get("elastic_juicer_profile_seed", False):
        if not cfg.get("elastic_juicer_adaptive_batching", False):
            raise ValueError("elastic_juicer_profile_seed requires elastic_juicer_adaptive_batching=true")
        if cfg.get("executor_type", "default") != "ray_partitioned":
            raise ValueError("elastic_juicer_profile_seed currently requires ray_partitioned")


def init_setup_from_cfg(cfg: Namespace, load_configs_only=False):
    """
    Do some extra setup tasks after parsing config file or command line.

    1. create working directory and logs directory
    2. update cache directory
    3. update checkpoint and `temp_dir` of tempfile

    :param cfg: an original cfg
    :param cfg: an updated cfg
    """

    return _setup_resolved_config(_normalize_recipe_config(cfg), load_configs_only)


def _setup_resolved_config(cfg, load_configs_only):
    _is_remote = urlparse(cfg.export_path).scheme.lower() in ("s3", "hdfs")

    timestamp = time.strftime("%Y%m%d%H%M%S", time.localtime(time.time()))
    if not load_configs_only:
        # Keep logs in event_log_dir even when the export lives several directories above it.
        export_name = os.path.basename(urlparse(cfg.export_path).path if _is_remote else cfg.export_path)
        if not os.path.exists(cfg.event_log_dir):
            os.makedirs(cfg.event_log_dir, exist_ok=True)
        logfile_name = f"export_{export_name}_time_{timestamp}.txt"
        setup_logger(
            save_dir=cfg.event_log_dir,
            filename=logfile_name,
            level="DEBUG" if cfg.get("debug", False) else "INFO",
            redirect=cfg.get("executor_type", "default") == "default",
        )

    # check and get dataset dir
    if cfg.get("dataset_path", None) and os.path.exists(cfg.dataset_path):
        logger.info("dataset_path config is set and a valid local path")
        cfg.dataset_path = os.path.abspath(cfg.dataset_path)
    elif cfg.get("dataset_path", "") == "" and cfg.get("dataset", None):
        logger.info("dataset_path config is empty; dataset is present")
    else:
        logger.warning(
            f"dataset_path [{redact_sensitive_config(cfg.get('dataset_path', ''))}] is not a valid "
            f"local path, AND dataset is not present. "
            f"Please check and retry, otherwise we "
            f"will treat dataset_path as a remote dataset or a "
            f"mixture of several datasets."
        )

    # check number of processes np
    from data_juicer.utils.resource_utils import cpu_count

    sys_cpu_count = cpu_count(cfg)
    if cfg.get("np", None) and cfg.np > sys_cpu_count:
        logger.warning(
            f"Number of processes `np` is set as [{cfg.np}], which "
            f"is larger than the cpu count [{sys_cpu_count}]. Due "
            f"to the data processing of Data-Juicer is a "
            f"computation-intensive task, we recommend to set it to"
            f" a value <= cpu count. Set it to [{sys_cpu_count}] "
            f"here."
        )
        cfg.np = sys_cpu_count

    # whether or not to use cache management
    # disabling the cache or using checkpoint explicitly will turn off the
    # cache management.
    if not cfg.get("use_cache", True) or cfg.get("use_checkpoint", False):
        logger.warning("Cache management of datasets is disabled.")
        from datasets import disable_caching

        disable_caching()
        cfg.use_cache = False

        # disabled cache compression when cache is disabled
        if cfg.cache_compress:
            logger.warning("Disable cache compression due to disabled cache.")
            cfg.cache_compress = None

        # when disabling cache, enable the temp_dir argument
        logger.warning(f"Set temp directory to store temp files to " f"[{cfg.temp_dir}].")
        import tempfile

        if cfg.temp_dir is not None and not os.path.exists(cfg.temp_dir):
            os.makedirs(cfg.temp_dir, exist_ok=True)
        tempfile.tempdir = cfg.temp_dir

    # encryption mode: force disable HF cache to prevent plaintext Arrow files
    # from being persisted to disk, and validate the key early.
    if cfg.get("decrypt_after_reading", False) or cfg.get("encrypt_before_export", False):
        if cfg.get("use_cache", True):
            logger.warning(
                "Encryption mode is enabled: forcing use_cache=False to "
                "prevent plaintext Arrow cache files from being written to disk."
            )
            from datasets import disable_caching

            disable_caching()
            cfg.use_cache = False
            if cfg.cache_compress:
                logger.warning("Disable cache compression due to disabled cache.")
                cfg.cache_compress = None
            import tempfile

            logger.warning(
                f"Set temp directory to store temp files to [{cfg.temp_dir}]. "
                "For maximum security, set temp_dir to a memory-backed "
                "filesystem such as /dev/shm."
            )
            if cfg.temp_dir is not None and not os.path.exists(cfg.temp_dir):
                os.makedirs(cfg.temp_dir, exist_ok=True)
            tempfile.tempdir = cfg.temp_dir
        # Validate key availability early so the job fails fast on
        # misconfiguration rather than deep into processing.
        from data_juicer.utils.encryption_utils import load_fernet_key

        load_fernet_key(cfg.get("encryption_key_path", None))

    if cfg.get("op_fusion", False):
        cfg.use_checkpoint = False

    # update huggingface datasets cache directory only when ds_cache_dir is set
    from datasets import config

    if cfg.get("ds_cache_dir", None) is not None:
        logger.warning(
            f"Set dataset cache directory to {cfg.ds_cache_dir} "
            f"using the ds_cache_dir argument, which is "
            f"{config.HF_DATASETS_CACHE} before based on the env "
            f"variable HF_DATASETS_CACHE."
        )
        update_ds_cache_dir_and_related_vars(cfg.ds_cache_dir)
    else:
        cfg.ds_cache_dir = str(config.HF_DATASETS_CACHE)

    # add all filters that produce stats
    if cfg.get("auto", False):
        cfg.process = load_ops_with_stats_meta()

    # Apply text_key modification during initializing configs
    # users can freely specify text_key for different ops using `text_key`
    # otherwise, use the first global text key or the default for text operators.
    cfg.text_keys = cfg.get("text_keys", "text")

    SpecialTokens.image = cfg.get("image_special_token", SpecialTokens.image)
    SpecialTokens.audio = cfg.get("audio_special_token", SpecialTokens.audio)
    SpecialTokens.video = cfg.get("video_special_token", SpecialTokens.video)
    SpecialTokens.eoc = cfg.get("eoc_special_token", SpecialTokens.eoc)

    cfg.process = update_op_attr(cfg.process, _global_op_attrs(cfg))
    return cfg


def _global_op_attrs(cfg):
    text_keys = cfg.get("text_keys", "text")
    op_attrs = {
        "text_key": next(iter(text_keys), "text") if isinstance(text_keys, list) else text_keys,
        "image_key": cfg.get("image_key", "images"),
        "audio_key": cfg.get("audio_key", "audios"),
        "video_key": cfg.get("video_key", "videos"),
        "image_bytes_key": cfg.get("image_bytes_key", "image_bytes"),
        "turbo": cfg.get("turbo", False),
        "skip_op_error": cfg.get("skip_op_error", True),
        "auto_op_parallelism": cfg.get("auto_op_parallelism", True),
        "work_dir": cfg.work_dir,
    }
    # ``np`` controls local multiprocessing.  A partitioned Ray pipeline
    # uses it for data-loading and partition sizing, while operator actor
    # parallelism is resolved after GPU preflight from the Ray cluster.
    # Injecting it here would turn the default ``np`` into an explicit actor
    # budget and disable that automatic planning.
    if cfg.get("executor_type", "default") != "ray_partitioned" and not is_ray_mode():
        op_attrs.update({"num_proc": cfg.get("np", None)})
    return op_attrs


def load_ops_with_stats_meta():
    import pkgutil

    import data_juicer.ops.filter as djfilter
    from data_juicer.ops import NON_STATS_FILTERS, TAGGING_OPS

    stats_filters = [
        {filter_name: {}}
        for _, filter_name, _ in pkgutil.iter_modules(djfilter.__path__)
        if filter_name not in NON_STATS_FILTERS.modules
    ]
    # Auto mode has no recipe values for mandatory tagging parameters.
    meta_ops = []
    for name, cls in TAGGING_OPS.modules.items():
        _, actions = operator_schema(name, cls)
        if not any(action.required for action in actions.values()):
            meta_ops.append({name: {}})
    return stats_filters + meta_ops


def update_op_attr(op_list: list, attr_dict: dict = None):
    if not attr_dict:
        return op_list
    for step in op_list or []:
        if not isinstance(step, dict) or len(step) != 1:
            continue  # Leave malformed entries intact for the process preflight.
        name, params = next(iter(step.items()))
        if params is None:
            step[name] = attr_dict.copy()
        elif isinstance(params, dict):
            for key, value in attr_dict.items():
                if params.get(key) is None:
                    params[key] = value
    return op_list or []


def _collect_config_info_from_class_docs(configurable_ops, parser):
    """
    Add ops and its params to parser for command line with optimized performance.
    """
    with timing_context("Collecting operator configuration info"):
        op_params = {}

        # Add arguments for all provided operators
        for op_name, op_class in configurable_ops:
            op_params[op_name] = add_operator_arguments(parser, op_name, op_class, step_defaults=True)

        return op_params


def sort_op_by_types_and_names(op_name_classes):
    """
    Split ops items by op type and sort them to sub-ops by name, then concat
    together.

    :param op_name_classes: a list of op modules
    :return: sorted op list , each item is a pair of op_name and
        op_class
    """
    with timing_context("Sorting operators by types and names"):
        mapper_ops = [(name, c) for (name, c) in op_name_classes if "mapper" in name]
        filter_ops = [(name, c) for (name, c) in op_name_classes if "filter" in name]
        deduplicator_ops = [(name, c) for (name, c) in op_name_classes if "deduplicator" in name]
        selector_ops = [(name, c) for (name, c) in op_name_classes if "selector" in name]
        grouper_ops = [(name, c) for (name, c) in op_name_classes if "grouper" in name]
        aggregator_ops = [(name, c) for (name, c) in op_name_classes if "aggregator" in name]
        ops_sorted_by_types = (
            sorted(mapper_ops)
            + sorted(filter_ops)
            + sorted(deduplicator_ops)
            + sorted(selector_ops)
            + sorted(grouper_ops)
            + sorted(aggregator_ops)
        )
        return ops_sorted_by_types


def _merge_step_params(base, supplied):
    """Keep nested options across steps without sharing mutable values."""
    merged = deepcopy(base)
    for key, value in supplied.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merged[key] = _merge_step_params(base[key], value)
        else:
            merged[key] = value
    return merged


def update_op_process(cfg, parser, used_ops=None, *, defaults=None):
    """Merge each step into the previous configuration of the same operator."""
    defaults = cfg if defaults is None else defaults
    previous = {}
    cli_fields = {}
    for arg in getattr(parser, "args", ()) or ():
        option = arg.split("=", 1)[0]
        if option.startswith("--") and "." in option:
            name, key = option[2:].split(".", 1)
            cli_fields.setdefault(name, set()).add(key)

    for step in cfg.process or []:
        if not isinstance(step, dict) or len(step) != 1:
            continue
        name, params = next(iter(step.items()))
        if not isinstance(name, str) or (params is not None and not isinstance(params, dict)):
            continue
        base = previous.get(name, defaults.get(name))
        if isinstance(base, Namespace):
            base = base.as_dict()
        if not isinstance(base, dict):
            base = {}
        # CLI values already in the parsed defaults win at every occurrence.
        supplied = {k: v for k, v in (params or {}).items() if k not in cli_fields.get(name, ())}
        step[name] = previous[name] = _merge_step_params(base, supplied)
    return cfg


def namespace_to_arg_list(namespace, prefix="", includes=None, excludes=None, exclude_prefixes=None):
    arg_list = []
    exclude_prefixes = exclude_prefixes or ()

    for key, value in vars(namespace).items():
        concat_key = f"{prefix}{key}"
        if exclude_prefixes and (
            concat_key in exclude_prefixes
            or any(concat_key.startswith(p + ".") for p in exclude_prefixes if "." not in p)
        ):
            continue
        if issubclass(type(value), Namespace):
            nested_args = namespace_to_arg_list(
                value,
                f"{prefix}{key}.",
                includes=includes,
                excludes=excludes,
                exclude_prefixes=exclude_prefixes,
            )
            arg_list.extend(nested_args)
        elif value is not None:
            if includes is not None and concat_key not in includes:
                continue
            if excludes is not None and concat_key in excludes:
                continue
            if key == "process":
                arg_list.append(f"--{concat_key}={json.dumps(value, ensure_ascii=False)}")
            else:
                arg_list.append(f"--{concat_key}={value}")

    return arg_list


def _record_job_recipe(cfg, document, args, *, from_mapping):
    """Keep the original source of a job authoritative across retries."""
    backups = mapping_backups(cfg)
    if from_mapping or (backups and cfg.executor_type == "ray_partitioned" and cfg._user_provided_job_id):
        # A mapping has no CLI overrides. A file replay of its snapshot may
        # supply job selection flags, as in the ordinary CLI resume command.
        if not from_mapping and _parse_cli_to_config(args).keys() - {"config", "resume", "job_id", "work_dir"}:
            raise ValueError("Cannot resume a mapping recipe with additional CLI overrides.")
        backup, cfg._same_yaml_config = record_mapping_recipe(document, cfg, backups)
        cfg.backed_up_config_path = str(backup)
        if from_mapping:
            cfg.config = [str(backup)]
        return

    if cfg.job_id:
        cfg._same_yaml_config = validate_config_for_resumption(cfg, cfg.work_dir, args)
    if not cfg._resume_requested:
        config_backup(cfg, original_args=args)


def save_cli_arguments(cfg: Namespace, original_args: Optional[List[str]] = None):
    """Save CLI arguments to cli.yaml in the work directory."""
    if not hasattr(cfg, "work_dir") or not cfg.work_dir:
        return

    if original_args is None:
        original_args = getattr(cfg, "_original_args", None)
    if original_args is None:
        original_args = sys.argv[1:]

    if not original_args:
        logger.warning("No CLI arguments available to save")
        return

    # Create cli.yaml in work directory
    cli_path = os.path.join(cfg.work_dir, "cli.yaml")

    # Convert args to a simple format
    cli_data = {"arguments": original_args}

    # Save as YAML
    import yaml

    with open(cli_path, "w") as f:
        yaml.dump(cli_data, f, default_flow_style=False, indent=2)

    logger.info(f"💾 Saved CLI arguments to: {cli_path}")


def validate_config_for_resumption(cfg: Namespace, work_dir: str, original_args: List[str] = None) -> bool:
    """Validate that the current config matches the job's saved config for safe resumption.

    Does verbatim comparison between:
    1. The original recipe and cli.yaml saved during job creation
    2. Current config (from current command)

    Sets cfg._same_yaml_config = True/False for the executor to use.
    """
    try:
        from pathlib import Path

        job_dir = Path(work_dir)
        cli_file = job_dir / "cli.yaml"
        saved_args = []
        if cli_file.is_file():
            with cli_file.open() as f:
                saved_args = yaml.safe_load(f).get("arguments", [])

        # The backup keeps the original recipe's basename, including its suffix.
        original_config_file = None
        for index, arg in enumerate(saved_args):
            option, separator, value = arg.partition("=")
            if option == "--config":
                if not separator:
                    value = saved_args[index + 1]
                original_config_file = job_dir / Path(value).name
                break
        else:
            # Older jobs may have CLI overrides without a recorded recipe path.
            candidates = list(job_dir.glob("*.yaml")) + list(job_dir.glob("*.yml"))
            original_config_file = next((path for path in candidates if path.name != "cli.yaml"), None)

        if original_config_file is None or original_config_file == cli_file or not original_config_file.is_file():
            logger.warning(f"No original config file found in work directory: {work_dir}")
            cfg._same_yaml_config = False
            return False

        # 1. Direct file comparison for config files
        current_config_file = cfg.config[0] if hasattr(cfg, "config") and cfg.config else None
        if not current_config_file:
            logger.error("No current config file found")
            cfg._same_yaml_config = False
            return False

        with open(original_config_file, "r") as f:
            original_config_content = f.read()
        with open(current_config_file, "r") as f:
            current_config_content = f.read()

        config_match = original_config_content.strip() == current_config_content.strip()

        # 2. Per-key comparison for CLI arguments
        cli_config = _parse_cli_to_config(saved_args)

        # Get current CLI arguments from the original args passed to init_configs
        current_cli_args = original_args
        if current_cli_args is None:
            current_cli_args = sys.argv[1:]

        current_cli_config = _parse_cli_to_config(current_cli_args)

        # Compare CLI arguments per key
        cli_differences = []
        all_cli_keys = set(cli_config.keys()) | set(current_cli_config.keys())
        excluded_keys = {
            "config",
            "_original_args",
            "backed_up_config_path",
            "_same_yaml_config",
            "job_id",
            "resume",
            "work_dir",
        }

        for key in all_cli_keys:
            if key in excluded_keys:
                continue

            original_value = cli_config.get(key)
            current_value = current_cli_config.get(key)

            if original_value != current_value:
                cli_differences.append({"key": key, "original": original_value, "current": current_value})

        cli_match = len(cli_differences) == 0

        if not config_match or not cli_match:
            logger.error("❌ Config validation failed - configurations don't match:")
            if not config_match:
                logger.error("   [config] Config file content differs")
            if not cli_match:
                logger.error("   [cli] CLI arguments differ:")
                for diff in cli_differences:
                    key = diff["key"]
                    original = redact_sensitive_config({key: diff["original"]})[key]
                    current = redact_sensitive_config({key: diff["current"]})[key]
                    logger.error(f"      {key}: {original} → {current}")
            logger.error("💡 Use the same config file and CLI arguments for resumption")
            cfg._same_yaml_config = False
            return False

        logger.info("✅ Config validation passed - configurations match exactly")
        cfg._same_yaml_config = True
        return True

    except Exception as e:
        logger.error(f"Error validating config for resumption: {e}")
        cfg._same_yaml_config = False
        return False


def _parse_cli_to_config(cli_args: list) -> dict:
    """
    Parse CLI arguments into config dictionary format using the global parser.

    This ensures proper handling of:
    - --key=value syntax
    - Arguments with spaces
    - Multiple values (nargs='+')
    - Complex type conversions

    Args:
        cli_args: List of CLI arguments to parse

    Returns:
        Dictionary of parsed configuration values
    """
    if not cli_args:
        return {}

    # If global_parser is available, use it for robust parsing
    if global_parser:
        try:
            # For comparison purposes, we only care about override arguments, not the config file
            # Filter out --config and --auto since they're handled separately
            filtered_args = []
            i = 0
            while i < len(cli_args):
                arg = cli_args[i]
                if arg == "--config" or arg == "--auto":
                    # Skip --config/--auto and its value (if any)
                    if i + 1 < len(cli_args) and not cli_args[i + 1].startswith("--"):
                        i += 2
                    else:
                        i += 1
                elif arg.startswith("--"):
                    # Keep other flags
                    filtered_args.append(arg)
                    i += 1
                elif filtered_args:
                    # Keep values that follow flags
                    filtered_args.append(arg)
                    i += 1
                else:
                    # Skip positional arguments (e.g., pytest test names)
                    i += 1

            # If no override args, return empty dict
            if not filtered_args:
                return {}

            # Add --auto to satisfy the required argument (we'll filter it out later)
            temp_cli_args = ["--auto"] + filtered_args

            # Use parse_known_args to handle unrecognized arguments gracefully
            parsed_cfg, unknown = global_parser.parse_known_args(temp_cli_args)
            # Convert to dict for comparison
            config_dict = namespace_to_dict(parsed_cfg)

            # Remove arguments we don't want to compare
            config_dict.pop("config", None)
            config_dict.pop("auto", None)

            return config_dict
        except (Exception, SystemExit) as e:
            logger.debug(f"Failed to parse CLI args with global_parser: {e}. Falling back to manual parsing.")

    # Fallback to improved manual parsing if parser not available
    config = {}
    i = 0

    while i < len(cli_args):
        arg = cli_args[i]

        if arg.startswith("--"):
            # Handle --key=value syntax
            if "=" in arg:
                key, value = arg[2:].split("=", 1)
                config[key] = _parse_value(value)
                i += 1
            else:
                key = arg[2:]

                # Collect all values until next flag
                values = []
                j = i + 1
                while j < len(cli_args) and not cli_args[j].startswith("--"):
                    values.append(cli_args[j])
                    j += 1

                if values:
                    # If multiple values, keep as list; otherwise, single value
                    if len(values) == 1:
                        config[key] = _parse_value(values[0])
                    else:
                        config[key] = [_parse_value(v) for v in values]
                    i = j
                else:
                    # Boolean flag (no value)
                    config[key] = True
                    i += 1
        else:
            i += 1

    return config


def _parse_value(value: str):
    """Parse a string value to its appropriate type."""
    # Try to parse as different types
    if value.lower() in ["true", "false"]:
        return value.lower() == "true"

    try:
        # Try int first
        if "." not in value and "e" not in value.lower():
            return int(value)
    except ValueError:
        pass

    try:
        # Try float
        return float(value)
    except ValueError:
        pass

    # Return as string
    return value


def config_backup(cfg: Namespace, original_args: Optional[List[str]] = None):
    # A resume must keep the original recipe and argument snapshot for future attempts.
    if cfg.get("_resume_requested", False) or not cfg.get("config", None):
        return
    cfg_path = os.path.abspath(cfg.config[0])

    # Use the backed_up_config_path which should be set by resolve_job_directories
    if hasattr(cfg, "backed_up_config_path"):
        target_path = cfg.backed_up_config_path
    else:
        # Fallback: use work_dir with original filename
        work_dir = cfg.work_dir
        original_config_name = os.path.basename(cfg_path)
        target_path = os.path.join(work_dir, original_config_name)

    if not os.path.exists(target_path):
        logger.info(f"Back up the input config file [{cfg_path}] to [{target_path}]")
        shutil.copyfile(cfg_path, target_path)
    else:
        logger.info(f"Config file [{cfg_path}] already exists at [{target_path}]")

    # Also save CLI arguments
    save_cli_arguments(cfg, original_args=original_args)


def display_config(cfg: Namespace):
    import pprint

    from tabulate import tabulate

    table_header = ["key", "values"]

    # remove ops outside the process list for better displaying
    shown_cfg = cfg.clone()
    for op in OPERATORS.modules.keys():
        _ = shown_cfg.pop(op)

    # construct the table as 2 columns
    config_table = [(k, pprint.pformat(v, compact=True)) for k, v in redact_sensitive_config(shown_cfg).items()]
    table = tabulate(config_table, headers=table_header, tablefmt="fancy_grid")

    logger.info("Configuration table: ")
    print(table)


def export_config(
    cfg: Namespace,
    path: str,
    format: str = "yaml",
    skip_none: bool = True,
    skip_check: bool = True,
    overwrite: bool = False,
    multifile: bool = True,
):
    """
    Save the config object, some params are from jsonargparse

    :param cfg: cfg object to save (Namespace type)
    :param path: the save path
    :param format: 'yaml', 'json', 'json_indented', 'parser_mode'
    :param skip_none: Whether to exclude entries whose value is None.
    :param skip_check: Whether to skip parser checking.
    :param overwrite: Whether to overwrite existing files.
    :param multifile: Whether to save multiple config files
        by using the __path__ metas.

    :return:
    """
    # remove ops outside the process list for better displaying
    cfg_to_export = cfg.clone()
    cfg_to_export = prepare_cfgs_for_export(cfg_to_export)

    if not global_parser:
        init_configs()  # enable the customized type parser
    if isinstance(cfg_to_export, Namespace):
        cfg_to_export = namespace_to_dict(cfg_to_export)
    global_parser.save(
        cfg=cfg_to_export,
        path=path,
        format=format,
        skip_none=skip_none,
        skip_check=skip_check,
        overwrite=overwrite,
        multifile=multifile,
    )

    logger.info(f"Saved the configuration in {path}")


def merge_config(ori_cfg: Namespace, new_cfg: Namespace):
    """
    Merge configuration from new_cfg into ori_cfg

    :param ori_cfg: the original configuration object, whose type is
        expected as namespace from jsonargparse
    :param new_cfg: the configuration object to be merged, whose type is
        expected as dict or namespace from jsonargparse

    :return: cfg_after_merge
    """
    try:
        ori_specified_op_names = set()
        ori_specified_op_idx = {}  # {op_name: op_order}

        for op_order, op_in_process in enumerate(ori_cfg.process):
            op_name = list(op_in_process.keys())[0]
            ori_specified_op_names.add(op_name)
            ori_specified_op_idx[op_name] = op_order

        for new_k, new_v in new_cfg.items():
            # merge parameters other than `cfg.process` and DJ-OPs
            if new_k in ori_cfg and new_k != "process" and "." not in new_k:
                logger.info("=" * 15)
                logger.info(f"Before merging, the cfg item is: {redact_sensitive_config({new_k: ori_cfg[new_k]})}")
                ori_cfg[new_k] = new_v
                logger.info(f"After merging,  the cfg item is: {redact_sensitive_config({new_k: new_v})}")
                logger.info("=" * 15)
            else:
                # merge parameters of DJ-OPs into cfg.process
                # for nested style, e.g., `remove_table_text_mapper.min_col: 2`
                key_as_groups = new_k.split(".")
                if len(key_as_groups) > 1 and key_as_groups[0] in ori_specified_op_names:
                    op_name, para_name = key_as_groups[0], key_as_groups[1]
                    op_order = ori_specified_op_idx[op_name]
                    ori_cfg_val = ori_cfg.process[op_order][op_name][para_name]
                    logger.info("=" * 15)
                    logger.info(f"Before merging, the cfg item is: {redact_sensitive_config({new_k: ori_cfg_val})}")
                    ori_cfg.process[op_order][op_name][para_name] = new_v
                    logger.info(f"After merging,  the cfg item is: {redact_sensitive_config({new_k: new_v})}")
                    logger.info("=" * 15)

        ori_cfg = init_setup_from_cfg(ori_cfg)

        # copy the config file into the work directory
        config_backup(ori_cfg)

        return ori_cfg

    except ArgumentError:
        logger.error("Config merge failed")


def prepare_side_configs(ori_config: Union[str, Namespace, Dict]):
    """
    parse the config if ori_config is a string of a config file path with
        yaml, yml or json format

    :param ori_config: a config dict or a string of a config file path with
        yaml, yml or json format

    :return: a config dict
    """

    if isinstance(ori_config, str):
        # config path
        if ori_config.endswith(".yaml") or ori_config.endswith(".yml"):
            with open(ori_config) as fin:
                config = yaml.safe_load(fin)
        elif ori_config.endswith(".json"):
            with open(ori_config) as fin:
                config = json.load(fin)
        else:
            raise TypeError(
                f"Unrecognized config file type: [{ori_config}]. "
                f'Should be one of the types [".yaml", ".yml", '
                f'".json"].'
            )
    elif isinstance(ori_config, dict) or isinstance(ori_config, Namespace):
        config = ori_config
    else:
        raise TypeError(f"Unrecognized side config type: [{type(ori_config)}].")

    return config


def get_init_configs(cfg: Union[Namespace, Dict], load_configs_only: bool = True):
    """
    set init configs of data-juicer for cfg
    """
    if isinstance(cfg, Namespace):
        cfg = namespace_to_dict(cfg)
        cfg.pop("config", None)

    # Remove internal attributes that are not part of the configuration schema
    # to avoid validation errors when re-initializing the config
    if isinstance(cfg, dict):
        cfg = cfg.copy()
        # Remove internal attributes that are added during config processing
        internal_attrs = [
            "_user_provided_job_id",
            "_resume_requested",
            "_same_yaml_config",
            "metadata_dir",
            "results_dir",
            "event_log_file",
            "job_summary_file",
            "backed_up_config_path",
        ]
        for attr in internal_attrs:
            cfg.pop(attr, None)

    return init_recipe_mapping(prepare_cfgs_for_export(cfg), load_configs_only=load_configs_only, exit_on_error=True)


def init_recipe_mapping(cfg, *, load_configs_only=False, allow_auto=False, exit_on_error=False):
    """Initialize a raw recipe dictionary with the same parser and setup as a recipe file."""
    # Keep the JSON recipe data model (e.g. tuples become lists) without a temporary file.
    document = json.loads(json.dumps(cfg))
    return _init_configs([], allow_auto, load_configs_only, exit_on_error, mapping=document)


def get_default_cfg():
    """Get default config values from config_min.yaml"""
    cfg = Namespace()

    # Get path to config_min.yaml
    config_dir = os.path.dirname(os.path.abspath(__file__))
    default_config_path = os.path.join(config_dir, "config_min.yaml")

    # Load default values from yaml
    with open(default_config_path, "r", encoding="utf-8") as f:
        defaults = yaml.safe_load(f)

    # Convert to flat dictionary for namespace
    flat_defaults = {
        # Add other top-level keys from config_min.yaml
        **defaults
    }

    # Update cfg with defaults
    for key, value in flat_defaults.items():
        if not hasattr(cfg, key):
            setattr(cfg, key, value)

    return cfg


def prepare_cfgs_for_export(cfg):
    # 1. convert Path to str
    if cfg.get("config"):
        cfg["config"] = [str(p) for p in cfg["config"]]
    # 2. remove level-1 op cfgs outside the process list
    for op in OPERATORS.modules.keys():
        if op in cfg:
            _ = cfg.pop(op)
    return cfg


def resolve_job_id(cfg):
    """Resolve or auto-generate job_id and set it on cfg."""
    job_id = getattr(cfg, "job_id", None)
    resume_id = getattr(cfg, "resume", None)

    if resume_id is not None:
        if job_id is not None and job_id != resume_id:
            raise ValueError("--resume and --job_id must refer to the same job when both are provided.")
        if getattr(cfg, "executor_type", "ray_partitioned") != "ray_partitioned":
            raise ValueError("--resume is only supported by the ray_partitioned executor.")
        setattr(cfg, "job_id", resume_id)
        setattr(cfg, "_user_provided_job_id", True)
        setattr(cfg, "_resume_requested", True)
        return cfg

    setattr(cfg, "_resume_requested", False)

    # Track whether job_id was user-provided
    if job_id is not None:
        # User explicitly provided a job_id
        setattr(cfg, "_user_provided_job_id", True)
    else:
        # No job_id provided by user
        setattr(cfg, "_user_provided_job_id", False)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        short_hash = uuid.uuid4().hex[:6]
        job_id = f"{timestamp}_{short_hash}"
        setattr(cfg, "job_id", job_id)
    return cfg


def validate_work_dir_config(work_dir: str) -> None:
    """
    Validate work_dir configuration to ensure {job_id} placement rules are followed.

    Args:
        work_dir: The work_dir string to validate

    Raises:
        ValueError: If {job_id} is not at the end of the path
    """
    if "{job_id}" in work_dir:
        # Check if {job_id} is at the end of the path
        if not work_dir.rstrip("/").endswith("{job_id}"):
            raise ValueError(
                f"Invalid work_dir configuration: '{{job_id}}' must be the last part of the path. "
                f"Current: '{work_dir}'. "
                f"Expected format: 'path/to/directory/{{job_id}}'"
            )


def resolve_job_directories(cfg):
    """
    Centralize directory resolution and placeholder substitution. Assumes job_id is already set.

    Job Directory Rules:
    - If work_dir contains '{job_id}' placeholder, it MUST be the last part of the path
    - Examples:
      ✅ work_dir: "./outputs/my_project/{job_id}"     # Valid
      ✅ work_dir: "/data/experiments/{job_id}"        # Valid
      ❌ work_dir: "./outputs/{job_id}/results"        # Invalid - {job_id} not at end
      ❌ work_dir: "./{job_id}/outputs/data"           # Invalid - {job_id} not at end

    - If work_dir does NOT contain '{job_id}', job_id will be appended automatically
    - Examples:
      work_dir: "./outputs/my_project" → work_dir: "./outputs/my_project/20250804_143022_abc123"

    After resolution, work_dir will always include job_id at the end.
    """
    validate_work_dir_config(cfg.work_dir)
    return _expand_job_directories(cfg)


def _expand_job_directories(cfg):
    placeholder_map = {"work_dir": cfg.work_dir, "job_id": getattr(cfg, "job_id", "")}

    # 3. substitute placeholders in all relevant paths (change-detection loop)
    max_passes = 10
    for _ in range(max_passes):
        changed = False
        for key in ["work_dir", "event_log_dir", "checkpoint_dir", "export_path", "dataset_path", "partition_dir"]:
            val = getattr(cfg, key, None)
            if isinstance(val, str):
                try:
                    new_val = val.format(**placeholder_map)
                except (KeyError, ValueError, AttributeError, IndexError) as exc:
                    error = ValueError(f"Invalid {key} template {val!r}: {exc}")
                    error.path = key
                    raise error from exc
                if new_val != val:
                    setattr(cfg, key, new_val)
                    changed = True
        # update placeholder_map in case work_dir or job_id changed
        placeholder_map = {"work_dir": cfg.work_dir, "job_id": getattr(cfg, "job_id", "")}
        if not changed:
            break
    else:
        raise ValueError("Too many placeholder substitution passes (possible recursive placeholders?)")

    # 4. directory resolution
    job_id = getattr(cfg, "job_id", None)
    if not job_id:
        raise ValueError("job_id must be set before resolving job directories.")

    # Ensure work_dir always includes job_id at the end
    # If work_dir already ends with job_id (from placeholder substitution), keep it as-is
    # Otherwise, append job_id automatically
    if not (cfg.work_dir.endswith(job_id) or os.path.basename(cfg.work_dir) == job_id):
        cfg.work_dir = os.path.join(cfg.work_dir, job_id)

    # All job-specific directories are under work_dir
    if getattr(cfg, "event_log_dir", None) is None:
        cfg.event_log_dir = os.path.join(cfg.work_dir, "logs")
    if getattr(cfg, "checkpoint_dir", None) is None:
        cfg.checkpoint_dir = os.path.join(cfg.work_dir, "checkpoints")
    if getattr(cfg, "partition_dir", None) is None:
        cfg.partition_dir = os.path.join(cfg.work_dir, "partitions")
    cfg.metadata_dir = os.path.join(cfg.work_dir, "metadata")
    cfg.results_dir = os.path.join(cfg.work_dir, "results")
    cfg.event_log_file = os.path.join(cfg.work_dir, "events.jsonl")
    cfg.job_summary_file = os.path.join(cfg.work_dir, "job_summary.json")
    # Set backed_up_config_path using original config filename
    if hasattr(cfg, "config") and cfg.config:
        original_config_name = os.path.basename(cfg.config[0])
        cfg.backed_up_config_path = os.path.join(cfg.work_dir, original_config_name)
    else:
        cfg.backed_up_config_path = os.path.join(cfg.work_dir, "config.yaml")

    return cfg
