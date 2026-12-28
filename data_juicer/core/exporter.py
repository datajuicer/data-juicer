import json
import os
import shutil
from contextlib import ExitStack, contextmanager, nullcontext
from copy import copy
from datetime import date
from functools import partial
from multiprocessing import Pool, get_start_method
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import pyarrow as pa
from datasets import Dataset as HFDataset
from datasets.table import InMemoryTable, MemoryMappedTable
from loguru import logger

from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.file_utils import Sizes, byte_size_to_size_str
from data_juicer.utils.fs_utils import create_filesystem_for_path

_SHARD_WRITER = None


def _write_dataset_shard(dataset, export_method, num_shards, export_kwargs, index, filename):
    shard = dataset.shard(num_shards=num_shards, index=index, contiguous=True)
    export_method(shard, filename, **export_kwargs)


def _init_shard_writer(dataset, export_method, num_shards, export_kwargs):
    global _SHARD_WRITER
    _SHARD_WRITER = partial(_write_dataset_shard, dataset, export_method, num_shards, export_kwargs)


def _write_shard_job(job):
    _SHARD_WRITER(*job)


@contextmanager
def _dataset_for_export_pool(dataset):
    """Share an in-memory Arrow table with workers started without fork."""
    if get_start_method() == "fork" or not isinstance(dataset.data, InMemoryTable):
        yield dataset
        return

    with ExitStack() as resources:
        try:
            directory = resources.enter_context(TemporaryDirectory(prefix="dj-export-"))
            path = os.path.join(directory, "input.arrow")
            table = dataset.data.table
            with pa.OSFile(path, "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
                writer.write_table(table)
        except OSError as exc:
            logger.debug(f"Unable to stage the export dataset for worker sharing: {exc}")
            yield dataset
            return

        worker_dataset = copy(dataset)
        # Keep the original buffers in this process. Pickling MemoryMappedTable
        # sends its path, and each worker maps the staged Arrow stream.
        worker_dataset._data = MemoryMappedTable(table, path)
        yield worker_dataset


class Exporter:
    """The Exporter class is used to export a dataset to files of specific
    format."""

    def __init__(
        self,
        export_path,
        export_type=None,
        export_shard_size=0,
        export_in_parallel=True,
        num_proc=1,
        export_ds=True,
        keep_stats_in_res_ds=False,
        keep_hashes_in_res_ds=False,
        export_stats=True,
        encrypt_before_export=False,
        encryption_key_path=None,
        **kwargs,
    ):
        """
        Initialization method.

        :param export_path: the path to export datasets.
        :param export_type: the format type of the exported datasets.
        :param export_shard_size: the approximate size of each shard of exported
            dataset. In default, it's 0, which means export the dataset
            to a single file.
        :param export_in_parallel: whether to export the datasets in parallel.
        :param num_proc: number of process to export the dataset.
        :param export_ds: whether to export the dataset contents.
        :param keep_stats_in_res_ds: whether to keep stats in the result
            dataset.
        :param keep_hashes_in_res_ds: whether to keep hashes in the result
            dataset.
        :param export_stats: whether to export the stats of dataset.
        :param encrypt_before_export: whether to encrypt each exported file
            in-place immediately after writing. Requires a valid Fernet key
            accessible via ``encryption_key_path`` or the environment
            variable ``DJ_ENCRYPTION_KEY``. Remote paths (s3://, hdfs://)
            are skipped. Default: False.
        :param encryption_key_path: path to a file containing the Fernet key.
            Falls back to the ``DJ_ENCRYPTION_KEY`` environment variable when
            ``None``. Only used when ``encrypt_before_export`` is True.
        """
        export_path = os.fspath(export_path)
        if (export_type or "").lower() == "lance" or (
            export_type is None and export_path.rstrip("/\\").lower().endswith(".lance")
        ):
            from data_juicer.utils.lance_utils import (
                local_lance_path,
                normalize_lance_path,
            )

            export_path = local_lance_path(export_path) or normalize_lance_path(export_path)
            export_type = "lance"
            if export_shard_size > 0:
                raise ValueError("Lance does not support export_shard_size. Use max_rows_per_file instead.")
            if encrypt_before_export:
                raise ValueError("Lance does not support encrypt_before_export")
        self.export_path = export_path
        self.export_shard_size = export_shard_size
        self.export_in_parallel = export_in_parallel
        self.export_ds = export_ds
        self.artifacts = []
        self.keep_stats_in_res_ds = keep_stats_in_res_ds
        self.keep_hashes_in_res_ds = keep_hashes_in_res_ds
        self.export_stats = export_stats
        self.suffix = self._get_suffix(export_path) if export_type is None else export_type
        support_dict = self._router()
        if self.suffix not in support_dict:
            raise NotImplementedError(
                f"Suffix of export path [{export_path}] or specified export_type [{export_type}] is not supported "
                f"for now. Only support {list(support_dict.keys())}."
            )
        self.num_proc = num_proc
        self.max_shard_size_str = ""

        # Set up encryption for local export
        self.encrypt_before_export = encrypt_before_export
        self._fernet = None
        if encrypt_before_export:
            if urlparse(export_path).scheme.lower() in ("s3", "hdfs"):
                logger.warning(
                    "encrypt_before_export is True but export_path is a remote "
                    f"path ({export_path}). Local-file encryption is skipped. "
                    "Use server-side encryption to protect data at rest."
                )
                self.encrypt_before_export = False
            else:
                from data_juicer.utils.encryption_utils import load_fernet_key

                self._fernet = load_fernet_key(encryption_key_path)

        # Check if export_path is S3 and create storage_options if needed
        self.storage_options = None
        export_scheme = urlparse(export_path).scheme.lower()
        if self.suffix == "lance" and export_scheme:
            # Route remote stats sidecars through HF instead of local open().
            # Lance storage options belong to the native writer, not fsspec.
            self.storage_options = {}
        if export_scheme == "s3":
            # Extract AWS credentials from kwargs (if provided)
            s3_config = {}
            if "aws_access_key_id" in kwargs:
                s3_config["aws_access_key_id"] = kwargs.pop("aws_access_key_id")
            if "aws_secret_access_key" in kwargs:
                s3_config["aws_secret_access_key"] = kwargs.pop("aws_secret_access_key")
            if "aws_session_token" in kwargs:
                s3_config["aws_session_token"] = kwargs.pop("aws_session_token")
            if "aws_region" in kwargs:
                s3_config["aws_region"] = kwargs.pop("aws_region")
            if "endpoint_url" in kwargs:
                s3_config["endpoint_url"] = kwargs.pop("endpoint_url")

            from data_juicer.utils.s3_utils import get_aws_credentials

            # Get credentials with priority order: environment variables > explicit config
            # This matches the pattern used in load strategies
            aws_access_key_id, aws_secret_access_key, aws_session_token, _ = get_aws_credentials(s3_config)

            # Build storage_options for HuggingFace datasets
            # Note: region should NOT be in storage_options for HuggingFace datasets
            # as it causes issues with AioSession. Region is auto-detected from S3 path.
            storage_options = {}
            if aws_access_key_id:
                storage_options["key"] = aws_access_key_id
            if aws_secret_access_key:
                storage_options["secret"] = aws_secret_access_key
            if aws_session_token:
                storage_options["token"] = aws_session_token
            if "endpoint_url" in s3_config:
                storage_options["endpoint_url"] = s3_config["endpoint_url"]

            # If no credentials provided, try anonymous access for public buckets
            # If storage_options is empty, s3fs will use its default credential chain (e.g. IAM role).
            if storage_options.get("key") or storage_options.get("secret"):
                logger.info("Using explicit AWS credentials for S3 export")
            else:
                logger.info("Using default AWS credential chain for S3 export")

            # Allow explicit anonymous access via kwargs
            if kwargs.pop("anon", False):
                storage_options["anon"] = True
                logger.info("Anonymous access for public S3 bucket enabled via config.")

            self.storage_options = storage_options
            logger.info(f"Detected S3 export path: {export_path}. S3 storage_options configured.")

        if self.suffix == "lance":
            from data_juicer.utils.lance_utils import validate_lance_write_options

            self._lance_write_kwargs = validate_lance_write_options(kwargs)
            if export_scheme == "s3" and s3_config:
                # Native object_store options take precedence over executor defaults.
                native_options = dict(self._lance_write_kwargs.get("storage_options", {}))
                for key, value in s3_config.items():
                    if value is not None:
                        native_options.setdefault("aws_endpoint" if key == "endpoint_url" else key, value)
                self._lance_write_kwargs["storage_options"] = native_options

        # Check if export_path is HDFS. Wrap PyArrow HadoopFileSystem via
        # fsspec ArrowFSWrapper so that dataset.to_json/parquet(path)
        # routes through fsspec → Arrow, unifying HDFS with the same
        # storage_options path that S3 already uses.
        if export_scheme == "hdfs":
            from fsspec.implementations.arrow import ArrowFSWrapper

            hdfs_pyarrow_fs, kwargs = create_filesystem_for_path(export_path, kwargs)
            wrapped = ArrowFSWrapper(hdfs_pyarrow_fs)
            self.storage_options = {"filesystem": wrapped}
            logger.info(f"Detected HDFS export path: {export_path}. " f"ArrowFSWrapper storage_options configured.")

        # get the string format of shard size
        self.max_shard_size_str = byte_size_to_size_str(self.export_shard_size)

        # we recommend users to set a shard size between MiB and TiB.
        if 0 < self.export_shard_size < Sizes.MiB:
            logger.warning(
                f"The export_shard_size [{self.max_shard_size_str}]"
                f" is less than 1MiB. If the result dataset is too "
                f"large, there might be too many shard files to "
                f"generate."
            )
        if self.export_shard_size >= Sizes.TiB:
            logger.warning(
                f"The export_shard_size [{self.max_shard_size_str}]"
                f" is larger than 1TiB. It might generate large "
                f"single shard file and make loading and exporting "
                f"slower."
            )

    def _get_suffix(self, export_path):
        """
        Get the suffix of export path and check if it's supported.

        We only support ["jsonl", "json", "parquet"] for now.

        :param export_path: the path to export datasets.
        :return: the suffix of export_path.
        """
        parts = export_path.rsplit(".", 1)
        if len(parts) < 2 or "/" in parts[-1]:
            raise ValueError(
                f"Cannot determine file format from export_path "
                f"[{export_path}] because it has no file extension. "
                f"Please add a suffix (e.g. .jsonl, .json, .parquet) "
                f"or specify export_type explicitly."
            )
        suffix = parts[-1].lower()
        return suffix

    @staticmethod
    def _ensure_meta_stats_dicts_for_export(dataset):
        """
        If __dj__meta__ or __dj__stats__ are stored as JSON strings (e.g. after
        Arrow/Ray serialization with ensure_ascii=True), parse them back to dict
        so that to_json(force_ascii=False) writes proper UTF-8 instead of \\uXXXX.
        """
        meta_key = Fields.meta
        stats_key = Fields.stats
        columns_to_fix = [c for c in [meta_key, stats_key] if c in dataset.column_names]

        if not columns_to_fix:
            return dataset

        if isinstance(dataset, HFDataset) and dataset.format["type"] is None:
            # The decoder only examines top-level strings. Arrow structs
            # already yield dictionaries, even when their children are strings.
            columns_to_fix = [col for col in columns_to_fix if not isinstance(dataset.features.get(col), dict)]
            if not columns_to_fix:
                return dataset

        def _parse_if_string(row):
            out = dict(row)
            for col in columns_to_fix:
                val = out.get(col)
                if isinstance(val, str):
                    try:
                        out[col] = json.loads(val)
                    except (json.JSONDecodeError, TypeError):
                        pass
            return out

        return dataset.map(_parse_if_string, desc="Preparing meta/stats for UTF-8 export")

    def _encrypt_local_file(self, path):
        """Encrypt a local file in-place if encrypt_before_export is enabled."""
        if self.encrypt_before_export and self._fernet is not None:
            from data_juicer.utils.encryption_utils import encrypt_file

            encrypt_file(path, path, self._fernet)

    @staticmethod
    def _write_local_lance_stats(dataset, stats_file, *, append):
        """Stage the complete sidecar on the same filesystem for atomic replacement."""
        parent_dir = os.path.dirname(os.path.abspath(stats_file))
        os.makedirs(parent_dir, exist_ok=True)
        with TemporaryDirectory(dir=parent_dir) as directory:
            staged = os.path.join(directory, "stats.jsonl")
            if append and os.path.exists(stats_file):
                with open(stats_file, "rb") as source, open(staged, "wb") as target:
                    shutil.copyfileobj(source, target)
                    if source.tell():
                        source.seek(-1, os.SEEK_END)
                        if source.read(1) != b"\n":
                            target.write(b"\n")
            Exporter._write_jsonl_utf8(dataset, staged, append=append)
            os.replace(staged, stats_file)

    def _export_stats(self, dataset, export_path, *, lance_mode=None):
        """Write and register the stats and metadata columns when present."""
        logger.info("Exporting computed stats into a single file...")
        columns = [key for key in (Fields.stats, Fields.meta) if key in dataset.features]
        if not columns:
            return
        ds_stats = self._ensure_meta_stats_dicts_for_export(dataset.select_columns(columns))
        # An explicit export_type need not match the path extension.
        stats_file = os.path.splitext(export_path)[0] + "_stats.jsonl"
        if lance_mode is not None and self.storage_options is None:
            self._write_local_lance_stats(ds_stats, stats_file, append=lance_mode == "append")
        else:
            export_kwargs = {"num_proc": self.num_proc if self.export_in_parallel else 1}
            if self.storage_options is not None:
                export_kwargs["storage_options"] = self.storage_options
            Exporter.to_jsonl(ds_stats, stats_file, **export_kwargs)
            self._encrypt_local_file(stats_file)
        self.artifacts.append({"kind": "statistics", "path": stats_file})

    def _export_impl(self, dataset, export_path, suffix, export_stats=True):
        """
        Export a dataset to specific path.

        :param dataset: the dataset to export.
        :param export_path: the path to export the dataset.
        :param suffix: suffix of export path.
        :param export_stats: whether to export stats of dataset.
        :return:
        """
        self.artifacts = []
        # Keep the original columns for Lance stats until the dataset commits.
        stats_dataset = dataset
        if export_stats and (suffix != "lance" or not self.export_ds):
            self._export_stats(stats_dataset, export_path)

        if self.export_ds:
            # fetch the corresponding export method according to the suffix
            if not self.keep_stats_in_res_ds:
                extra_fields = {Fields.stats, Fields.meta}
                feature_fields = set(dataset.features.keys())
                removed_fields = extra_fields.intersection(feature_fields)
                dataset = dataset.remove_columns(removed_fields)
            if not self.keep_hashes_in_res_ds:
                extra_fields = {
                    HashKeys.hash,
                    HashKeys.minhash,
                    HashKeys.simhash,
                    HashKeys.imagehash,
                    HashKeys.videohash,
                }
                feature_fields = set(dataset.features.keys())
                removed_fields = extra_fields.intersection(feature_fields)
                dataset = dataset.remove_columns(removed_fields)
            export_method = Exporter._router()[suffix]
            if self.export_shard_size <= 0:
                if suffix == "lance":
                    result = export_method(dataset, export_path, **self._lance_write_kwargs)
                    self.artifacts.append({"kind": "output", "path": str(export_path)})
                    if export_stats:
                        self._export_stats(stats_dataset, export_path, lance_mode=self._lance_write_kwargs["mode"])
                    return result
                # export the whole dataset into one single file.
                logger.info("Export dataset into a single file...")
                export_kwargs = {"num_proc": self.num_proc if self.export_in_parallel else 1}
                # Add storage_options if available (for S3/HDFS export)
                if self.storage_options is not None:
                    export_kwargs["storage_options"] = self.storage_options
                export_method(dataset, export_path, **export_kwargs)
                self._encrypt_local_file(export_path)
                self.artifacts.append({"kind": "output", "path": str(export_path)})
            else:
                # compute the dataset size and number of shards to split
                if dataset._indices is not None:
                    dataset_nbytes = dataset.data.nbytes * len(dataset._indices) / len(dataset.data)
                else:
                    dataset_nbytes = dataset.data.nbytes
                num_shards = int(dataset_nbytes / self.export_shard_size) + 1
                num_shards = min(num_shards, len(dataset))

                # split the dataset into multiple shards
                logger.info(
                    f"Split the dataset to export into {num_shards} "
                    f"shards. Size of each shard <= "
                    f"{self.max_shard_size_str}"
                )
                if not num_shards:
                    return
                len_num = len(str(num_shards)) + 1
                num_fmt = f"%0{len_num}d"

                # regard the export path as a directory and set file names for
                # each shard
                if urlparse(self.export_path).scheme.lower() == "s3":
                    # For S3 paths, construct S3 paths for each shard
                    # Extract bucket and prefix from S3 path (strip the
                    # scheme case-insensitively).
                    s3_path_parts = self.export_path.split("://", 1)[1].split("/", 1)
                    bucket = s3_path_parts[0]
                    prefix = s3_path_parts[1] if len(s3_path_parts) > 1 else ""
                    # Remove extension from prefix
                    if "." in prefix:
                        prefix_base = ".".join(prefix.split(".")[:-1])
                    else:
                        prefix_base = prefix
                    # Construct shard filenames
                    filenames = [
                        f"s3://{bucket}/{prefix_base}-{num_fmt % index}-of-{num_fmt % num_shards}.{self.suffix}"
                        for index in range(num_shards)
                    ]
                elif urlparse(self.export_path).scheme.lower() == "hdfs":
                    # For HDFS paths, construct HDFS URIs for each shard
                    # (same pattern as S3; strip the scheme case-insensitively).
                    hdfs_path_parts = self.export_path.split("://", 1)[1].split("/", 1)
                    authority = hdfs_path_parts[0]
                    prefix = hdfs_path_parts[1] if len(hdfs_path_parts) > 1 else ""
                    # Remove extension from prefix
                    if "." in prefix:
                        prefix_base = ".".join(prefix.split(".")[:-1])
                    else:
                        prefix_base = prefix
                    filenames = [
                        f"hdfs://{authority}/{prefix_base}-{num_fmt % index}-of-{num_fmt % num_shards}.{self.suffix}"
                        for index in range(num_shards)
                    ]
                else:
                    # For local paths, use standard directory structure
                    dirname = os.path.dirname(os.path.abspath(self.export_path))
                    # drop only the extension, as for S3/HDFS above: cutting at
                    # the first dot gives "a.v1.jsonl" and "a.v2.jsonl" the same
                    # shard names, so one export overwrites the other
                    basename = os.path.splitext(os.path.basename(self.export_path))[0]
                    os.makedirs(dirname, exist_ok=True)
                    filenames = [
                        os.path.join(
                            dirname, f"{basename}-{num_fmt % index}-of-" f"{num_fmt % num_shards}" f".{self.suffix}"
                        )
                        for index in range(num_shards)
                    ]

                # export dataset into multiple shards using multiprocessing
                logger.info(f"Start to exporting to {num_shards} shards.")
                export_kwargs = {"num_proc": 1}  # Each shard export uses single process
                if self.storage_options is not None:
                    export_kwargs["storage_options"] = self.storage_options
                workers = min(self.num_proc, num_shards) if self.num_proc is not None else None
                if workers == 1:
                    for index, filename in enumerate(filenames):
                        _write_dataset_shard(dataset, export_method, num_shards, export_kwargs, index, filename)
                else:
                    # Indexed shards share the original Arrow dataset. Keep it in
                    # the worker, and send only a shard index and path for each job.
                    if self.encrypt_before_export or self.storage_options is not None:
                        dataset_context = nullcontext(dataset)
                    else:
                        dataset_context = _dataset_for_export_pool(dataset)
                    with dataset_context as worker_dataset:
                        writer_args = (worker_dataset, export_method, num_shards, export_kwargs)
                        with Pool(workers, initializer=_init_shard_writer, initargs=writer_args) as pool:
                            pool.map(_write_shard_job, enumerate(filenames), chunksize=1)
                # Encrypt each local shard after all shards are written.
                for fname in filenames:
                    self._encrypt_local_file(fname)
                    self.artifacts.append({"kind": "output", "path": fname})

    def export(self, dataset):
        """
        Export method for a dataset.

        :param dataset: the dataset to export.
        :return:
        """
        self._export_impl(dataset, self.export_path, self.suffix, self.export_stats)

    def export_compute_stats(self, dataset, export_path):
        """
        Export method for saving compute status in filters
        """
        keep_stats_in_res_ds = self.keep_stats_in_res_ds
        self.keep_stats_in_res_ds = True
        try:
            suffix = self.suffix
            if suffix == "lance":
                extension = os.path.splitext(export_path)[1].lower().lstrip(".")
                if extension in self._router():
                    suffix = extension
            self._export_impl(dataset, export_path, suffix, export_stats=False)
        finally:
            self.keep_stats_in_res_ds = keep_stats_in_res_ds

    @staticmethod
    def _row_to_json_serializable(obj):
        """Convert a row or value to JSON-serializable form; keep Unicode as-is."""
        if isinstance(obj, dict):
            return {k: Exporter._row_to_json_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [Exporter._row_to_json_serializable(v) for v in obj]
        if isinstance(obj, date):
            return obj.isoformat()
        if hasattr(obj, "item"):  # numpy scalar
            return obj.item()
        if hasattr(obj, "tolist"):
            return obj.tolist()
        if hasattr(obj, "as_py"):  # pyarrow scalar
            return Exporter._row_to_json_serializable(obj.as_py())
        return obj

    @staticmethod
    def _write_jsonl_utf8(dataset, export_path, storage_options=None, *, append=False):
        """
        Write dataset to JSONL with UTF-8 text (no \\uXXXX escape).
        HuggingFace's to_json(force_ascii=False) can still escape in some paths;
        we iterate and use json.dumps(ensure_ascii=False) per row.
        Use HFDataset.__getitem__ to get raw batch (avoid NestedQueryDict wrapping
        which fails on None in list columns e.g. response_usage).
        """
        batch_size = 1000
        total = len(dataset)
        os.makedirs(os.path.dirname(os.path.abspath(export_path)), exist_ok=True)
        with open(export_path, "a" if append else "w", encoding="utf-8") as f:
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch = HFDataset.__getitem__(dataset, slice(start, end))
                if isinstance(batch, dict):
                    keys = list(batch.keys())
                    for i in range(len(batch[keys[0]])):
                        row = {k: batch[k][i] for k in keys}
                        row = Exporter._row_to_json_serializable(row)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
                else:
                    for row in batch:
                        row = Exporter._row_to_json_serializable(row)
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")

    @staticmethod
    def to_jsonl(dataset, export_path, num_proc=1, **kwargs):
        """
        Export method for jsonl target files.

        :param dataset: the dataset to export.
        :param export_path: the path to store the exported dataset.
        :param num_proc: the number of processes used to export the dataset.
        :param kwargs: extra arguments.
        :return:
        """
        # Use custom UTF-8 writer so all text (e.g. text, meta, dialog_history)
        # is written as UTF-8, not \\uXXXX. HF to_json(force_ascii=False) can still
        # escape in batch/multiproc paths.
        storage_options = kwargs.get("storage_options")
        if storage_options is not None:
            # S3 or custom storage: fall back to HF to_json
            dataset.to_json(export_path, force_ascii=False, num_proc=num_proc, storage_options=storage_options)
        else:
            Exporter._write_jsonl_utf8(dataset, export_path)

    @staticmethod
    def to_json(dataset, export_path, num_proc=1, **kwargs):
        """
        Export method for json target files.

        :param dataset: the dataset to export.
        :param export_path: the path to store the exported dataset.
        :param num_proc: the number of processes used to export the dataset.
        :param kwargs: extra arguments.
        :return:
        """
        # Add storage_options if provided (for S3 export)
        storage_options = kwargs.get("storage_options")
        if storage_options is not None:
            dataset.to_json(
                export_path, force_ascii=False, num_proc=num_proc, lines=False, storage_options=storage_options
            )
        else:
            dataset.to_json(export_path, force_ascii=False, num_proc=num_proc, lines=False)

    @staticmethod
    def to_lance(dataset, export_path, **kwargs):
        """Commit the Lance dataset. This low-level writer only writes the table.

        ``Exporter.export`` registers the output in ``artifacts`` after the commit,
        then writes and registers ``_stats.jsonl`` when stats or metadata are
        requested and present. A failed commit (including ``create`` on an
        existing dataset) leaves the sidecar untouched and the artifact list empty.

        Successful ``create`` and ``overwrite`` exports replace the sidecar. Local
        ``append`` preserves existing rows and adds this batch, creating the file
        if absent. Local replacements are atomic. Object stores receive only
        the current batch even in ``append`` mode. A sidecar failure leaves
        the committed dataset registered as the sole output.
        """
        from data_juicer.utils.lance_utils import write_lance_dataset

        return write_lance_dataset(dataset, export_path, **kwargs)

    @staticmethod
    def to_parquet(dataset, export_path, **kwargs):
        """
        Export method for parquet target files.

        :param dataset: the dataset to export.
        :param export_path: the path to store the exported dataset.
        :param kwargs: extra arguments.
        :return:
        """
        # Add storage_options if provided (for S3 export)
        storage_options = kwargs.get("storage_options")
        if storage_options is not None:
            dataset.to_parquet(export_path, storage_options=storage_options)
        else:
            dataset.to_parquet(export_path)

    # suffix to export method
    @staticmethod
    def _router():
        """
        A router from different suffixes to corresponding export methods.

        :return: A dict router.
        """
        return {
            "lance": Exporter.to_lance,
            "jsonl": Exporter.to_jsonl,
            "json": Exporter.to_json,
            "parquet": Exporter.to_parquet,
        }
