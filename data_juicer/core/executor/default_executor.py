import os
from time import time
from typing import Optional, Union
from urllib.parse import urlparse

from datasets import Dataset
from jsonargparse import Namespace
from loguru import logger
from pydantic import PositiveInt

from data_juicer.core.adapter import Adapter
from data_juicer.core.data import NestedDataset
from data_juicer.core.data.dataset_builder import (
    DatasetBuilder,
    deprecated_load_data_np_kwargs,
)
from data_juicer.core.executor import ExecutorBase
from data_juicer.core.executor.dag_execution_mixin import DAGExecutionMixin
from data_juicer.core.executor.event_logging_mixin import EventType
from data_juicer.core.executor.local_observation import LocalObservationMixin
from data_juicer.core.exporter import Exporter
from data_juicer.core.tracer import Tracer
from data_juicer.ops import load_ops
from data_juicer.ops.op_fusion import fuse_operators
from data_juicer.ops.selector import (
    FrequencySpecifiedFieldSelector,
    TopkSpecifiedFieldSelector,
)
from data_juicer.utils import cache_utils
from data_juicer.utils.ckpt_utils import CheckpointManager
from data_juicer.utils.sample import random_sample


class DefaultExecutor(ExecutorBase, DAGExecutionMixin, LocalObservationMixin):
    """
    This Executor class is used to process a specific dataset.

    It will load the dataset and unify the format, then apply all the
    ops in the config file in order and generate a processed dataset.
    """

    def __init__(self, cfg: Optional[Namespace] = None):
        """
        Initialization method.

        :param cfg: optional jsonargparse Namespace.
        """
        super().__init__(cfg)
        # If work_dir contains job_id, all outputs go under it
        self.work_dir = self.cfg.work_dir

        # Keep event logging and host sampling on the driver.
        LocalObservationMixin.__init__(self, cfg)

        # Initialize DAGExecutionMixin for AST/DAG functionality
        DAGExecutionMixin.__init__(self)
        # Set executor type for strategy selection
        self.executor_type = "default"

        self.ckpt_manager = None

        self.adapter = Adapter(self.cfg)

        self.np = self.cfg.get("np", None) or 1

        # only enable it when using cache
        if self.cfg.use_cache:
            logger.info(f"Using cache compression method: " f"[{self.cfg.cache_compress}]")
            cache_utils.CACHE_COMPRESS = self.cfg.cache_compress

        # setup dataset builder
        logger.info("Setting up dataset builder...")
        self.dataset_builder = DatasetBuilder(self.cfg, executor_type=self.executor_type)

        # whether to use checkpoint mechanism. If it's true, Executor will
        # check if there are existing checkpoints first and try to load the
        # checkpoints. If the checkpoints are loaded successfully, ops that
        # have been processed will be skipped.
        if self.cfg.use_checkpoint:
            logger.info("Preparing checkpoint manager...")
            self.ckpt_dir = os.path.join(self.work_dir, "ckpt")
            self.ckpt_manager = CheckpointManager(self.ckpt_dir, self.cfg.process, self.np)
            if self.ckpt_manager.ckpt_available:
                logger.info("Found existed dataset checkpoint.")
                self.cfg.process = self.ckpt_manager.get_left_process_list()

        # prepare exporter and check export path suffix
        logger.info("Preparing exporter...")
        # Prepare export extra args, including S3 credentials if export_path is S3
        export_extra_args = dict(self.cfg.export_extra_args) if hasattr(self.cfg, "export_extra_args") else {}

        # If export_path is S3, extract AWS credentials with priority:
        # 1. export_aws_credentials (export-specific)
        # 2. dataset config (for backward compatibility)
        # 3. environment variables (handled by exporter)
        if urlparse(self.cfg.export_path).scheme.lower() == "s3":
            # Priority 1: Check for export-specific credentials
            if hasattr(self.cfg, "export_aws_credentials"):
                export_aws_creds = self.cfg.export_aws_credentials
                if hasattr(export_aws_creds, "aws_access_key_id"):
                    export_extra_args["aws_access_key_id"] = export_aws_creds.aws_access_key_id
                if hasattr(export_aws_creds, "aws_secret_access_key"):
                    export_extra_args["aws_secret_access_key"] = export_aws_creds.aws_secret_access_key
                if hasattr(export_aws_creds, "aws_session_token"):
                    export_extra_args["aws_session_token"] = export_aws_creds.aws_session_token
                if hasattr(export_aws_creds, "aws_region"):
                    export_extra_args["aws_region"] = export_aws_creds.aws_region
                if hasattr(export_aws_creds, "endpoint_url"):
                    export_extra_args["endpoint_url"] = export_aws_creds.endpoint_url
            else:
                raise ValueError("No AWS credentials provided for S3 export")

        self.exporter = Exporter(
            self.cfg.export_path,
            self.cfg.export_type,
            self.cfg.export_shard_size,
            self.cfg.export_in_parallel,
            self.np,
            keep_stats_in_res_ds=self.cfg.keep_stats_in_res_ds,
            keep_hashes_in_res_ds=self.cfg.keep_hashes_in_res_ds,
            encrypt_before_export=getattr(self.cfg, "encrypt_before_export", False),
            encryption_key_path=getattr(self.cfg, "encryption_key_path", None),
            **export_extra_args,
        )

        # setup tracer
        self.open_tracer = self.cfg.open_tracer
        if self.open_tracer:
            logger.info("Preparing tracer...")
            # Use the same process backend as datasets so spawned workers can share the lock.
            from multiprocess import Manager

            self.tracer = Tracer(
                self.work_dir,
                self.cfg.op_list_to_trace,
                show_num=self.cfg.trace_num,
                trace_keys=self.cfg.trace_keys,
                lock=Manager().Lock(),
            )

    def run(
        self,
        dataset: Union[Dataset, NestedDataset] = None,
        load_data_np: Optional[PositiveInt] = None,
        skip_export: bool = False,
        skip_return: bool = False,
    ):
        """
        Running the dataset process pipeline.

        :param dataset: a Dataset object to be executed.
        :param load_data_np: deprecated; number of workers when loading the
            dataset. Still applied, but set `load_dataset_kwargs.num_proc` in
            the configuration instead, or `np` to load with the same
            parallelism as processing.
        :param skip_export: whether export the results into disk
        :param skip_return: skip return for API called.
        :return: processed dataset.
        """
        with self._observe_run("process") as result:
            return self._run(dataset, load_data_np, skip_export, skip_return, result)

    def _run(self, dataset, load_data_np, skip_export, skip_return, result):
        # Preflight stage 1: validate config before instantiation
        if getattr(self.cfg, "strict_preflight", True):
            from data_juicer.core.preflight import pre_instantiation_check

            pre_instantiation_check(self.cfg.process, executor_type=self.cfg.executor_type)

        # 1. format data
        if dataset is not None:
            logger.info(f"Using existing dataset {dataset}")
        elif self.cfg.use_checkpoint and self.ckpt_manager.ckpt_available:
            logger.info("Loading dataset from checkpoint...")
            dataset = self.ckpt_manager.load_ckpt()
            self._log_event(
                EventType.CHECKPOINT_LOAD,
                "Loaded local checkpoint",
                checkpoint_path=os.path.abspath(self.ckpt_manager.ckpt_ds_dir),
            )
        else:
            logger.info("Loading dataset from dataset builder...")
            dataset = self.dataset_builder.load_dataset(
                **deprecated_load_data_np_kwargs(load_data_np, self.dataset_builder.executor_type)
            )

        result["input_rows"] = len(dataset)

        # 2. extract processes and optimize their orders
        logger.info("Preparing process operators...")
        ops = load_ops(self.cfg.process)

        # Preflight stage 2: validate ops against dataset schema and environment
        if getattr(self.cfg, "strict_preflight", True):
            from data_juicer.core.preflight import post_instantiation_check

            if isinstance(dataset, NestedDataset) and hasattr(dataset, "features") and dataset.features:
                from data_juicer.core.data.schema import Schema

                schema = Schema.from_hf_features(dataset.features)
                post_instantiation_check(ops, schema, self.cfg)

        if not ops:
            logger.warning(
                "No process operators configured. " "The dataset will be exported as-is without any processing."
            )

        # Initialize DAG execution planning (pass ops to avoid redundant loading)
        self._initialize_dag_execution(self.cfg, ops=ops)

        # Log job start with DAG context
        # Handle both dataset_path (string) and dataset (dict) configurations
        dataset_info = {}
        if hasattr(self.cfg, "dataset_path") and self.cfg.dataset_path:
            dataset_info["dataset_path"] = self.cfg.dataset_path
        if hasattr(self.cfg, "dataset") and self.cfg.dataset:
            dataset_info["dataset"] = self.cfg.dataset

        job_config = {
            **dataset_info,
            "work_dir": self.work_dir,
            "executor_type": self.executor_type,
            "dag_node_count": len(self.pipeline_dag.nodes) if self.pipeline_dag else 0,
            "dag_edge_count": len(self.pipeline_dag.edges) if self.pipeline_dag else 0,
            "parallel_groups_count": len(self.pipeline_dag.parallel_groups) if self.pipeline_dag else 0,
        }
        self.log_job_start(job_config, total_partitions=1)

        # OP fusion
        if self.cfg.op_fusion:
            probe_res = None
            if self.cfg.fusion_strategy == "probe":
                logger.info("Probe the OP speed for OP reordering...")
                probe_res, _ = self.adapter.probe_small_batch(dataset, ops)

            logger.info(f"Start OP fusion and reordering with strategy " f"[{self.cfg.fusion_strategy}]...")
            ops = fuse_operators(
                ops,
                probe_res,
                mapper_fusion=getattr(self.cfg, "mapper_fusion", True),
                mapper_fusion_vram_limit=getattr(self.cfg, "mapper_fusion_vram_limit", 0.9),
            )

        # adaptive batch size
        if self.cfg.adaptive_batch_size:
            # calculate the adaptive batch size
            bs_per_op = self.adapter.adapt_workloads(dataset, ops)
            assert len(bs_per_op) == len(ops)
            # update the adaptive batch size
            logger.info(f"Adapt batch sizes for each OP to {bs_per_op}")
            for i, op in enumerate(ops):
                if op.is_batched_op():
                    op.batch_size = bs_per_op[i]

        # 3. data process with DAG monitoring
        # - If tracer is open, trace each op after it's processed
        # - If checkpoint is open, clean the cache files after each process
        logger.info("Processing data with DAG monitoring...")
        tstart = time()

        def checkpoint_saved(path):
            self._log_event(EventType.CHECKPOINT_SAVE, "Saved local checkpoint", checkpoint_path=os.path.abspath(path))

        result["total_operators"] = len(ops)
        # Execute operations with executor-specific parameters
        dataset = dataset.process(
            ops,
            work_dir=self.work_dir,
            exporter=self.exporter,
            checkpointer=self.ckpt_manager,
            tracer=self.tracer if self.cfg.open_tracer else None,
            adapter=self.adapter,
            open_monitor=self.cfg.open_monitor,
            observe_op=self._observe_op if self.event_logger or self.pipeline_dag else None,
            metrics_path=self.metrics_path,
            on_checkpoint=checkpoint_saved,
        )
        result["output_rows"] = len(dataset)

        tend = time()
        logger.info(f"All OPs are done in {tend - tstart:.3f}s.")

        # 4. data export
        if not skip_export:
            self._log_event(EventType.EXPORT_START, "Exporting dataset to disk...")
            self.exporter.export(dataset)
            result["artifacts"] = self.exporter.artifacts
            if self.cfg.export_shard_size <= 0:
                result["output_path"] = self.cfg.export_path
        # compress the last dataset after exporting
        if self.cfg.use_cache and self.cfg.cache_compress:
            from data_juicer.utils.compress import compress

            compress(dataset)

        if not skip_return:
            return dataset

    def sample_data(
        self,
        dataset_to_sample: Dataset = None,
        load_data_np=None,
        sample_ratio: float = 1.0,
        sample_algo: str = "uniform",
        **kwargs,
    ):
        """
        Sample a subset from the given dataset.
        TODO add support other than LocalExecutor

        :param dataset_to_sample: Dataset to sample from. If None, will use
            the formatter linked by the executor. Default is None.
        :param load_data_np: deprecated; number of workers when loading the
            dataset. Still applied, but set `load_dataset_kwargs.num_proc` in
            the configuration instead, or `np` to load with the same
            parallelism as processing.
        :param sample_ratio: The ratio of the sample size to the original
            dataset size. Default is 1.0 (no sampling).
        :param sample_algo: Sampling algorithm to use. Options are "uniform",
            "frequency_specified_field_selector", or
            "topk_specified_field_selector".
            Default is "uniform".
        :return: A sampled Dataset.
        """
        # Determine the dataset to sample from
        if dataset_to_sample is not None:
            dataset = dataset_to_sample
        elif self.cfg.use_checkpoint and self.ckpt_manager.ckpt_available:
            logger.info("Loading dataset from checkpoint...")
            dataset = self.ckpt_manager.load_ckpt()
        else:
            logger.info("Loading dataset from dataset builder...")
            dataset = self.dataset_builder.load_dataset(
                **deprecated_load_data_np_kwargs(load_data_np, self.dataset_builder.executor_type)
            )

        # Perform sampling based on the specified algorithm
        if sample_algo == "uniform":
            return random_sample(dataset, sample_ratio)
        elif sample_algo == "frequency_specified_field_selector":
            dj_op = FrequencySpecifiedFieldSelector(**kwargs)
            return dj_op.process(dataset)
        elif sample_algo == "topk_specified_field_selector":
            dj_op = TopkSpecifiedFieldSelector(**kwargs)
            return dj_op.process(dataset)
        else:
            raise ValueError(f"Unsupported sample_algo: {sample_algo}")
