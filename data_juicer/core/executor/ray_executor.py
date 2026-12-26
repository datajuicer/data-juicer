import os
import shutil
import time
from collections.abc import Mapping
from contextlib import contextmanager
from typing import Optional
from urllib.parse import urlparse

from jsonargparse import Namespace
from loguru import logger
from pydantic import PositiveInt

from data_juicer.core.data.dataset_builder import (
    DatasetBuilder,
    deprecated_load_data_np_kwargs,
)
from data_juicer.core.elasticjuicer.compute_flow import compute_flow_config
from data_juicer.core.executor import ExecutorBase
from data_juicer.core.executor.dag_execution_mixin import DAGExecutionMixin
from data_juicer.core.executor.event_logging_mixin import EventLoggingMixin
from data_juicer.core.ray_exporter import RayExporter
from data_juicer.ops import Filter, Mapper, OPEnvManager, load_ops
from data_juicer.ops.op_fusion import fuse_operators
from data_juicer.utils.config_utils import ConfigAccessor
from data_juicer.utils.lazy_loader import LazyLoader

ray = LazyLoader("ray")

_EXPORT_AWS_CREDENTIAL_FIELDS = (
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region",
    "endpoint_url",
)


def _prepare_ray_export_extra_args(cfg) -> dict:
    """Build a fresh export_extra_args dict, merging S3 credentials when needed."""
    raw_extra_args = ConfigAccessor.get(cfg, "export_extra_args", None)
    if raw_extra_args is None:
        export_extra_args = {}
    elif isinstance(raw_extra_args, Mapping):
        export_extra_args = dict(raw_extra_args)
    elif hasattr(raw_extra_args, "as_dict") and callable(raw_extra_args.as_dict):
        export_extra_args = dict(raw_extra_args.as_dict())
    elif hasattr(raw_extra_args, "__dict__"):
        export_extra_args = dict(vars(raw_extra_args))
    else:
        export_extra_args = dict(raw_extra_args)

    # If export_path is S3, extract AWS credentials with priority:
    # 1. export_aws_credentials (export-specific)
    # 2. dataset config (for backward compatibility)
    # 3. environment variables (handled by exporter)
    export_path = ConfigAccessor.get(cfg, "export_path", None)
    if isinstance(export_path, str) and urlparse(export_path).scheme.lower() == "s3":
        # Pass export-specific credentials if provided.
        # The RayExporter will handle falling back to environment variables or other credential mechanisms.
        export_aws_creds = ConfigAccessor.get(cfg, "export_aws_credentials", None)
        if export_aws_creds is not None:
            for field in _EXPORT_AWS_CREDENTIAL_FIELDS:
                value = ConfigAccessor.get(export_aws_creds, field, None)
                if value is not None:
                    export_extra_args[field] = value

    return export_extra_args


class TempDirManager:
    def __init__(self, tmp_dir):
        self.tmp_dir = tmp_dir

    def __enter__(self):
        os.makedirs(self.tmp_dir, exist_ok=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if os.path.exists(self.tmp_dir):
            logger.info(f"Removing tmp dir {self.tmp_dir} ...")
            # in some cases, such as we mount OSS bucket with fuse device using Fluid,
            # cleaning up temporary directories via shutil.rmtree() fails,
            # but os.rmdir() succeeds.
            try:
                shutil.rmtree(self.tmp_dir)
            except OSError as e:
                logger.warning(f"Remove tmp dir with shutil.rmtree() failed: {e}, will try os.rmdir()")
                os.rmdir(self.tmp_dir)


class RayExecutor(ExecutorBase, DAGExecutionMixin, EventLoggingMixin):
    """
    Executor based on Ray.

    Run Data-Juicer data processing in a distributed cluster.

        1. Only supports operators with _supported_exec_modes containing 'ray'.
        2. Only support loading `.json` files.
        3. Advanced functions, such as checkpoint, are not supported.

    """

    def __init__(self, cfg: Optional[Namespace] = None):
        """
        Initialization method.

        :param cfg: optional config dict.
        """
        super().__init__(cfg)

        self.executor_type = "ray"
        self.work_dir = self.cfg.work_dir

        # Initialize EventLoggingMixin for job management and event logging
        EventLoggingMixin.__init__(self, cfg)

        # Initialize DAGExecutionMixin for AST/DAG functionality
        DAGExecutionMixin.__init__(self)

        # init ray
        logger.info("Initializing Ray ...")

        from data_juicer.utils.ray_utils import initialize_ray

        initialize_ray(cfg=cfg, force=True)

        self.tmp_dir = os.path.join(self.work_dir, ".tmp", ray.get_runtime_context().get_job_id())

        # absolute path resolution logic

        # init dataset builder
        self.datasetbuilder = DatasetBuilder(self.cfg, executor_type="ray")

        logger.info("Preparing exporter...")
        # Prepare export extra args, including S3 credentials if export_path is S3
        export_extra_args = _prepare_ray_export_extra_args(self.cfg)

        self.exporter = RayExporter(
            self.cfg.export_path,
            self.cfg.export_type,
            self.cfg.export_shard_size,
            keep_stats_in_res_ds=self.cfg.keep_stats_in_res_ds,
            keep_hashes_in_res_ds=self.cfg.keep_hashes_in_res_ds,
            encrypt_before_export=getattr(self.cfg, "encrypt_before_export", False),
            encryption_key_path=getattr(self.cfg, "encryption_key_path", None),
            **export_extra_args,
        )

        # setup tracer
        self.tracer = None
        self.open_tracer = self.cfg.open_tracer
        if self.open_tracer:
            logger.info("Preparing tracer...")
            from data_juicer.core.tracer.ray_tracer import RayTracer

            self.tracer = RayTracer.remote(
                self.work_dir,
                self.cfg.op_list_to_trace,
                show_num=self.cfg.trace_num,
                trace_keys=self.cfg.trace_keys,
            )

        # setup OPEnvManager
        self.op_env_manager = None
        if self.cfg.min_common_dep_num_to_combine >= 0:
            logger.info("Preparing OPEnvManager...")
            self.op_env_manager = OPEnvManager(
                min_common_dep_num_to_combine=self.cfg.min_common_dep_num_to_combine,
                conflict_resolve_strategy=self.cfg.conflict_resolve_strategy,
            )

    def run(self, load_data_np: Optional[PositiveInt] = None, skip_export: bool = False, skip_return: bool = False):
        """
        Running the dataset process pipeline

        :param load_data_np: deprecated, and never applied here: no Ray load
            strategy reads `num_proc`. Use `override_num_blocks` to control
            read parallelism.
        :param skip_export: whether export the results into disk
        :param skip_return: skip return for API called.
        :return: processed dataset.
        """
        with self._record_job_failures() as started:
            with self._compute_flow() as session:
                result = self._run_pipeline(load_data_np, skip_export, skip_return, session)

        self.log_job_complete(time.monotonic() - started, None if skip_export else self.cfg.export_path)
        return result

    @contextmanager
    def _compute_flow(self):
        options = compute_flow_config(self.cfg)
        if not options.enabled:
            yield None
            return

        from data_juicer.core.elasticjuicer.ray_compute_flow import (
            RayComputeFlowSession,
        )

        # Set ordering before DatasetBuilder constructs the input plan.
        execution = ray.data.DataContext.get_current().execution_options
        previous = execution.preserve_order
        session = RayComputeFlowSession(options, self.work_dir, cfg=self.cfg)
        try:
            execution.preserve_order = True
            yield session
        finally:
            execution.preserve_order = previous
            try:
                self.cfg._resolved_compute_flow_summary = session.finish()
            except Exception as error:
                logger.warning(f"Compute-flow finalization failed: {type(error).__name__}")

    def _run_pipeline(self, load_data_np, skip_export, skip_return, session=None):
        # Preflight stage 1: validate config before instantiation
        if getattr(self.cfg, "strict_preflight", True):
            from data_juicer.core.preflight import pre_instantiation_check

            pre_instantiation_check(self.cfg.process, executor_type=self.cfg.executor_type)

        # LLM data contains very large single json objects (lines). PyArrow's default block_size
        # for open_json is only 1MB. We increase it massively (e.g. 256MB) to avoid the
        # 'straddling object straddles two block boundaries' ArrowInvalid error.
        #

        # 1. load data
        logger.info("Loading dataset with Ray...")
        dataset = self.datasetbuilder.load_dataset(
            **deprecated_load_data_np_kwargs(load_data_np, self.datasetbuilder.executor_type)
        )
        columns = dataset.data.columns()

        # 2. extract processes
        logger.info("Preparing process operators...")
        ops = load_ops(self.cfg.process, self.op_env_manager)

        # Preflight stage 2: validate ops against dataset schema and environment
        if getattr(self.cfg, "strict_preflight", True):
            from data_juicer.core.preflight import post_instantiation_check

            try:
                dataset_schema = dataset.schema()
            except (ValueError, AttributeError):
                dataset_schema = None
            if dataset_schema:
                post_instantiation_check(ops, dataset_schema, self.cfg)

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
        self.log_job_start(job_config, len(ops))

        if self.cfg.op_fusion:
            logger.info(f"Start OP fusion and reordering with strategy " f"[{self.cfg.fusion_strategy}]...")
            ops = fuse_operators(
                ops,
                mapper_fusion=getattr(self.cfg, "mapper_fusion", True),
                mapper_fusion_vram_limit=getattr(self.cfg, "mapper_fusion_vram_limit", 0.9),
            )

        if session is not None or getattr(self.cfg, "elastic_juicer_adaptive_batching", False):
            from data_juicer.core.elasticjuicer.stage_identity import (
                assign_stage_identities,
            )

            self.cfg._resolved_stage_identities = assign_stage_identities(ops)

        with TempDirManager(self.tmp_dir):
            # 3. data process with DAG monitoring
            logger.info("Processing data with DAG monitoring...")
            tstart = time.time()

            # Get input row count before processing
            input_rows = dataset.data.count()
            start_time = time.time()

            # Pre-execute DAG monitoring (log operation start events)
            if self.pipeline_dag:
                self._pre_execute_operations_with_dag_monitoring(ops)

            if session is None:
                dataset = dataset.process(ops, tracer=self.tracer)
            else:
                self._dag_ops = ops
                linear = all(
                    isinstance(op, (Mapper, Filter)) and not getattr(op, "_requires_shared_arrow_schema", False)
                    for op in ops
                )
                if not linear or self._detect_convergence_points(self.cfg):
                    session.fallback("compute_flow requires a linear Mapper/Filter pipeline")
                    dataset = dataset.process(ops, tracer=self.tracer)
                else:
                    dataset = session.process(dataset, ops, preflight_manual=True)

            # Force materialization to get real execution
            logger.info("Materializing dataset to collect real metrics...")
            dataset.data = dataset.data.materialize()
            if session is not None:
                session.release()

            # Get metrics after execution
            duration = time.time() - start_time
            output_rows = dataset.data.count()

            # Post-execute DAG monitoring (log operation completion events with real metrics)
            if self.pipeline_dag:
                metrics = {"duration": duration, "input_rows": input_rows, "output_rows": output_rows}
                self._post_execute_operations_with_dag_monitoring(ops, metrics=metrics)

            # 4. data export
            if not skip_export:
                logger.info("Exporting dataset to disk...")
                self.exporter.export(dataset.data, columns=columns)
            tend = time.time()
            logger.info(f"All Ops are done in {tend - tstart:.3f}s.")

        # 5. finalize the tracer results
        # Finalize sample-level traces after all operators have finished
        if self.tracer:
            ray.get(self.tracer.finalize_traces.remote())

        if not skip_return:
            return dataset
