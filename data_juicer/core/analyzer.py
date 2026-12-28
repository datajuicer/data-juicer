import os
from typing import Optional, Union

from datasets import Dataset
from jsonargparse import Namespace
from loguru import logger
from pydantic import PositiveInt

from data_juicer.analysis import (
    ColumnWiseAnalysis,
    CorrelationAnalysis,
    OverallAnalysis,
    StreamingQuantileAnalysis,
)
from data_juicer.analysis.streaming_quantiles import (
    DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE,
    DEFAULT_STREAMING_QUANTILE_K,
)
from data_juicer.config import init_configs
from data_juicer.core.data.dataset_builder import (
    DatasetBuilder,
    deprecated_load_data_np_kwargs,
)
from data_juicer.ops import load_ops
from data_juicer.ops.base_op import produces_meta, produces_stats
from data_juicer.ops.op_fusion import fuse_operators
from data_juicer.utils import cache_utils

from .adapter import Adapter
from .data import NestedDataset
from .executor.event_logging_mixin import EventType
from .executor.local_observation import LocalObservationMixin
from .exporter import Exporter


class Analyzer(LocalObservationMixin):
    """
    This Analyzer class is used to analyze a specific dataset.

    It will compute stats for all filter ops in the config file, apply
    multiple analysis (e.g. OverallAnalysis, ColumnWiseAnalysis, etc.)
    on these stats, and generate the analysis results (stats tables,
    distribution figures, etc.) to help users understand the input
    dataset better.
    """

    executor_type = "default"

    def __init__(self, cfg: Optional[Namespace] = None):
        """
        Initialization method.

        :param cfg: optional jsonargparse Namespace dict.
        """
        self.cfg = init_configs(allow_auto=True) if cfg is None else cfg

        self.work_dir = self.cfg.work_dir
        super().__init__()

        if self.cfg.use_cache:
            logger.info(f"Using cache compression method: " f"[{self.cfg.cache_compress}]")
            cache_utils.CACHE_COMPRESS = self.cfg.cache_compress

        # setup dataset builder
        logger.info("Setting up dataset builder...")
        self.dataset_builder = DatasetBuilder(self.cfg, executor_type=self.executor_type)

        # prepare exporter and check export path suffix
        # NOTICE: no need to export dataset texts for analyzer
        # (export_ds=False). Instead, only need to export stats
        # (export_stats=True).
        logger.info("Preparing exporter...")
        self.exporter = Exporter(
            self.cfg.export_path,
            self.cfg.export_type,
            self.cfg.export_shard_size,
            self.cfg.export_in_parallel,
            self.cfg.np,
            export_ds=self.cfg.export_original_dataset,
            keep_stats_in_res_ds=self.cfg.export_original_dataset,
            export_stats=True,
        )

        # parsed_res
        self.overall_result = None
        self.streaming_quantile_result = None
        self.overall_single_plot_path = None
        self.analysis_path = os.path.join(self.cfg.work_dir, "analysis")

    def run(
        self,
        dataset: Union[Dataset, NestedDataset] = None,
        load_data_np: Optional[PositiveInt] = None,
        skip_export: bool = False,
        skip_return: bool = False,
    ):
        """
        Running the dataset analysis pipeline.

        :param dataset: a Dataset object to be analyzed.
        :param load_data_np: deprecated; number of workers when loading the
            dataset. Still applied, but set `load_dataset_kwargs.num_proc` in
            the configuration instead, or `np` to load with the same
            parallelism as processing.
        :param skip_export: whether export the results into disk
        :param skip_return: skip return for API called.
        :return: analyzed dataset.
        """
        with self._observe_run("analyze") as result:
            return self._run(dataset, load_data_np, skip_export, skip_return, result)

    def _run(self, dataset, load_data_np, skip_export, skip_return, result):
        # 1. format data
        if getattr(self.cfg, "strict_preflight", True):
            from data_juicer.core.preflight import pre_instantiation_check

            pre_instantiation_check(self.cfg.process, executor_type=self.executor_type, analysis=True)
        if dataset is None:
            logger.info("Loading dataset from data formatter...")
            dataset = self.dataset_builder.load_dataset(
                **deprecated_load_data_np_kwargs(load_data_np, self.dataset_builder.executor_type)
            )
        else:
            logger.info(f"Using existing dataset {dataset}")
        if self.cfg.auto:
            # if it's auto analysis, only analyze for a minor part of the input
            # dataset to save time and computing resource
            dataset = dataset.take(min(len(dataset), self.cfg.auto_num))

        # extract processes
        logger.info("Preparing process operators...")
        ops = load_ops(self.cfg.process)

        if self.cfg.op_fusion:
            probe_res = None
            if self.cfg.fusion_strategy == "probe":
                logger.info("Probe the OP speed for OP reordering...")
                adapter = Adapter(self.cfg)
                probe_res, _ = adapter.probe_small_batch(dataset, ops)

            logger.info(f"Start OP fusion and reordering with strategy " f"[{self.cfg.fusion_strategy}]...")
            ops = fuse_operators(
                ops,
                probe_res,
                # Analyzer intentionally executes only stats/tagging ops. Auto
                # mapper fusion could mix them with mappers Analyzer should skip.
                mapper_fusion=False,
                mapper_fusion_vram_limit=getattr(self.cfg, "mapper_fusion_vram_limit", 0.9),
            )

        # 2. stats precompute only for filter or tagging ops
        logger.info("Computing the stats of dataset...")
        result["input_rows"] = len(dataset)
        selected, filters = [], []
        for op in ops:
            if produces_stats(op):
                filters.append((op, op.process))
                selected.append(op)
            elif produces_meta(op):
                selected.append(op)
        result["total_operators"] = len(selected)
        if not selected:
            logger.warning(
                "No stats/meta collected. Please add some Filter OPs or " "Tagging OPs to the process list in configs."
            )
            return None if skip_return else dataset
        # Only compute filter statistics. Keep a single operator sequence and resource report.
        try:
            for op, _ in filters:
                op.process = None
            dataset = dataset.process(
                selected,
                work_dir=self.work_dir,
                open_monitor=self.cfg.open_monitor,
                observe_op=self._observe_op if self.event_logger else None,
                metrics_path=self.metrics_path,
            )
        finally:
            for op, process in filters:
                op.process = process
        result["output_rows"] = len(dataset)

        # 3. data export
        self._log_event(EventType.EXPORT_START, "Exporting dataset statistics")
        self.exporter.export(dataset)
        result["artifacts"] = self.exporter.artifacts
        if self.cfg.export_original_dataset and self.cfg.export_shard_size <= 0:
            result["output_path"] = self.cfg.export_path
        if self.cfg.use_cache and self.cfg.cache_compress:
            from data_juicer.utils.compress import compress

            compress(dataset)

        # 4. analysis and output result to the export path
        # 4.1. Only consider fields in Fields.stats and Fields.meta
        # 4.2. For string fields, only consider its histogram
        # 4.3. For numeric fields, consider its histogram and box
        # 4.4. Otherwise, DO NOT analyze

        self._log_event(EventType.ANALYSIS_START, "Analyzing dataset statistics")
        if getattr(self.cfg, "summary_only", False):
            analysis = StreamingQuantileAnalysis(
                dataset,
                self.analysis_path,
                k=getattr(self.cfg, "streaming_quantile_k", DEFAULT_STREAMING_QUANTILE_K),
                backend=getattr(self.cfg, "streaming_quantile_backend", "auto"),
                chunk_size=getattr(self.cfg, "streaming_quantile_chunk_size", DEFAULT_STREAMING_QUANTILE_CHUNK_SIZE),
                fields=getattr(self.cfg, "streaming_quantile_fields", None),
                seed=getattr(self.cfg, "streaming_quantile_seed", 42),
            )
            summary = analysis.analyze(
                percentiles=getattr(self.cfg, "percentiles", None) or None, skip_export=skip_export
            )
            self.streaming_quantile_result = self.overall_result = summary
            if not skip_export:
                for extension in ("json", "csv"):
                    report = os.path.join(self.analysis_path, f"streaming_quantiles_summary.{extension}")
                    result["artifacts"].append({"kind": "analysis", "path": os.path.abspath(report)})
            return None if skip_return else dataset

        overall_analysis = OverallAnalysis(dataset, self.analysis_path)
        self.overall_result = overall_analysis.analyze(
            percentiles=self.cfg.percentiles, num_proc=self.cfg.np, skip_export=skip_export
        )

        logger.info(f"The overall analysis results are: {self.overall_result}")

        logger.info("Applying column-wise analysis on stats...")
        column_wise_analysis = ColumnWiseAnalysis(
            dataset,
            self.analysis_path,
            overall_result=self.overall_result,
            save_stats_in_one_file=self.cfg.save_stats_in_one_file,
        )
        column_wise_analysis.analyze(skip_export=skip_export)

        logger.info("Applying correlation analysis on stats...")
        correlation_analysis = CorrelationAnalysis(
            dataset,
            self.analysis_path,
        )
        correlation_analysis.analyze(skip_export=skip_export)
        report = os.path.join(self.analysis_path, "overall.csv")
        if not skip_export and os.path.isfile(report):
            result["artifacts"].append({"kind": "analysis", "path": os.path.abspath(report)})

        if not skip_return:
            return dataset
