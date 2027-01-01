"""Shared event boundaries for local processing and analysis."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic

from data_juicer.utils.job.manifest import redact_config

from .event_logging_mixin import EventLoggingMixin, EventType


class LocalObservationMixin(EventLoggingMixin):
    @contextmanager
    def _observe_run(self, task):
        started = monotonic()
        self.metrics_path = None
        if self.cfg.open_monitor:
            directory = Path(self.work_dir) / "monitor"
            directory.mkdir(exist_ok=True, parents=True)
            self.metrics_path = directory / "metrics.jsonl"
            # A new inode distinguishes a fresh run even if the same directory is reused.
            with NamedTemporaryFile(dir=directory, delete=False) as stream:
                pass
            os.replace(stream.name, self.metrics_path)

        metadata = {
            "task": task,
            "open_monitor": self.cfg.open_monitor,
            "open_tracer": task == "process" and self.cfg.open_tracer,
        }
        self._log_event(EventType.PROCESSING_START, "Preparing dataset and operators", metadata=metadata)
        result = {}
        try:
            yield result
        except Exception as exc:
            self.log_job_failed(str(exc), monotonic() - started)
            raise
        self.log_job_complete(monotonic() - started, result.get("output_path"), result=result)

    @contextmanager
    def _observe_op(self, name, index, total, input_rows, op_args=None):
        """Record actual local steps, including fused operators and resumed pipelines."""
        node = (
            self._get_dag_node_for_operation(name, index, partition_id=0)
            if getattr(self, "pipeline_dag", None)
            else None
        )
        metadata = {"total_operators": total, "input_rows": input_rows}
        if node:
            self._mark_dag_node_started(node)
        redacted_args = redact_config(op_args) if op_args is not None else {}
        if not isinstance(redacted_args, dict):
            redacted_args = {"value": redacted_args}
        self.log_op_start(0, name, index, redacted_args, metadata=metadata)
        start = monotonic()
        try:
            yield metadata
        except Exception as exc:
            if node:
                self._mark_dag_node_failed(node, str(exc), monotonic() - start)
            self.log_op_failed(0, name, index, str(exc), 0, metadata=metadata)
            raise
        duration = monotonic() - start
        if node:
            self._mark_dag_node_completed(node, duration)
        self.log_op_complete(0, name, index, duration, None, input_rows, metadata["output_rows"], metadata=metadata)
