import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from data_juicer.core.executor.dag_execution_mixin import DAGExecutionMixin
from data_juicer.core.executor.dag_execution_strategies import NonPartitionedDAGStrategy
from data_juicer.core.executor.event_logging_mixin import EventType
from data_juicer.core.executor.local_observation import LocalObservationMixin
from data_juicer.core.executor.pipeline_dag import PipelineDAG


class _Observer(LocalObservationMixin, DAGExecutionMixin):
    executor_type = "default"

    def __init__(self, work_dir):
        self.work_dir = work_dir
        self.cfg = SimpleNamespace(job_id="trial", open_monitor=False, open_tracer=True)
        DAGExecutionMixin.__init__(self)
        LocalObservationMixin.__init__(self)


class TestLocalObservation(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.observer = _Observer(Path(directory.name))

    def test_dataset_setup_failure_replaces_previous_result_and_preserves_exception(self):
        from data_juicer.utils.job.readers import status

        observer = self.observer
        with observer._observe_run("process") as result:
            result.update(output_path="previous.jsonl", output_rows=5)
        self.assertEqual(status(observer.work_dir)["status"], "completed")

        error = ValueError("private input detail")
        with self.assertRaises(ValueError) as caught, observer._observe_dataset_setup("analyze"):
            raise error
        self.assertIs(caught.exception, error)
        failed = status(observer.work_dir)
        self.assertEqual(failed["task"], "analyze")
        self.assertEqual(failed["status"], "failed")
        self.assertIsNone(failed["result"])
        self.assertIsNone(failed["output_path"])
        self.assertIn("Dataset setup failed (ValueError)", failed["error_message"])
        self.assertNotIn(str(error), Path(observer.event_logger.jsonl_file).read_text(encoding="utf-8"))

    def test_dataset_setup_is_silent_on_success_and_logging_errors_are_secondary(self):
        observer = self.observer
        with observer._observe_dataset_setup("process"):
            pass
        self.assertFalse(observer.get_events())
        with patch.object(observer, "_log_event", side_effect=OSError("unavailable")) as record:
            with self.assertRaisesRegex(ValueError, "source"), observer._observe_dataset_setup("process"):
                raise ValueError("source")
            record.assert_called_once()
            observer.event_logger = None
            with self.assertRaisesRegex(ValueError, "source"), observer._observe_dataset_setup("process"):
                raise ValueError("source")
            record.assert_called_once()

    def test_analysis_replaces_metrics_stream_and_suppresses_tracing(self):
        observer = self.observer
        observer.cfg.open_monitor = True
        path = observer.work_dir / "monitor" / "metrics.jsonl"
        path.parent.mkdir()
        path.write_text("old sample\n")
        with path.open() as previous, observer._observe_run("analyze"):
            self.assertEqual(observer.metrics_path, path)
            self.assertEqual(path.read_bytes(), b"")
            self.assertEqual(previous.read(), "old sample\n")
            (start,) = observer.get_events(event_type=EventType.PROCESSING_START)
            self.assertEqual(start.metadata, {"task": "analyze", "open_monitor": True, "open_tracer": False})

    def test_unmonitored_process_clears_previous_path_and_reports_result(self):
        observer = self.observer
        observer.metrics_path = observer.work_dir / "old.jsonl"
        with observer._observe_run("process") as result:
            self.assertIsNone(observer.metrics_path)
            result.update(output_path="out.jsonl", output_rows=4)
        start, complete = observer.get_events()
        self.assertTrue(start.metadata["open_tracer"])
        self.assertEqual(complete.event_type, EventType.JOB_COMPLETE)
        self.assertEqual(complete.metadata["output_path"], "out.jsonl")
        self.assertEqual(complete.metadata["result"], result)

    def _repeated_operator_nodes(self):
        observer = self.observer
        observer.pipeline_dag = PipelineDAG(observer.work_dir)
        observer.dag_execution_strategy = NonPartitionedDAGStrategy()
        observer.pipeline_dag.nodes = observer.dag_execution_strategy.generate_dag_nodes(
            [SimpleNamespace(_name="clean"), SimpleNamespace(_name="clean")]
        )
        return observer.pipeline_dag.nodes.values()

    @patch("data_juicer.core.executor.local_observation.monotonic", side_effect=[10, 12])
    def test_resumed_step_updates_only_matching_dag_node(self, clock):
        first, second = self._repeated_operator_nodes()
        with self.observer._observe_op("clean", 1, 2, 7) as step:
            self.assertEqual(second["status"], "running")
            step["output_rows"] = 3
        self.assertEqual(first["status"], "pending")
        self.assertEqual(second["status"], "completed")
        (complete,) = self.observer.get_events(event_type=EventType.OP_COMPLETE)
        self.assertEqual(second["actual_duration"], 2)
        self.assertEqual(complete.metadata["duration_seconds"], 2)
        self.assertEqual(complete.metadata["output_rows"], 3)

    def test_failure_propagates_from_dag_node_to_job(self):
        _, node = self._repeated_operator_nodes()
        error = ValueError("bad sample")
        with self.assertRaises(ValueError) as caught, self.observer._observe_run("process"):
            with self.observer._observe_op("clean", 1, 2, 7):
                raise error
        self.assertIs(caught.exception, error)
        self.assertEqual(node["status"], "failed")
        self.assertEqual(node["error_message"], str(error))
        op, job = self.observer.get_events()[-2:]
        self.assertEqual((op.event_type, job.event_type), (EventType.OP_FAILED, EventType.JOB_FAILED))
        self.assertEqual(op.metadata["input_rows"], 7)
        self.assertEqual(op.error_message, str(error))
        self.assertEqual(job.error_message, str(error))
