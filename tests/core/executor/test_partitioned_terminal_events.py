import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from data_juicer.core.executor.event_logging_mixin import EventLogger
from data_juicer.core.executor.ray_executor_partitioned import PartitionedRayExecutor


class PartitionedTerminalEventTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.executor = PartitionedRayExecutor.__new__(PartitionedRayExecutor)
        self.executor.tmp_dir = os.path.join(temp.name, "tmp")
        self.executor.work_dir = temp.name
        self.executor.job_id = "terminal-test"
        self.executor.event_logger = EventLogger(temp.name, job_id=self.executor.job_id)
        self.executor.ckpt_manager = SimpleNamespace(checkpoint_enabled=False)
        self.executor.cfg = SimpleNamespace(export_path="out.parquet")

    def test_export_failure_records_one_terminal_event(self):
        error = FileExistsError("output is occupied")
        executor = self.executor
        summary = Path(executor.work_dir) / "job_summary.json"
        summary.write_text('{"status": "running", "resumption_command": "resume"}', encoding="utf-8")
        with patch.object(executor, "_process_job", side_effect=error), self.assertRaises(FileExistsError) as raised:
            executor.run()
        self.assertIs(raised.exception, error)
        with executor.event_logger.jsonl_file.open() as events:
            [event] = [json.loads(line) for line in events]
        self.assertEqual(event["event_type"], "job_failed")
        self.assertEqual(event["metadata"]["error_type"], "FileExistsError")
        self.assertEqual(json.loads(summary.read_text(encoding="utf-8"))["status"], "failed")

    def test_resume_rejection_does_not_change_historical_status(self):
        executor = self.executor
        executor.cfg._user_provided_job_id = True
        executor.cfg._resume_requested = True
        executor.log_job_complete(1, executor.cfg.export_path)
        historical_events = executor.event_logger.jsonl_file.read_bytes()
        with (
            patch.object(executor, "_resume_job", return_value="failed"),
            self.assertRaisesRegex(RuntimeError, "Unable to resume job"),
        ):
            executor.run()
        self.assertEqual(executor.event_logger.jsonl_file.read_bytes(), historical_events)
