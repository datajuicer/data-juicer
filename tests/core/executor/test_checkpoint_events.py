import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from data_juicer import job
from data_juicer.core.executor.event_logging_mixin import (
    EventLogger,
    EventLoggingMixin,
    EventType,
)
from data_juicer.utils.ckpt_utils import RayCheckpointManager
from data_juicer.utils.job import JobUtils, create_snapshot


class TestCheckpointEvents(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)
        self.executor = EventLoggingMixin.__new__(EventLoggingMixin)
        self.executor.event_logger = EventLogger(self.tmp_path, job_id="trial")

    def test_local_save_without_operation_index_is_resumable(self):
        # The standalone callback records a path on the event, without an operation index.
        self.executor._log_event(EventType.CHECKPOINT_SAVE, "Saved local checkpoint", checkpoint_path="ckpt/latest")
        plan = self.executor.analyze_resumption_state("trial")
        self.assertEqual(plan["resume_from_checkpoint"], "ckpt/latest")
        self.assertTrue(plan["can_resume"])
        snapshot = create_snapshot(self.tmp_path)
        self.assertTrue(snapshot.resumable)
        self.assertEqual(snapshot.checkpointed_operations, 0)

    def test_partition_save_round_trips_through_job_readers(self):
        manager = RayCheckpointManager(str(self.tmp_path / "checkpoints"), event_logger=self.executor)
        dataset = Mock()
        path = manager.save_checkpoint(dataset, 3, "clean", partition_id=2)
        dataset.data.write_parquet.assert_called_once_with(path)

        state = job.status(self.tmp_path)
        self.assertEqual(state["latest_checkpoint"]["path"], path)
        self.assertEqual(state["latest_checkpoint"]["partition_id"], 2)
        self.assertIn({"kind": "checkpoint", "path": path}, state["artifacts"])
        self.assertEqual(job.events(self.tmp_path, kind="checkpoint")["events"][0]["checkpoint_path"], path)
        partition = JobUtils("trial", work_dir=self.tmp_path).get_partition_status()[2]
        self.assertEqual(partition["checkpoints"][0]["checkpoint_path"], path)
        self.assertEqual(self.executor.analyze_resumption_state("trial")["resume_from_checkpoint"], path)

    def test_last_save_wins_over_legacy_save_and_later_load(self):
        with self.executor.event_logger.jsonl_file.open("w") as stream:
            stream.write('{"event_type":"checkpoint_saved","timestamp":1,"metadata":{"checkpoint_path":"old"}}\n')
        self.executor.log_checkpoint_save(0, "clean", 1, "saved")
        self.executor._log_event(EventType.CHECKPOINT_LOAD, "Loaded checkpoint", metadata={"checkpoint_path": "loaded"})

        self.assertEqual(self.executor.analyze_resumption_state("trial")["resume_from_checkpoint"], "saved")
        self.assertEqual(job.status(self.tmp_path)["latest_checkpoint"]["path"], "loaded")

    def test_load_alone_is_not_a_save(self):
        self.executor.log_checkpoint_load(0, "clean", 0, "ckpt/input")
        self.assertEqual(job.status(self.tmp_path)["latest_checkpoint"]["path"], "ckpt/input")
        plan = self.executor.analyze_resumption_state("trial")
        self.assertIsNone(plan["resume_from_checkpoint"])
        self.assertFalse(plan["can_resume"])
        self.assertFalse(create_snapshot(self.tmp_path).resumable)

    def test_pathless_save_does_not_hide_a_previous_path(self):
        self.executor.log_checkpoint_save(0, "clean", 0, "saved")
        self.executor._log_event(EventType.CHECKPOINT_SAVE, "No path recorded")
        self.assertEqual(self.executor.analyze_resumption_state("trial")["resume_from_checkpoint"], "saved")

    def _check_new_attempt(self, boundary):
        self.executor.log_checkpoint_save(0, "clean", 0, "previous")
        self.executor._log_event(boundary, "Another attempt")
        self.assertIsNone(self.executor.analyze_resumption_state("trial")["resume_from_checkpoint"])
        self.assertFalse(create_snapshot(self.tmp_path).resumable)

    def test_processing_start_clears_checkpoint(self):
        self._check_new_attempt(EventType.PROCESSING_START)

    def test_restart_clears_checkpoint(self):
        self._check_new_attempt(EventType.JOB_RESTART)


if __name__ == "__main__":
    unittest.main()
