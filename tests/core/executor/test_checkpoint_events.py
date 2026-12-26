from unittest.mock import Mock

import pytest

from data_juicer import job
from data_juicer.core.executor.event_logging_mixin import (
    EventLogger,
    EventLoggingMixin,
    EventType,
)
from data_juicer.utils.ckpt_utils import RayCheckpointManager
from data_juicer.utils.job import JobUtils, create_snapshot


@pytest.fixture
def executor(tmp_path):
    driver = EventLoggingMixin.__new__(EventLoggingMixin)
    driver.event_logger = EventLogger(tmp_path, job_id="trial")
    return driver


def test_local_save_without_operation_index_is_resumable(executor, tmp_path):
    # The standalone callback records a path on the event, without an operation index.
    executor._log_event(EventType.CHECKPOINT_SAVE, "Saved local checkpoint", checkpoint_path="ckpt/latest")
    plan = executor.analyze_resumption_state("trial")
    assert plan["resume_from_checkpoint"] == "ckpt/latest"
    assert plan["can_resume"]
    snapshot = create_snapshot(tmp_path)
    assert snapshot.resumable
    assert snapshot.checkpointed_operations == 0


def test_partition_save_round_trips_through_job_readers(executor, tmp_path):
    manager = RayCheckpointManager(str(tmp_path / "checkpoints"), event_logger=executor)
    dataset = Mock()
    path = manager.save_checkpoint(dataset, 3, "clean", partition_id=2)
    dataset.data.write_parquet.assert_called_once_with(path)

    state = job.status(tmp_path)
    assert state["latest_checkpoint"]["path"] == path
    assert state["latest_checkpoint"]["partition_id"] == 2
    assert {"kind": "checkpoint", "path": path} in state["artifacts"]
    assert job.events(tmp_path, kind="checkpoint")["events"][0]["checkpoint_path"] == path
    partition = JobUtils("trial", work_dir=tmp_path).get_partition_status()[2]
    assert partition["checkpoints"][0]["checkpoint_path"] == path
    assert executor.analyze_resumption_state("trial")["resume_from_checkpoint"] == path


def test_last_save_wins_over_legacy_save_and_later_load(executor, tmp_path):
    with executor.event_logger.jsonl_file.open("w") as stream:
        stream.write('{"event_type":"checkpoint_saved","timestamp":1,"metadata":{"checkpoint_path":"old"}}\n')
    executor.log_checkpoint_save(0, "clean", 1, "saved")
    executor._log_event(EventType.CHECKPOINT_LOAD, "Loaded checkpoint", metadata={"checkpoint_path": "loaded"})

    assert executor.analyze_resumption_state("trial")["resume_from_checkpoint"] == "saved"
    assert job.status(tmp_path)["latest_checkpoint"]["path"] == "loaded"


def test_load_alone_is_not_a_save(executor, tmp_path):
    executor.log_checkpoint_load(0, "clean", 0, "ckpt/input")
    assert job.status(tmp_path)["latest_checkpoint"]["path"] == "ckpt/input"
    plan = executor.analyze_resumption_state("trial")
    assert plan["resume_from_checkpoint"] is None
    assert not plan["can_resume"]
    assert not create_snapshot(tmp_path).resumable


def test_pathless_save_does_not_hide_a_previous_path(executor):
    executor.log_checkpoint_save(0, "clean", 0, "saved")
    executor._log_event(EventType.CHECKPOINT_SAVE, "No path recorded")
    assert executor.analyze_resumption_state("trial")["resume_from_checkpoint"] == "saved"


@pytest.mark.parametrize("boundary", [EventType.PROCESSING_START, EventType.JOB_RESTART])
def test_next_attempt_does_not_inherit_checkpoint(executor, tmp_path, boundary):
    executor.log_checkpoint_save(0, "clean", 0, "previous")
    executor._log_event(boundary, "Another attempt")
    assert executor.analyze_resumption_state("trial")["resume_from_checkpoint"] is None
    assert not create_snapshot(tmp_path).resumable
