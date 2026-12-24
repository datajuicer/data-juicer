import os
import pickle
import signal
import unittest
from unittest.mock import MagicMock, Mock, call, patch

from data_juicer.ops.base_op import DEFAULT_BATCH_SIZE
from data_juicer.ops.deduplicator.ray_basic_deduplicator import (
    ActorBackend,
    DedupSet,
    RedisBackend,
)
from data_juicer.ops.deduplicator.ray_document_deduplicator import (
    RayDocumentDeduplicator,
)
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase


class _KillOnceGate:
    def __init__(self):
        self.killed = False

    def should_kill(self) -> bool:
        if not self.killed:
            self.killed = True
            return True
        return False

    def was_killed(self) -> bool:
        return self.killed


class _KillOnceDocumentDeduplicator(RayDocumentDeduplicator):
    """SIGKILLs its Ray worker once after claiming a target batch."""

    def __init__(self, gate, kill_trigger_text: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gate = gate
        self.kill_trigger_text = kill_trigger_text

    def compute_stats_batched(self, samples, context=False):
        import ray

        out = super().compute_stats_batched(samples, context)
        if self.kill_trigger_text in samples[self.text_key] and ray.get(self.gate.should_kill.remote()):
            os.kill(os.getpid(), signal.SIGKILL)
        return out


class RayBasicDeduplicatorTest(DataJuicerTestCaseBase):

    def test_first_occurrences_only_are_submitted(self):
        op = RayDocumentDeduplicator(lowercase=True)
        self.assertTrue(op.is_batched_op())
        self.assertEqual(op.batch_size, DEFAULT_BATCH_SIZE)
        op.backend = Mock(wraps=DedupSet())
        self.assertTrue(op.process_single(op.compute_stats_single({"text": "seen"})))

        batch = op.compute_stats({"text": ["New", "seen", "new", "", None, "SEEN"]})
        self.assertEqual(op.process(batch), [True, False, False, True, False, False])
        op.backend.is_unique_batch.assert_called_once_with(
            [op.calculate_hash({"text": text}) for text in ["New", "seen", ""]],
            None,
        )
        self.assertFalse(op.process_single(op.compute_stats_single({"text": "new"})))

    def test_hash_error_skips_only_the_invalid_row(self):
        op = RayDocumentDeduplicator(skip_op_error=True)
        op.backend = DedupSet()
        batch = op.compute_stats({"text": ["a", 1, "b", "a"], "id": [0, 1, 2, 3]})
        self.assertEqual(batch["id"], [0, 2, 3])
        self.assertEqual(op.process(batch), [True, True, False])
        with self.assertRaises(AttributeError):
            RayDocumentDeduplicator(skip_op_error=False).compute_stats({"text": [1]})

    def test_dedup_set_replays_claims(self):
        dedup = DedupSet()
        self.assertEqual(dedup.is_unique_batch(["seen", "seen"]), [True, False])
        for _ in range(2):
            self.assertEqual(dedup.is_unique_batch(["seen", "a", "b"], "task-1:1"), [False, True, True])
            self.assertEqual(dedup.is_unique_batch(["a", "c"], "task-2:1"), [False, True])

    def test_actor_batch_submits_only_touched_shards_and_forwards_claim(self):
        backend = ActorBackend(4)
        actors = [Mock() for _ in range(4)]
        backend._dedup_sets = actors
        for actor in actors:
            actor.is_unique_batch.remote.side_effect = DedupSet().is_unique_batch

        with patch("data_juicer.ops.deduplicator.ray_basic_deduplicator.ray") as ray:
            ray.get.side_effect = lambda refs: refs
            self.assertEqual(backend.is_unique_batch(["a", "b", "e"], "task-1:1"), [True, True, True])
            ray.get.assert_called_once_with([[True, True], [True]])
            self.assertEqual(backend.is_unique_batch(["b", "e"], "task-2:1"), [False, False])
        self.assertEqual(actors[1].is_unique_batch.remote.call_args_list[0], call(["a", "e"], "task-1:1"))
        self.assertEqual(actors[2].is_unique_batch.remote.call_args_list[0], call(["b"], "task-1:1"))
        for index in (0, 3):
            actors[index].is_unique_batch.remote.assert_not_called()

    def test_redis_worker_pipelines_without_resetting_shared_state(self):
        driver, worker = MagicMock(), MagicMock()
        pipe = worker.pipeline.return_value.__enter__.return_value
        pipe.execute.return_value = [False, True]
        with patch("data_juicer.ops.deduplicator.ray_basic_deduplicator.redis") as redis:
            redis.from_url.side_effect = [driver, worker]
            backend = pickle.loads(pickle.dumps(RedisBackend("redis://localhost:6379")))
            self.assertEqual(backend.is_unique_batch(["seen", "new"]), [False, True])
        driver.flushdb.assert_called_once()
        worker.flushdb.assert_not_called()
        worker.pipeline.assert_called_once_with(transaction=False)
        self.assertEqual(pipe.setnx.call_args_list, [call("seen", 1), call("new", 1)])
        pipe.execute.assert_called_once_with()

    def test_redis_batch_idempotent_claim_uses_pipelined_setnx_and_get(self):
        driver, worker = MagicMock(), MagicMock()
        pipe = worker.pipeline.return_value.__enter__.return_value
        pipe.execute.return_value = [True, b"task-1:1", False, b"task-1:1", False, b"task-2:1"]
        with patch("data_juicer.ops.deduplicator.ray_basic_deduplicator.redis") as redis:
            redis.from_url.side_effect = [driver, worker]
            backend = pickle.loads(pickle.dumps(RedisBackend("redis://localhost:6379")))
            self.assertEqual(
                backend.is_unique_batch(["new", "replayed", "taken"], claim="task-1:1"),
                [True, True, False],
            )
        worker.pipeline.assert_called_once_with(transaction=False)
        self.assertEqual(
            pipe.setnx.call_args_list,
            [call("new", "task-1:1"), call("replayed", "task-1:1"), call("taken", "task-1:1")],
        )
        self.assertEqual(pipe.get.call_args_list, [call("new"), call("replayed"), call("taken")])
        pipe.execute.assert_called_once_with()

    def test_task_claim_sequencing_across_batches_and_retries(self):
        shared_backend = DedupSet()
        ctx = MagicMock()
        with patch("data_juicer.ops.deduplicator.ray_basic_deduplicator.ray") as mock_ray:
            mock_ray.is_initialized.return_value = True
            mock_ray.get_runtime_context.return_value = ctx

            op_attempt_1 = RayDocumentDeduplicator()
            op_attempt_1.backend = shared_backend
            ctx.get_task_id.return_value = "task-a"
            b1 = op_attempt_1.compute_stats({"text": ["doc_a", "doc_a", "doc_b"]})
            b2 = op_attempt_1.compute_stats({"text": ["doc_b", "doc_c"]})
            self.assertEqual(op_attempt_1.process(b1), [True, False, True])
            self.assertEqual(op_attempt_1.process(b2), [False, True])

            ctx.get_task_id.return_value = "task-b"
            b_other = op_attempt_1.compute_stats({"text": ["doc_c", "doc_d"]})
            self.assertEqual(op_attempt_1.process(b_other), [False, True])

            op_attempt_2 = RayDocumentDeduplicator()
            op_attempt_2.backend = shared_backend
            ctx.get_task_id.return_value = "task-a"
            self.assertEqual(op_attempt_2.process(op_attempt_2.compute_stats({"text": ["doc_a", "doc_a", "doc_b"]})), [True, False, True])
            self.assertEqual(op_attempt_2.process(op_attempt_2.compute_stats({"text": ["doc_b", "doc_c"]})), [False, True])
            self.assertEqual(op_attempt_2.process(op_attempt_2.compute_stats({"text": ["doc_d", "doc_e"]})), [False, True])

    def test_prepare_for_ray_execution_reuses_existing_actor_handles(self):
        class RemoteDedupSet:
            calls = 0

            @classmethod
            def remote(cls):
                cls.calls += 1
                return object()

        backend = ActorBackend(dedup_set_num=2, RemoteDedupSet=RemoteDedupSet)

        backend.prepare_for_ray_execution()
        dedup_sets = backend._dedup_sets
        backend.prepare_for_ray_execution()

        self.assertIs(backend._dedup_sets, dedup_sets)
        self.assertEqual(RemoteDedupSet.calls, 2)

    def test_redis_backend_requests_ray_materialization(self):
        op = RayDocumentDeduplicator(
            lowercase=False,
            ignore_non_character=False,
            dedup_set_num=1,
            batch_size=1,
            num_proc=4,
            auto_op_parallelism=False,
        )
        op.backend = RedisBackend.__new__(RedisBackend)

        self.assertTrue(op._prepare_for_ray_map_batches())

    @TEST_TAG("ray")
    def test_multi_batch_worker_failure_preserves_claimed_rows(self):
        import pyarrow as pa
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        if not ray.is_initialized():
            ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False, logging_level="ERROR")
            self.addCleanup(ray.shutdown)

        gate = ray.remote(_KillOnceGate).remote()
        trigger = "b1_kill_trigger"
        block_rows = [
            ["b0_u0", "b0_u1", "shared_0", "b0_dup", "b0_dup", "b0_u2", "b0_u3", "shared_1"],
            ["b1_u0", "b1_dup", "b1_dup", "same_task_dup", "b1_u1", "same_task_dup", "shared_0", trigger, "b1_u2", trigger, "shared_1", "b1_u3"],
            ["b2_u0", "b2_u1", "shared_0", "shared_1", "b2_u2", "b2_u3", "b2_dup", "b2_dup"],
        ]
        expected = {text for rows in block_rows for text in rows}
        blocks = [pa.table({"text": rows}) for rows in block_rows]

        op = _KillOnceDocumentDeduplicator(
            gate=gate,
            kill_trigger_text=trigger,
            dedup_set_num=2,
            batch_size=4,
            num_proc=2,
            auto_op_parallelism=False,
        )
        kept = [row["text"] for row in RayDataset(ray.data.from_arrow(blocks), auto_op_parallelism=False).process([op]).data.take_all()]
        self.assertTrue(ray.get(gate.was_killed.remote()))
        self.assertEqual(len(kept), len(expected))
        self.assertEqual(set(kept), expected)


if __name__ == "__main__":
    unittest.main()
