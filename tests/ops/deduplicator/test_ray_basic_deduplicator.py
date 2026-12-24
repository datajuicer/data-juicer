import pickle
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
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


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
            [op.calculate_hash({"text": text}) for text in ["New", "seen", ""]]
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

    def test_actor_batch_submits_only_touched_shards_before_waiting(self):
        backend = ActorBackend(4)
        actors = [Mock() for _ in range(4)]
        backend._dedup_sets = actors
        for actor in actors:
            actor.is_unique_batch.remote.side_effect = DedupSet().is_unique_batch

        with patch("data_juicer.ops.deduplicator.ray_basic_deduplicator.ray") as ray:
            ray.get.side_effect = lambda refs: refs
            self.assertEqual(backend.is_unique_batch(["a", "b", "a", "e", "b"]), [True, True, False, True, False])
            ray.get.assert_called_once_with([[True, False, True], [True, False]])
        actors[1].is_unique_batch.remote.assert_called_once_with(["a", "a", "e"])
        actors[2].is_unique_batch.remote.assert_called_once_with(["b", "b"])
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


if __name__ == "__main__":
    unittest.main()
