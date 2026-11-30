import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_juicer.utils.unittest_utils import TEST_TAG as op_test_tag


class RayBTSMinhashCppDeduplicatorTest(unittest.TestCase):

    def test_calc_minhash_batch_with_multiple_threads(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        pairs = calc_minhash_batch_c(
            [["a"], []],
            10,
            [1, 3],
            [0, 0],
            b"empty",
            [(0, 1), (1, 2)],
            4,
            2,
        )

        self.assertCountEqual(
            pairs,
            [
                (0, b"\x00\x00\x00\x00\x00\x00\x00\x00", 10),
                (0, b"\x01\x00\x00\x00\x00\x00\x00\x00", 10),
                (3, b"empty", 11),
            ],
        )

    def test_calc_minhash_batch_uses_explicit_noncontiguous_uids(self):
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c

        tokens = [["a"], [], ["b"]]
        settings = ([1, 3], [0, 0], b"empty", [(0, 1), (1, 2)], 4, 2)
        supplied = [2049, (1 << 62) + 1, 1]
        contiguous = calc_minhash_batch_c(tokens, 0, *settings)
        actual = calc_minhash_batch_c(tokens, supplied, *settings)
        self.assertCountEqual(actual, [(partition, key, supplied[uid]) for partition, key, uid in contiguous])
        with self.assertRaisesRegex(ValueError, "one UID per document"):
            calc_minhash_batch_c(tokens, supplied[:2], *settings)

    @op_test_tag("ray")
    def test_run_isolation_with_overlapping_uids_and_lazy_results(self):
        import ray

        from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
            RayBTSMinhashCppDeduplicator,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        first = [{"body": word, "payload": i} for i, word in enumerate(("a" * 16, "b" * 16, "c" * 16))]
        second = [{"body": word, "payload": i} for i, word in enumerate(("d" * 16, "e" * 16, "f" * 16))]
        source_a = ray.data.from_items([first[0], *first], override_num_blocks=1)
        source_b = ray.data.from_items([*second[:2], second[1], second[2]], override_num_blocks=1)

        with TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir:
            options = {
                "work_dir": work_dir,
                "text_key": "body",
                "tokenization": "character",
                "window_size": 3,
                "num_permutations": 16,
                "num_bands": 4,
                "num_rows_per_band": 4,
                "union_find_parallel_num": 2,
            }
            first_op = RayBTSMinhashCppDeduplicator(**options)
            second_op = RayBTSMinhashCppDeduplicator(**options)
            first_result = first_op.run(source_a)
            second_result = first_op.run(source_b)
            chained_result = second_op.run(second_result)

            self.assertCountEqual(chained_result.take_all(), second)
            self.assertCountEqual(first_result.take_all(), first)
            self.assertCountEqual(second_result.take_all(), second)
            tmp = Path(work_dir) / ".tmp" / ray.get_runtime_context().get_job_id()
            self.assertEqual(len(list(tmp.iterdir())), 3)

    @op_test_tag("ray")
    def test_hash_retry_reuses_committed_uids(self):
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        class RetryAfterBands(RuntimeError):
            pass

        @ray.remote(num_cpus=0)
        class Attempts:
            def __init__(self):
                self.uids_by_batch = {}
                self.failed_batch = None

            def record(self, task, texts, uids):
                batch = (task, tuple(texts))
                self.uids_by_batch.setdefault(batch, []).append(list(uids))
                if self.failed_batch is not None:
                    return False
                self.failed_batch = batch
                return True

            def history(self):
                return self.uids_by_batch[self.failed_batch]

        attempts = Attempts.remote()

        class RetryOneBatch(minhash_module.MinhashCalculator):
            def calc_minhash(self, text_list, uids, thread_num=4):
                super().calc_minhash(text_list, uids, thread_num)
                if isinstance(uids, int):
                    uids = range(uids, uids + len(text_list))
                task = ray.get_runtime_context().get_task_id()
                if ray.get(attempts.record.remote(task, text_list.to_pylist(), uids)):
                    raise RetryAfterBands("retry after sending C++ MinHash bands")

        expected = [
            {"body": "abcdefghij" * 3, "payload": "first"},
            {"body": "klmnopqrst" * 3, "payload": "second"},
        ]
        duplicates = [{**row, "body": row["body"] + "!"} for row in expected]
        source = ray.data.from_items(expected + duplicates, override_num_blocks=1)
        context = ray.data.DataContext.get_current()
        previous = context.actor_task_retry_on_errors
        try:
            context.actor_task_retry_on_errors = [RetryAfterBands]
            with (
                TemporaryDirectory(dir=Path(__file__).resolve().parent) as work_dir,
                patch.object(minhash_module, "MinhashCalculator", RetryOneBatch),
            ):
                op = minhash_module.RayBTSMinhashCppDeduplicator(
                    work_dir=work_dir,
                    text_key="body",
                    ignore_pattern="!",
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                self.assertCountEqual(op.run(source).take_all(), expected)
                attempts_seen = ray.get(attempts.history.remote())
                self.assertEqual(len(attempts_seen), 2)
                self.assertEqual(attempts_seen[0], attempts_seen[1])
        finally:
            context.actor_task_retry_on_errors = previous
            ray.kill(attempts)


if __name__ == "__main__":
    unittest.main()
