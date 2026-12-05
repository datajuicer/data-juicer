import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
    def test_bitmap_filter_preserves_row_order_across_uid_partitions(self):
        import pyarrow as pa
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as minhash_module,
        )
        from data_juicer.utils.constant import HashKeys

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        actor_class = minhash_module.define_bts_union_find()
        actors = [actor_class.remote(256, 2, partition, 2, 1, [], 0, []) for partition in range(2)]
        size = minhash_module.BATCH_SIZE
        large = 1 << 62
        duplicate_uids = {15, size + 8, 2 * size + 31, large + 7}
        try:
            ray.get([actors[uid // size % 2].union.remote(uid - 1, uid) for uid in duplicate_uids])
            ray.get([actor.squeeze.remote() for actor in actors])
            filter_rows = minhash_module.MinhashFilter(
                union_find_list=actors,
                max_pending_filter_tasks=1,
                num_filter_task_returns=1,
            )
            uids = [
                size + 8,
                size + 1,
                15,
                2,
                2 * size + 31,
                2 * size,
                size + 10,
                large + 7,
                large + 5,
                3 * size + 10,
                3 * size,
            ]
            identifiers = list(range(len(uids)))
            source = pa.table({HashKeys.uid: uids, "record": identifiers})
            expected = [{"record": index} for index, uid in zip(identifiers, uids) if uid not in duplicate_uids]
            actual = filter_rows(source)
            self.assertEqual(actual.to_pylist(), expected)
            self.assertEqual(filter_rows(source.slice(0, 0)).column_names, ["record"])
        finally:
            for actor in actors:
                ray.kill(actor)


if __name__ == "__main__":
    unittest.main()
