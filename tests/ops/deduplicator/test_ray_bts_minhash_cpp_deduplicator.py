import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from data_juicer.utils.unittest_utils import TEST_TAG as op_test_tag


class RayBTSMinhashCppDeduplicatorTest(unittest.TestCase):
    def test_shingle_chunks_preserve_all_bands_and_contiguous_uids(self):
        import pyarrow as pa

        from data_juicer.ops.deduplicator import minhash
        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as module,
        )
        from data_juicer.ops.deduplicator.tokenize import n_grams

        runtime = Mock()
        runtime.get_runtime_context.return_value.get_node_id.return_value = "worker"
        aggregator = Mock()
        texts = ["", "abcdefghijk", "多语言文本示例", "", "abcdefghijk", "café déduplication"]
        uid_begin = (1 << 62) + 1
        with (
            patch.object(module, "ray", runtime),
            patch.object(module, "SHINGLE_BATCH_TARGET_BYTES", 100, create=True),
            patch.object(minhash, "calc_minhash_batch_c", wraps=minhash.calc_minhash_batch_c) as native_hash,
        ):
            calculator = module.MinhashCalculator(
                {"worker": Mock()}, {"worker": [aggregator]}, 16, 4, 4, 2, "text", "character", 3
            )
            calculator.calc_minhash(pa.chunked_array([texts[:3], texts[3:]]), uid_begin)
        self.assertGreater(native_hash.call_count, 1)
        aggregator.set_hash_pairs.remote.assert_called_once()
        (actual,) = aggregator.set_hash_pairs.remote.call_args.args
        expected = minhash.calc_minhash_batch_c(
            [n_grams(calculator.tokenization_func(text), calculator.window_size) for text in texts],
            uid_begin,
            calculator.perm_a,
            calculator.perm_b,
            calculator.empty_hash_value,
            calculator.hash_ranges,
            calculator.union_find_parallel_num,
            4,
        )
        self.assertCountEqual(actual, expected)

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


if __name__ == "__main__":
    unittest.main()
