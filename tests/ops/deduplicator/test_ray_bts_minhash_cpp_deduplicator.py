import unittest
from unittest.mock import Mock, patch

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

    def test_native_hash_batch_submits_bands_for_first_uids_and_links_exact_copies(self):
        import pyarrow as pa

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as module,
        )
        from data_juicer.ops.deduplicator.minhash import calc_minhash_batch_c
        from data_juicer.ops.deduplicator.tokenize import n_grams

        texts = ["abcdef gh", "other words", "abcdef gh", "distinct text", "other words"]
        runtime = Mock()
        runtime.get_runtime_context.return_value.get_node_id.return_value = "test-worker"
        uid_begin = 4096
        with patch.object(module, "ray", runtime):
            calculator = module.MinhashCalculator(1, 16, 4, 4, 2, "text", "character", 3)
            calculator.calc_minhash(pa.array(texts), uid_begin)
        actual_bands, links = runtime.get_actor.return_value.set_hash_pairs.remote.call_args.args
        tokens = [n_grams(calculator.tokenization_func(text), calculator.window_size) for text in texts]
        reference = calc_minhash_batch_c(
            tokens,
            uid_begin,
            calculator.perm_a,
            calculator.perm_b,
            calculator.empty_hash_value,
            calculator.hash_ranges,
            calculator.union_find_parallel_num,
            4,
        )
        anchors = {4096, 4097, 4099}
        self.assertCountEqual(actual_bands, [pair for pair in reference if pair[2] in anchors])
        self.assertEqual(links, [(4098, 4096), (4100, 4097)])

    @op_test_tag("ray")
    def test_native_merger_combines_exact_text_links_and_matching_bands(self):
        import ray

        from data_juicer.ops.deduplicator import (
            ray_bts_minhash_cpp_deduplicator as module,
        )

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        make_shard = module.define_hash_aggregator()
        make_merger = module.define_bts_union_find()
        shards = [make_shard.remote(2) for _ in range(2)]
        mergers = [make_merger.remote(256, 2, i, 1, 1, [], len(shards), []) for i in range(2)]
        try:
            ray.get(
                [
                    shards[0].set_hash_pairs.remote([(1, b"a", 2049)], [(4097, 2049)]),
                    shards[1].set_hash_pairs.remote([(1, b"a", 7), (1, b"b", 3911)], [(4098, 7)]),
                ]
            )
            self.assertEqual(ray.get(mergers[1].get_hash_table.remote(shards)), (2, 3))
            self.assertEqual(ray.get([mergers[1].find.remote(uid) for uid in (2049, 4097, 3911)]), [7, 7, 3911])
            self.assertEqual(ray.get(mergers[0].get_hash_table.remote(shards)), (0, 0))
            self.assertEqual(ray.get(mergers[0].find.remote(4098)), 7)
            self.assertEqual(ray.get([shard.get_hash_table.remote(1) for shard in shards]), [({}, []), ({}, [])])
        finally:
            for actor in [*mergers, *shards]:
                ray.kill(actor)


if __name__ == "__main__":
    unittest.main()
