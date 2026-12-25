import os
import random
import shutil
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator import (
    EDGE_DTYPE,
    BTSUnionFind,
    EdgeBuffer,
    RayBTSMinhashDeduplicator,
    RayBTSMinhashDeduplicatorWithUid,
    _group_contiguous_uid_ranges,
    _group_edges_by_destination,
    _group_uid_columns,
    _hash_pair_dtype,
    _parent_to_arrays,
    _union_edges,
    get_remote_classes,
)
from data_juicer.ops.deduplicator.ray_bts_minhash_cpp_deduplicator import (
    RayBTSMinhashCppDeduplicator,
)
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, TEST_TAG


class RayBTSMinhashStorageTest(unittest.TestCase):
    # Each Ray container has its own /tmp. All nodes share the test checkout.
    checkpoint_parent = os.path.dirname(os.path.abspath(__file__))

    def test_short_inputs_produce_one_shingle(self):
        for mode, text, expected in [
            ("space", "a b", {b"a b"}),
            ("space", "   ", set()),
            ("character", "ab", {b"ab"}),
            ("punctuation", "a,b", {b"a b"}),
        ]:
            with self.subTest(tokenization=mode, text=text):
                op = RayBTSMinhashDeduplicator(tokenization=mode, window_size=5)
                self.assertEqual(op.tokenization_func(text), expected)

    def test_cpu_band_columns_match_tuple_messages_and_duplicate_roots(self):
        operator = RayBTSMinhashDeduplicator(
            tokenization="character", window_size=2, num_bands=3, num_rows_per_band=2, num_permutations=8
        )
        operator.union_find_parallel_num = 4
        signature = np.array([7, 0, 1, 0, 255, 0, 999, 999], dtype=np.uint32)
        empty_values = np.full(2, np.iinfo(np.uint32).max, dtype=np.uint32)
        operator.empty_hash_value = bytes(4) + empty_values.tobytes()
        operator.empty_hash_table_id = int(empty_values[0]) % 4
        uid_values = [(1 << 64) - 1, -(1 << 63), 3, 12]
        expected = {1: [], 3: []}
        for uid, values in zip(uid_values, (signature, empty_values, signature, signature)):
            for band, start in enumerate(range(0, min(len(values), 6), 2)):
                key = band.to_bytes(4, "big") + values[start : start + 2].tobytes()
                expected[int(values[start]) % 4].append((key, uid))

        actual = {}

        def remote(owner):
            def receive(keys, uids):
                actual[owner] = (keys, uids)

            return SimpleNamespace(add_hash_pair_columns=SimpleNamespace(remote=receive))

        operator.union_find_list = [remote(owner) for owner in range(4)]
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        with patch(f"{module}._minhash_values_from_tokens", return_value=signature), patch("ray.get"):
            operator.calc_minhash(pa.array(["abc", "", "abc", "a"]), uid_values)

        self.assertEqual(set(actual), set(expected))
        for owner, (keys, uids) in actual.items():
            self.assertEqual(list(zip(keys.view(f"V{keys.itemsize}").tolist(), uids.tolist())), expected[owner])
            columns, tuples = [BTSUnionFind(2, 4, owner, [], 20, 10) for _ in range(2)]
            columns.add_hash_pair_columns(keys, uids)
            tuples.add_key_value_pairs(expected[owner])
            columns.flush_key_value_pairs()
            tuples.flush_key_value_pairs()
            self.assertEqual(columns.parent, tuples.parent)

        actual.clear()
        with patch("ray.get"):
            operator.calc_minhash(pa.array([""] * 2049), range(2049))
        self.assertEqual(set(actual), {operator.empty_hash_table_id})
        keys, uids = actual[operator.empty_hash_table_id]
        self.assertEqual(keys.tobytes(), operator.empty_hash_value * 2049)
        np.testing.assert_array_equal(uids, np.arange(2049))

    @TEST_TAG("ray")
    def test_chained_auto_uid_runs_read_only_their_own_checkpoint(self):
        import ray

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        kept = {"text": "abcdefghij", "group": "keep"}
        removed = {"text": "klmnopqrst", "group": "remove"}
        source = ray.data.from_items([kept, kept, removed, removed], override_num_blocks=1)
        with TemporaryDirectory(dir=self.checkpoint_parent) as work_dir:
            ops = [
                RayBTSMinhashDeduplicator(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                for _ in range(2)
            ]
            filtered = ops[0].run(source).filter(lambda row: row["group"] == "keep")
            result = ops[1].run(filtered)
            self.assertEqual(result.take_all(), [kept])

    @TEST_TAG("ray")
    def test_reused_operator_keeps_each_lazy_result_bound_to_its_actors(self):
        import ray

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        for op_class in (RayBTSMinhashDeduplicator, RayBTSMinhashDeduplicatorWithUid):
            with self.subTest(operator=op_class.__name__), TemporaryDirectory(dir=self.checkpoint_parent) as work_dir:
                def source(texts):
                    rows = [{"text": text} for text in texts]
                    if op_class is RayBTSMinhashDeduplicatorWithUid:
                        for uid, row in enumerate(rows):
                            row[HashKeys.uid] = uid
                    return ray.data.from_items(rows, override_num_blocks=1)

                op = op_class(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                )
                first = op.run(source(["abcdefghij", "abcdefghij"]))
                later_texts = ["klmnopqrst", "uvwxyz0123"]
                second = op.run(source(later_texts))
                self.assertCountEqual(second.take_all(), [{"text": text} for text in later_texts])
                self.assertEqual(first.take_all(), [{"text": "abcdefghij"}])

    @TEST_TAG("ray")
    def test_runtime_fallback_retries_minhash_with_fresh_state(self):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        expected = [{"text": "abcdefghij"}, {"text": "klmnopqrst"}]
        runtime_env = {"env_vars": {"MINHASH_FALLBACK_TEST": "1"}}
        for op_class in (RayBTSMinhashDeduplicator, RayBTSMinhashDeduplicatorWithUid):
            with self.subTest(operator=op_class.__name__), TemporaryDirectory(dir=self.checkpoint_parent) as work_dir:
                attempts = []

                class FailAfterMerge(op_class):
                    def merge(self):
                        super().merge()
                        attempts.append(self.runtime_env)
                        if self.runtime_env is not None:
                            raise RuntimeError("first attempt stopped after merging")

                rows = [row.copy() for row in expected for _ in range(2)]
                if op_class is RayBTSMinhashDeduplicatorWithUid:
                    for uid, row in enumerate(rows):
                        row[HashKeys.uid] = uid
                dataset = RayDataset(ray.data.from_items(rows, override_num_blocks=1), auto_op_parallelism=False)
                op = FailAfterMerge(
                    work_dir=work_dir,
                    tokenization="character",
                    window_size=3,
                    num_permutations=16,
                    num_bands=4,
                    num_rows_per_band=4,
                    union_find_parallel_num=1,
                    runtime_env=runtime_env,
                )
                self.assertCountEqual(dataset.process(op).data.take_all(), expected)
                self.assertEqual(attempts, [runtime_env, None])
                self.assertEqual(op.runtime_env, runtime_env)

    def test_contiguous_filter_ranges_match_tuple_queries(self):
        cases = [
            (pa.int64(), -1001),
            (pa.int64(), (1 << 63) - 2004),
            (pa.uint64(), (1 << 64) - 2004),
        ]
        for uid_type, first in cases:
            with self.subTest(uid_type=uid_type, first=first):
                uids = list(range(first, first + 2004))
                column = pa.chunked_array([uids[:3], [], uids[3:1005], uids[1005:]], type=uid_type)
                groups = _group_contiguous_uid_ranges(column, parallel_num=3)
                for owner in range(3):
                    pairs = [(uid, index) for index, uid in enumerate(uids) if uid // 1000 % 3 == owner]
                    ranges = groups.get(owner, [])
                    self.assertEqual(sum(length for _, _, length in ranges), len(pairs))
                    union_find = BTSUnionFind(256, 3, owner, [], 20, 10)
                    union_find.parent = set(uids[::7])
                    self.assertEqual(union_find.dup_idx_ranges(ranges), union_find.dup_idx(pairs))

    def test_contiguous_filter_ranges_validate_interior_and_chunks(self):
        for chunks in ([[2, 4, 3, 5]], [[2, 4], [4, 5]], [[2, None, 4, 5]], [[2.0, 3.0]]):
            with self.subTest(chunks=chunks):
                self.assertIsNone(_group_contiguous_uid_ranges(pa.chunked_array(chunks), parallel_num=2))
        self.assertEqual(_group_contiguous_uid_ranges(pa.chunked_array([[]], type=pa.uint64()), parallel_num=2), {})

    def test_uid_column_queries_preserve_integer_values_and_offsets(self):
        cases = (
            (pa.int8(), [-128, 0, -2, 127]),
            (pa.int64(), [-(1 << 63), 12, -1001, (1 << 63) - 1]),
            (pa.uint64(), [(1 << 64) - 1, 7, 1 << 63, 1001]),
        )
        for dtype, values in cases:
            with self.subTest(dtype=dtype):
                column = pa.chunked_array([values[:1], [], values[1:]], type=dtype)
                groups = _group_uid_columns(column, parallel_num=4)
                actual = []
                for owner, (uids, rows) in groups.items():
                    self.assertEqual(uids.tolist(), [values[row] for row in rows])
                    self.assertTrue(all(uid // 1000 % 4 == owner for uid in uids.tolist()))
                    actor = BTSUnionFind(256, 4, owner, [], 20, 10)
                    actor.parent = set(values[::2])
                    actual.extend(actor.dup_idx_columns((uids, rows)).tolist())
                self.assertEqual(sorted(actual), [0, 2])
        self.assertIsNone(_group_uid_columns(pa.chunked_array([[2, None]], type=pa.int64()), parallel_num=4))
        self.assertIsNone(_group_uid_columns(pa.chunked_array([[2.0, 4.0]]), parallel_num=4))

    def test_rebalancing_uses_flat_roots_to_choose_shard_representatives(self):
        actor = BTSUnionFind(256, 3, 0, [], 20, 10)
        actor.parent = {
            3500: 2501,
            2501: 1004,
            1004: -10,
            1002: -10,
            1066: 2501,
            4002: -10,
            3001: -10,
            8001: 7001,
            7001: 6001,
        }
        expected = {
            3500: 3001,
            2501: -10,
            1004: 1002,
            1002: -10,
            1066: 1002,
            4002: 1002,
            3001: -10,
            8001: 6001,
            7001: 6001,
        }
        for _ in range(2):
            actor.rebalancing()
            self.assertEqual(actor.parent, expected)

    def test_communication_keeps_full_snapshot_with_independent_owned_parents(self):
        prior = {3: -1, 1004: -5, 2006: 3, 3007: 3}
        for partitions, expected_local, expected_edges in (
            (4, {3: -1}, [(1004, -5), (3007, 3)]),
            (3, {3: -1, 3007: 3}, [(1004, -5), (3007, 3)]),
            (1, prior, [(3007, 3)]),
        ):
            with self.subTest(partitions=partitions):
                actor = BTSUnionFind(256, partitions, 0, [], 20, 10)
                actor.parent = prior.copy()
                actor.old_parent = prior | {3007: 3009}
                with patch.object(actor, "set_edge_buffer") as set_edge_buffer:
                    actor.communication()
                uids, roots = set_edge_buffer.call_args.args
                self.assertEqual(list(zip(uids.tolist(), roots.tolist())), expected_edges)
                self.assertEqual(list(actor.parent.items()), list(expected_local.items()))
                self.assertEqual(list(actor.old_parent.items()), list(prior.items()))
                actor.parent[3] = -2
                self.assertEqual(actor.old_parent, prior)

    def test_compact_edge_layout_and_partitioning(self):
        self.assertEqual(EDGE_DTYPE.itemsize, 16)
        uids = np.array([-2000, 10, 1500, 3100], dtype=np.int64)
        parents = np.array([10, 2500, 1500, -100], dtype=np.int64)

        edges, offsets = _group_edges_by_destination(uids, parents, parallel_num=3)
        actual = {}
        for destination in range(3):
            start, end = offsets[destination : destination + 2]
            actual[destination] = sorted(
                zip(edges["u"][start:end].tolist(), edges["v"][start:end].tolist())
            )

        expected = {destination: [] for destination in range(3)}
        for u, v in zip(uids.tolist(), parents.tolist()):
            hash_u = u // 1000 % 3
            hash_v = v // 1000 % 3
            expected[hash_u].append((u, v))
            if hash_u != hash_v:
                expected[hash_v].append((u, v))
        expected = {destination: sorted(values) for destination, values in expected.items()}

        self.assertEqual(actual, expected)

    def test_edge_buffer_returns_each_partition_once(self):
        uids = np.array([1, 1001, 2001], dtype=np.int64)
        parents = np.array([2001, 1, 1001], dtype=np.int64)
        edges, offsets = _group_edges_by_destination(uids, parents, parallel_num=3)
        buffer = EdgeBuffer()
        buffer.set_edges(edges, offsets)

        for destination in (2, 0, 1):
            expected_size = int(offsets[destination + 1] - offsets[destination])
            self.assertEqual(len(buffer.get_edges(destination)), expected_size)
            self.assertEqual(len(buffer.get_edges(destination)), 0)

        self.assertEqual(buffer.remaining, 0)
        self.assertEqual(len(buffer.edges), 0)

    def test_compact_edges_preserve_connected_components(self):
        union_find = BTSUnionFind(256, 3, 0, [], 20, 10)
        edges = np.array([(5, 2), (2, -3), (9, 10)], dtype=EDGE_DTYPE)
        _union_edges(union_find, edges, chunk_size=2)

        self.assertEqual(union_find.find(5), -3)
        self.assertEqual(union_find.find(2), -3)
        self.assertEqual(union_find.find(9), 9)
        self.assertEqual(union_find.find(10), 9)

    def test_parent_arrays_are_signed_and_order_aligned(self):
        uids, parents = _parent_to_arrays({-2: -3, 7: -2})

        self.assertEqual(uids.dtype, np.dtype(np.int64))
        self.assertEqual(parents.dtype, np.dtype(np.int64))
        self.assertEqual(uids.tolist(), [-2, 7])
        self.assertEqual(parents.tolist(), [-3, -2])

    def test_large_uids_fall_back_without_changing_values(self):
        high_uid = 1 << 63
        low_uid = -(1 << 63) - 1001
        uids, parents = _parent_to_arrays({high_uid: low_uid})

        self.assertTrue(uids.dtype.hasobject)
        self.assertTrue(parents.dtype.hasobject)
        edges, offsets = _group_edges_by_destination(uids, parents, parallel_num=3)
        self.assertTrue(edges.dtype.hasobject)
        self.assertEqual(offsets[-1], 2)
        self.assertEqual(set(zip(edges["u"].tolist(), edges["v"].tolist())), {(high_uid, low_uid)})

    def test_large_uids_fall_back_during_bts_phases(self):
        high_uid = 1 << 63
        union_find = BTSUnionFind(256, 2, 0, [], 20, 10)
        union_find.add_key_value_pairs([(b"same", high_uid), (b"same", high_uid + 1000)])
        with patch.object(union_find, "set_edge_buffer") as set_edge_buffer:
            union_find.edge_redistribution()
        uids, parents = set_edge_buffer.call_args.args
        self.assertTrue(uids.dtype.hasobject)
        self.assertEqual(list(zip(uids.tolist(), parents.tolist())), [(high_uid + 1000, high_uid)])

        union_find.parent = {high_uid + 1000: high_uid}
        union_find.old_parent = {}
        with patch.object(union_find, "set_edge_buffer") as set_edge_buffer:
            union_find.communication()
        uids, parents = set_edge_buffer.call_args.args
        self.assertTrue(uids.dtype.hasobject)
        self.assertEqual(list(zip(uids.tolist(), parents.tolist())), [(high_uid + 1000, high_uid)])

    @TEST_TAG("ray")
    def test_compact_edges_merge_across_ray_actors(self):
        import ray

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        remote_classes = get_remote_classes()
        for uid_base in (0, 1 << 63, 1 << 80, -(1 << 80)):
            edge_buffers = [remote_classes["EdgeBuffer"].remote() for _ in range(2)]
            union_finds = [
                remote_classes["BTSUnionFind"].remote(256, 2, actor_id, edge_buffers, 20, 10) for actor_id in range(2)
            ]
            try:
                ray.get(
                    [union_finds[0].add_key_value_pairs.remote([(b"a", uid_base), (b"a", uid_base + 1000)])]
                    + [union_finds[1].add_key_value_pairs.remote([(b"b", uid_base + 1000), (b"b", uid_base + 2000)])]
                )
                ray.get([union_find.edge_redistribution.remote() for union_find in union_finds])
                while any(ray.get([union_find.balanced_union_find.remote() for union_find in union_finds])):
                    ray.get([union_find.communication.remote() for union_find in union_finds])
                ray.get([union_find.squeeze.remote() for union_find in union_finds])

                queries = [(uid_base + offset, index) for index, offset in enumerate((0, 1000, 2000))]
                duplicate_indices = ray.get(
                    [
                        union_find.dup_idx.remote(
                            [(uid, index) for uid, index in queries if uid // 1000 % 2 == actor_id]
                        )
                        for actor_id, union_find in enumerate(union_finds)
                    ]
                )
                self.assertEqual(sorted(duplicate_indices[0] + duplicate_indices[1]), [1, 2])
            finally:
                for actor in union_finds + edge_buffers:
                    ray.kill(actor)

    @TEST_TAG("ray")
    def test_banded_minhash_preserves_large_uids(self):
        import ray

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        signatures = pa.array([[0, 1, 2, 3], [0, 1, 2, 3], [4, 5, 6, 7]], type=pa.list_(pa.uint32()))
        for uid in (0, 1 << 63, 1 << 80, -(1 << 80)):
            with self.subTest(uid=uid):
                op = RayBTSMinhashDeduplicator(
                    num_permutations=4, num_bands=2, num_rows_per_band=2, union_find_parallel_num=2
                )
                op._ensure_actors()
                try:
                    # Exercise the band ingestion path used by GPU MinHash
                    # without requiring CUDA to generate the signatures.
                    op.band_minhash(signatures, [uid, 5, 7])
                    op.merge()
                    queries = [(uid, 0), (5, 1), (7, 2)]
                    duplicates = ray.get(
                        [
                            union_find.dup_idx.remote(
                                [(value, index) for value, index in queries if value // 1000 % 2 == actor_id]
                            )
                            for actor_id, union_find in enumerate(op.union_find_list)
                        ]
                    )
                    self.assertEqual(sorted(duplicates[0] + duplicates[1]), [0 if uid > 5 else 1])
                finally:
                    for actor in op.union_find_list + op.remote_edge_buffers:
                        ray.kill(actor)

    @TEST_TAG("ray")
    def test_stable_uid_filters_the_same_rows_it_hashes(self):
        import ray

        if not ray.is_initialized():
            ray.init("auto", ignore_reinit_error=True)

        @ray.remote
        class Visits:
            def __init__(self):
                self.count = 0

            def next(self):
                self.count += 1
                return self.count

            def total(self):
                return self.count

        visits = Visits.remote()

        def stamp(table):
            visit = ray.get(visits.next.remote())
            return table.append_column("source_visit", pa.array([visit] * len(table)))

        source = ray.data.from_items(
            [
                {HashKeys.uid: 1, "text": "first duplicate"},
                {HashKeys.uid: 2, "text": "first duplicate"},
                {HashKeys.uid: 3, "text": "distinct document"},
            ],
            override_num_blocks=1,
        ).map_batches(stamp, batch_format="pyarrow")
        op = RayBTSMinhashDeduplicatorWithUid(
            tokenization="character",
            window_size=5,
            num_permutations=16,
            num_bands=4,
            num_rows_per_band=4,
            union_find_parallel_num=1,
        )
        try:
            retained = op.run(source).take_all()
            self.assertEqual(
                retained,
                [
                    {"text": "first duplicate", "source_visit": 1},
                    {"text": "distinct document", "source_visit": 1},
                ],
            )
            self.assertEqual(ray.get(visits.total.remote()), 1)
        finally:
            for actor in [visits, *(op.union_find_list or []), *(op.remote_edge_buffers or [])]:
                ray.kill(actor)

    def test_exact_hash_pairs_are_compact_and_collision_free(self):
        key_a = b"a" + b"\x00" * 35
        key_b = b"a" + b"\x00" * 34 + b"\x01"
        pair_dtype = _hash_pair_dtype(len(key_a))
        self.assertEqual(pair_dtype.itemsize, 44)

        union_find = BTSUnionFind(2, 2, 0, [], 20, 10)
        pairs = [
            (key_a, 10),
            (key_b, 7),
            (key_a, -3),
            (key_a, 4),
            (key_b, 6),
            (key_a, 9),
            (key_a, 1),
        ]
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        with patch(f"{module}.HASH_PAIR_BLOCK_BYTES", pair_dtype.itemsize * 2), patch(
            f"{module}.HASH_BOUNDARY_CHUNK_ROWS", 2
        ), patch("builtins.hash", return_value=0):
            union_find.add_key_value_pairs(pairs)
            self.assertEqual(len(union_find.hash_pair_blocks), 3)
            self.assertEqual([len(block) for block in union_find.hash_pair_blocks], [2, 1, 2])
            union_find.flush_key_value_pairs()

        self.assertEqual(union_find.find(10), -3)
        self.assertEqual(union_find.find(1), -3)
        self.assertEqual(union_find.find(7), 6)
        self.assertNotEqual(union_find.find(10), union_find.find(7))
        self.assertEqual(union_find.hash_pair_blocks, [])
        self.assertIsNone(union_find.hash_pair_current)

    def test_hash_pairs_require_fixed_width_byte_keys(self):
        union_find = BTSUnionFind(256, 1, 0, [], 20, 10)
        union_find.add_key_value_pairs([(b"abcd", 1)])

        with self.assertRaisesRegex(ValueError, "key width changed"):
            union_find.add_key_value_pairs([(b"abc", 2)])

        with self.assertRaisesRegex(ValueError, "fixed width"):
            union_find.add_key_value_pairs([(b"abcd", 1), (b"abc", 2)])
        with self.assertRaisesRegex(TypeError, "must be bytes"):
            union_find.add_key_value_pairs([("abcd", 1)])
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            BTSUnionFind(256, 1, 0, [], 20, 10).add_key_value_pairs([(b"", 1)])

    def test_flush_preserves_key_then_uid_order_across_blocks(self):
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        key_a, key_b, key_c = b"a\x00\x00\x00", b"a\x00\x00\x01", b"\xff\x00\x00\x00"
        low_uid = -(1 << 80)
        high_uid = 1 << 80
        pairs = [
            (key_b, high_uid),
            (key_a, 20),
            (key_a, low_uid),
            (key_c, 5),
            (key_b, 4),
            (key_a, 7),
            (key_b, -12),
            (key_b, 4),
            (key_c, 2),
        ]
        union_find = BTSUnionFind(256, 2, 0, [], 20, 10)
        union_find.hash_pair_dtype = _hash_pair_dtype(4, object)
        blocks = [np.asarray(pairs[i : i + 3], dtype=union_find.hash_pair_dtype) for i in range(0, len(pairs), 3)]
        union_find.hash_pair_blocks = blocks[:-1]
        union_find.hash_pair_current = blocks[-1]
        union_find.hash_pair_current_size = len(blocks[-1])
        with (
            patch(f"{module}.HASH_BOUNDARY_CHUNK_ROWS", 2),
            patch(f"{module}._union_uid_run") as union_run,
        ):
            union_find.flush_key_value_pairs()
        self.assertEqual(
            [uids.tolist() for _, uids in (call.args for call in union_run.call_args_list)],
            [[low_uid, 7, 20], [-12, 4, 4, high_uid], [2, 5]],
        )

    def test_hash_pairs_preserve_large_integer_uids(self):
        uids = [-(1 << 63), (1 << 63) - 1, 1 << 63, -(1 << 63) - 1, 1 << 80, -(1 << 80)]
        for uid in uids:
            with self.subTest(uid=uid):
                union_find = BTSUnionFind(256, 1, 0, [], 20, 10)
                union_find.add_key_value_pairs([(b"same", uid), (b"same", 5)])
                self.assertEqual(union_find.hash_pair_dtype.hasobject, not -(1 << 63) <= uid < (1 << 63))
                union_find.flush_key_value_pairs()
                self.assertEqual(union_find.find(uid), min(uid, 5))
                self.assertEqual(union_find.find(5), min(uid, 5))

    def test_hash_pairs_promote_full_and_partial_blocks_losslessly(self):
        key_a = b"a\x00\x00\x00"
        key_b = b"a\x00\x00\x01"
        union_find = BTSUnionFind(None, 1, 0, [], 20, 10)
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        with (
            patch(f"{module}.HASH_PAIR_BLOCK_BYTES", _hash_pair_dtype(4).itemsize * 3),
            patch(f"{module}.HASH_BOUNDARY_CHUNK_ROWS", 2),
            patch("builtins.hash", return_value=0),
        ):
            union_find.add_key_value_pairs([(key_a, 10), (key_b, 7), (key_a, 4), (key_b, 6)])
            self.assertFalse(union_find.hash_pair_blocks[0].dtype.hasobject)
            self.assertEqual(union_find.hash_pair_current_size, 1)
            low_uid = -(1 << 80)
            high_uid = np.uint64((1 << 64) - 1)
            union_find.add_key_value_pairs([(key_a, low_uid), (key_b, high_uid)])
            self.assertFalse(union_find.hash_pair_blocks[0].dtype.hasobject)
            self.assertTrue(union_find.hash_pair_blocks[1].dtype.hasobject)
            union_find.add_key_value_pairs([(key_b, 3)])
            union_find.add_key_value_pairs([(key_b, np.uint64((1 << 64) - 2))])
            self.assertTrue(union_find.hash_pair_current.dtype.hasobject)
            union_find.flush_key_value_pairs()
            union_find.flush_key_value_pairs()

        self.assertEqual({union_find.find(uid) for uid in (10, 4, low_uid)}, {low_uid})
        self.assertEqual({union_find.find(int(uid)) for uid in (7, 6, high_uid, (1 << 64) - 2, 3)}, {3})
        self.assertEqual(union_find.hash_pair_blocks, [])
        self.assertIsNone(union_find.hash_pair_current)

    def test_large_uids_in_hot_keys_and_hierarchical_union(self):
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        key = b"hot\x00"
        low_uid = -(1 << 80)
        high_uid = 1 << 80
        for threshold in (1, 2, 256):
            with (
                self.subTest(threshold=threshold),
                patch(f"{module}.HASH_PAIR_BLOCK_BYTES", _hash_pair_dtype(4).itemsize * (threshold + 2)),
            ):
                union_find = BTSUnionFind(threshold, 1, 0, [], 20, 10)
                union_find.add_key_value_pairs([(key, uid) for uid in range(threshold + 2)])
                self.assertEqual(union_find.hot_key_roots[key], 0)
                union_find.add_key_value_pairs([(key, low_uid), (b"cold", high_uid)])
                union_find.add_key_value_pairs([(key, uid) for uid in range(threshold + 2, 1000)])
                union_find.add_key_value_pairs([(b"cold", 2000), (key, high_uid + 1)])
                union_find.flush_key_value_pairs()

                self.assertEqual(union_find.hot_key_roots[key], low_uid)
                self.assertEqual({union_find.find(uid) for uid in range(1000)}, {low_uid})
                self.assertEqual(union_find.find(high_uid + 1), low_uid)
                self.assertEqual(union_find.find(high_uid), 2000)

    def test_mixed_integer_uids_match_reference_components(self):
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        keys = [index.to_bytes(4, "big") for index in range(12)]
        uids = list(range(-20, 20)) + [-(1 << 80), -(1 << 63) - 1, 1 << 63, 1 << 80]
        for threshold in (None, 1, 2, 256):
            for seed in range(5):
                with self.subTest(threshold=threshold, seed=seed):
                    rng = random.Random(seed)
                    pairs = []
                    for _ in range(300):
                        group = rng.randrange(6)
                        pairs.append((keys[2 * group + rng.randrange(2)], rng.choice(uids[group::6])))
                    roots = {uid: uid for uid in uids}

                    def find(uid):
                        while roots[uid] != uid:
                            uid = roots[uid]
                        return uid

                    first_uids = {}
                    for key, uid in pairs:
                        if key in first_uids:
                            root_a, root_b = find(first_uids[key]), find(uid)
                            roots[max(root_a, root_b)] = min(root_a, root_b)
                        else:
                            first_uids[key] = uid
                    union_find = BTSUnionFind(threshold, 1, 0, [], 20, 10)
                    with (
                        patch(f"{module}.HASH_PAIR_BLOCK_BYTES", _hash_pair_dtype(4).itemsize * 7),
                        patch(f"{module}.HASH_BOUNDARY_CHUNK_ROWS", 3),
                        patch("builtins.hash", return_value=0),
                    ):
                        offset = 0
                        while offset < len(pairs):
                            batch_size = rng.randrange(1, 18)
                            union_find.add_key_value_pairs(pairs[offset : offset + batch_size])
                            offset += batch_size
                        union_find.flush_key_value_pairs()
                    self.assertEqual({uid: union_find.find(uid) for uid in uids}, {uid: find(uid) for uid in uids})

    def test_hot_hash_keys_are_reduced_between_blocks(self):
        key = b"hot" + b"\x00" * 33
        pair_dtype = _hash_pair_dtype(len(key))
        union_find = BTSUnionFind(2, 1, 0, [], 20, 10)
        module = "data_juicer.ops.deduplicator.ray_bts_minhash_deduplicator"
        with patch(f"{module}.HASH_PAIR_BLOCK_BYTES", pair_dtype.itemsize * 4):
            union_find.add_key_value_pairs([(key, uid) for uid in range(4)])
            self.assertEqual(union_find.hot_key_roots[key], 0)
            self.assertEqual([len(block) for block in union_find.hash_pair_blocks], [1])

            union_find.add_key_value_pairs([(key, uid) for uid in range(4, 12)])
            self.assertIsNone(union_find.hash_pair_current)
            union_find.flush_key_value_pairs()

        self.assertEqual(union_find.find(11), 0)

    def test_exact_key_sort_does_not_overflow_find_stack(self):
        for uid_base in (0, 1 << 80, -(1 << 80)):
            with self.subTest(uid_base=uid_base):
                union_find = BTSUnionFind(256, 1, 0, [], 20, 10)
                pairs = []
                for uid in range(3000):
                    key0 = bytes(4) + (3000 - uid // 2).to_bytes(4, "big")
                    key1 = (1).to_bytes(4, "big") + (3000 - (uid + 1) // 2).to_bytes(4, "big")
                    pairs.extend([(key0, uid_base + uid), (key1, uid_base + uid)])

                union_find.add_key_value_pairs(pairs)
                union_find.flush_key_value_pairs()
                union_find.rebalancing()

                self.assertEqual({union_find.find(uid_base + uid) for uid in range(3000)}, {uid_base})


class RayBTSMinhashDeduplicatorTest(DataJuicerTestCaseBase):

    def _run_minhash_dedup(self, dataset: Dataset, target_list, op):
        res_list = self.run_single_op(dataset, op, [op.text_key])
        self.assertEqual(len(res_list), len(target_list))

    @TEST_TAG("ray")
    def test_english_deduplication(self):
        ds_list = [
            {
                'text': 'Today is Sunday and it\'s a happy day!'
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': 'Today is sunday and it\'s really a happy day!'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plant in Sioux Falls, '
                'South Dakota. The plant slaughters 19,500 pigs a day — 5 '
                'percent of U.S. pork. Most of the workers are immigrants '
                'from Ethiopia, Mexico, South Sudan, Honduras, Myanmar, '
                'Somalia, Guatemala, and other poor countries.\n\nInevitably '
                'workers must pass within one foot of hundreds of colleagues '
                'in the hallways, locker rooms, cafeterias, and cutting '
                'lines. The same conditions have spurred Covid-19 outbreaks '
                'at meat plants from Minnesota and Wisconsin to Colorado, '
                'Nebraska, Missouri, Iowa, Pennsylvania, North Carolina, and '
                'Georgia.\n\n801 workers at the Sioux Falls plant have tested '
                'positive, together with 206 people close to them. The '
                'outbreak has killed Agustín Rodríguez Martínez, aged 64, an '
                'employee with two decades of experience originally from El '
                'Salvador, and Craig Allen Franken, 61, who worked for '
                'Smithfield his entire adult life.\n\nThe company knew of its '
                'first infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting '
                'organized.\n\nThe major union in the industry, including at '
                'Smithfield, is the United Food and Commercial Workers union '
                '(UFCW). What union leaders have done is ultimately '
                'troubling.\n\nCan Workers Fight?\n\nLocal AFL-CIO president '
                'Kooper Caraway has publicly said management delayed safety '
                'action as long as possible for profit. But while some '
                'workers were demanding a two-week shutdown, Caraway told '
                'the Argus Leader that was unrealistic because the '
                'government considers the plant essential. He suggested the '
                'union would be happy with minimal safety measures: “Even if '
                '10 people get exposed in a day rather than 11. If you can '
                'implement a program where even one or two less people get '
                'exposed during a shift, that’s one or two less people.” Of '
                'course reducing infections is good, but suggesting workers '
                'would be satisfied if the company allowed 90% of the '
                'contagion to continue is horrifying.\n\nThe response of '
                'UFCW leadership was worse. As the disease was exploding, '
                'they told the Argus Leader, “We applaud [Smithfield’s] '
                'decision to temporarily close the plant [over Easter '
                'weekend] to push for an even safer work environment.” What '
                'does “even safer” mean in this context?\n\nThe union '
                'bureaucracy has taken weak action elsewhere. In '
                'Pennsylvania, the UFCW negotiated $2 hazard pay for two '
                'months with Cargill Meat — the same pandemic premium Amazon '
                'gave workers without a union. In Nebraska, the UFCW '
                'negotiated $4 hazard pay for one month with meat giant '
                'JBS.\n\nThe union has said nothing about forcing companies '
                'to send older workers home with pay, even though a '
                '70-year-old shop steward and a 78-year-old grandfather '
                'working at JBS plants were killed by Covid-19. Smithfield '
                'workers were promised only two weeks of shutdown pay. For '
                'many, this compensation is half their normal paycheck '
                'because they routinely put in 66 hour weeks — overtime that '
                'costs exhaustion and chronic pain.\n\nUnion officials '
                'endeavor to cooperate with the meat companies. An Iowa UFCW '
                'president actually suggested it might be impossible for '
                'plants to move workers a full six feet apart and told the '
                'Des Moines Register, “We can’t stop the plants. If we stop '
                'the plants from running, we stop feeding the country. We '
                'want to do everything we can to make sure the employees are '
                'safe to keep the plant running.”\n\nEvery part of this '
                'explanation directly overlaps with what the Smithfield CEO '
                'said. Unfortunately, it amounts to accepting the company’s '
                'excuses.\n\nThey claim that workers who do hard physical '
                'labor, waking up at 4 a.m. and often working six days a '
                'week for years, would be guilty of taking food away from '
                'the people and hurting America if they dared to fight for '
                'their human needs. But nothing is said about the company '
                'raking in profits and even murdering workers to increase '
                'them.\n\nSmithfield’s parent company W.H. Group, '
                'which slaughters around 30 million pigs per year in plants '
                'in both the United States and China, saw its profits '
                'skyrocket by about one third in 2019 to $1.38 billion. It '
                'is disturbing that UFCW officials do not bring up these '
                'soaring profits in their response to the outbreaks. Reuters '
                'published a report on the corporation’s financial success '
                'in late March. The head of W.H. Group had touted to the '
                'media that it got through the pandemic in China with very '
                'limited impact on production.\n\nIt is true that many '
                'Smithfield workers are reasonably afraid for their jobs and '
                'want to keep working. A 25-year-old employee explained, '
                '“I have a lot of bills. My baby’s coming soon — I have to '
                'work.” At the same time, he was afraid of infecting his '
                'pregnant wife. His spouse, a former employee, '
                'said bitterly, “Smithfield— they don’t care about '
                'employees. They only care about their money.”\n\nWorkers '
                'are pressured in these two painful directions. Nonetheless, '
                'work can mean solidarity. Before Smithfield even checked '
                'temperatures, there was a “sick-out” strike without union '
                'support by 800 to 1,000 workers at a JBS meat factory in '
                'Colorado. Hundreds of workers also called in sick days at a '
                'Nebraska JBS plant.\n\nTrade union leaders won’t even '
                'whisper the word “strike” when thousands of workers are '
                'thinking about it. They are limiting themselves to polite '
                'requests. We need a workers’ movement that asks who '
                'controls the factory, that threatens to disrupt the bosses’ '
                'profits, and that allows workers to use their immense power '
                '— this could change the meat industry and the world. '
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plants in Sioux '
                'Falls, South Dakota. The plant slaughters 19,500 pig a day '
                '— 5 percent of U.S. pork. Most of the workers are '
                'immigrants from Ethiopia, Mexico, South Sudan, Honduras, '
                'Myanmar, Somalia, Guatemala, and other poor '
                'countries.\n\nInevitably workers must pass within one foot '
                'of hundreds of colleagues in the hallways, locker rooms, '
                'cafeterias, and cutting lines. The same conditions have '
                'spurred Covid-19 outbreaks at meat plants from Minnesota '
                'and Wisconsin to Colorado, Nebraska, Missouri, Iowa, '
                'Pennsylvania, North Carolina, and Georgia.\n\n801 workers '
                'at the Sioux Falls plant have tested positive, together '
                'with 206 people close to them. The outbreak has killed '
                'Agustín Rodríguez Martínez, aged 64, an employee with two '
                'decades of experience originally from El Salvador, '
                'and Craig Allen Franken, 61, who worked for Smithfield his '
                'entire adult life.\n\nThe company knew of its first '
                'infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting '
                'organized.\n\nThe major union in the industry, including at '
                'Smithfield, is the United Food and Commercial Workers union '
                '(UFCW). What union leaders have done is ultimately '
                'troubling.\n\nCan Workers Fight?\n\nLocal AFL-CIO president '
                'Kooper Caraway has publicly said management delayed safety '
                'action as long as possible for profit. But while some '
                'workers were demanding a two-week shutdown, Caraway told '
                'the Argus Leader that was unrealistic because the '
                'government considers the plant essential. He suggested the '
                'union would be happy with minimal safety measures: “Even if '
                '10 people get exposed in a day rather than 11. If you can '
                'implement a program where even one or two less people get '
                'exposed during a shift, that’s one or two less people.” Of '
                'course reducing infections is good, but suggesting workers '
                'would be satisfied if the company allowed 90% of the '
                'contagion to continue is horrifying.\n\nThe response of '
                'UFCW leadership was worse. As the disease was exploding, '
                'they told the Argus Leader, “We applaud [Smithfield’s] '
                'decision to temporarily close the plant [over Easter '
                'weekend] to push for an even safer work environment.” What '
                'does “even safer” mean in this context?\n\nThe union '
                'bureaucracy has taken weak action elsewhere. In '
                'Pennsylvania, the UFCW negotiated $2 hazard pay for two '
                'months with Cargill Meat — the same pandemic premium Amazon '
                'gave workers without a union. In Nebraska, the UFCW '
                'negotiated $4 hazard pay for one month with meat giant '
                'JBS.\n\nThe union has said nothing about forcing companies '
                'to send older workers home with pay, even though a '
                '70-year-old shop steward and a 78-year-old grandfather '
                'working at JBS plants were killed by Covid-19. Smithfield '
                'workers were promised only two weeks of shutdown pay. For '
                'many, this compensation is half their normal paycheck '
                'because they routinely put in 66 hour weeks — overtime that '
                'costs exhaustion and chronic pain.\n\nUnion officials '
                'endeavor to cooperate with the meat companies. An Iowa UFCW '
                'president actually suggested it might be impossible for '
                'plants to move workers a full six feet apart and told the '
                'Des Moines Register, “We can’t stop the plants. If we stop '
                'the plants from running, we stop feeding the country. We '
                'want to do everything we can to make sure the employees are '
                'safe to keep the plant running.”\n\nEvery part of this '
                'explanation directly overlaps with what the Smithfield CEO '
                'said. Unfortunately, it amounts to accepting the company’s '
                'excuses.\n\nThey claim that workers who do hard physical '
                'labor, waking up at 4 a.m. and often working six days a '
                'week for years, would be guilty of taking food away from '
                'the people and hurting America if they dared to fight for '
                'their human needs. But nothing is said about the company '
                'raking in profits and even murdering workers to increase '
                'them.\n\nSmithfield’s parent company W.H. Group, '
                'which slaughters around 30 million pigs per year in plants '
                'in both the United States and China, saw its profits '
                'skyrocket by about one third in 2019 to $1.38 billion. It '
                'is disturbing that UFCW officials do not bring up these '
                'soaring profits in their response to the outbreaks. Reuters '
                'published a report on the corporation’s financial success '
                'in late March. The head of W.H. Group had touted to the '
                'media that it got through the pandemic in China with very '
                'limited impact on production.\n\nIt is true that many '
                'Smithfield workers are reasonably afraid for their jobs and '
                'want to keep working. A 25-year-old employee explained, '
                '“I have a lot of bills. My baby’s coming soon — I have to '
                'work.” At the same time, he was afraid of infecting his '
                'pregnant wife. His spouse, a former employee, '
                'said bitterly, “Smithfield— they don’t care about '
                'employees. They only care about their money.”\n\nWorkers '
                'are pressured in these two painful directions. Nonetheless, '
                'work can mean solidarity. Before Smithfield even checked '
                'temperatures, there was a “sick-out” strike without union '
                'support by 800 to 1,000 workers at a JBS meat factory in '
                'Colorado. Hundreds of workers also called in sick days at a '
                'Nebraska JBS plant.\n\nTrade union leaders won’t even '
                'whisper the word “strike” when thousands of workers are '
                'thinking about it. They are limiting themselves to polite '
                'requests. We need a workers’ movement that asks who '
                'controls the factory, that threatens to disrupt the bosses’ '
                'profits, and that allows workers to use their immense power '
                '— this could change the meat industry and the world. '
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plant in Sioux '
                'Falls, South Dakota. The plant slaughters 19,500 pigs a day '
                '— 5 percent of U.S. pork. Most of the workers are '
                'immigrants from Ethiopia, Mexico, South Sudan, Honduras, '
                'Myanmar, Somalia, Guatemala, and other poor '
                'countries.\n\nInevitably workers must pass within one foot '
                'of hundreds of colleagues in the hallways, locker rooms, '
                'cafeterias, and cutting lines. The same conditions have '
                'spurred Covid-19 outbreaks at meat plants from Minnesota '
                'and Wisconsin to Colorado, Nebraska, Missouri, Iowa, '
                'Pennsylvania, North Carolina, and Georgia.\n\n801 workers '
                'at the Sioux Falls plant have tested positive, together '
                'with 206 people close to them. The outbreak has killed '
                'Agustín Rodríguez Martínez, aged 64, an employee with two '
                'decades of experience originally from El Salvador, '
                'and Craig Allen Franken, 61, who worked for Smithfield his '
                'entire adult life.\n\nThe company knew of its first '
                'infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting organized. '
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plants in Sioux '
                'Falls, South Dakota. The plant slaughters 19,500 pig a day '
                '— 5 percent of U.S. pork. Most of the workers are '
                'immigrants from Ethiopia, Mexico, South Sudan, Honduras, '
                'Myanmar, Somalia, Guatemala, and other poor '
                'countries.\n\nInevitably workers must pass within one foot '
                'of hundreds of colleagues in the hallways, locker rooms, '
                'cafeterias, and cutting lines. The same conditions have '
                'spurred Covid-19 outbreaks at meat plants from Minnesota '
                'and Wisconsin to Colorado, Nebraska, Missouri, Iowa, '
                'Pennsylvania, North Carolina, and Georgia.\n\n801 workers '
                'at the Sioux Falls plant have tested positive, together '
                'with 206 people close to them. The outbreak has killed '
                'Agustín Rodríguez Martínez, aged 64, an employee with two '
                'decades of experience originally from El Salvador, '
                'and Craig Allen Franken, 61, who worked for Smithfield his '
                'entire adult life.\n\nThe company knew of its first '
                'infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting organized. '
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [
            {
                'text': 'Today is Sunday and it\'s a happy day!'
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': 'Today is sunday and it\'s really a happy day!'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plant in Sioux '
                'Falls, South Dakota. The plant slaughters 19,500 pigs a day '
                '— 5 percent of U.S. pork. Most of the workers are '
                'immigrants from Ethiopia, Mexico, South Sudan, Honduras, '
                'Myanmar, Somalia, Guatemala, and other poor '
                'countries.\n\nInevitably workers must pass within one foot '
                'of hundreds of colleagues in the hallways, locker rooms, '
                'cafeterias, and cutting lines. The same conditions have '
                'spurred Covid-19 outbreaks at meat plants from Minnesota '
                'and Wisconsin to Colorado, Nebraska, Missouri, Iowa, '
                'Pennsylvania, North Carolina, and Georgia.\n\n801 workers '
                'at the Sioux Falls plant have tested positive, together '
                'with 206 people close to them. The outbreak has killed '
                'Agustín Rodríguez Martínez, aged 64, an employee with two '
                'decades of experience originally from El Salvador, '
                'and Craig Allen Franken, 61, who worked for Smithfield his '
                'entire adult life.\n\nThe company knew of its first '
                'infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting '
                'organized.\n\nThe major union in the industry, including at '
                'Smithfield, is the United Food and Commercial Workers union '
                '(UFCW). What union leaders have done is ultimately '
                'troubling.\n\nCan Workers Fight?\n\nLocal AFL-CIO president '
                'Kooper Caraway has publicly said management delayed safety '
                'action as long as possible for profit. But while some '
                'workers were demanding a two-week shutdown, Caraway told '
                'the Argus Leader that was unrealistic because the '
                'government considers the plant essential. He suggested the '
                'union would be happy with minimal safety measures: “Even if '
                '10 people get exposed in a day rather than 11. If you can '
                'implement a program where even one or two less people get '
                'exposed during a shift, that’s one or two less people.” Of '
                'course reducing infections is good, but suggesting workers '
                'would be satisfied if the company allowed 90% of the '
                'contagion to continue is horrifying.\n\nThe response of '
                'UFCW leadership was worse. As the disease was exploding, '
                'they told the Argus Leader, “We applaud [Smithfield’s] '
                'decision to temporarily close the plant [over Easter '
                'weekend] to push for an even safer work environment.” What '
                'does “even safer” mean in this context?\n\nThe union '
                'bureaucracy has taken weak action elsewhere. In '
                'Pennsylvania, the UFCW negotiated $2 hazard pay for two '
                'months with Cargill Meat — the same pandemic premium Amazon '
                'gave workers without a union. In Nebraska, the UFCW '
                'negotiated $4 hazard pay for one month with meat giant '
                'JBS.\n\nThe union has said nothing about forcing companies '
                'to send older workers home with pay, even though a '
                '70-year-old shop steward and a 78-year-old grandfather '
                'working at JBS plants were killed by Covid-19. Smithfield '
                'workers were promised only two weeks of shutdown pay. For '
                'many, this compensation is half their normal paycheck '
                'because they routinely put in 66 hour weeks — overtime that '
                'costs exhaustion and chronic pain.\n\nUnion officials '
                'endeavor to cooperate with the meat companies. An Iowa UFCW '
                'president actually suggested it might be impossible for '
                'plants to move workers a full six feet apart and told the '
                'Des Moines Register, “We can’t stop the plants. If we stop '
                'the plants from running, we stop feeding the country. We '
                'want to do everything we can to make sure the employees are '
                'safe to keep the plant running.”\n\nEvery part of this '
                'explanation directly overlaps with what the Smithfield CEO '
                'said. Unfortunately, it amounts to accepting the company’s '
                'excuses.\n\nThey claim that workers who do hard physical '
                'labor, waking up at 4 a.m. and often working six days a '
                'week for years, would be guilty of taking food away from '
                'the people and hurting America if they dared to fight for '
                'their human needs. But nothing is said about the company '
                'raking in profits and even murdering workers to increase '
                'them.\n\nSmithfield’s parent company W.H. Group, '
                'which slaughters around 30 million pigs per year in plants '
                'in both the United States and China, saw its profits '
                'skyrocket by about one third in 2019 to $1.38 billion. It '
                'is disturbing that UFCW officials do not bring up these '
                'soaring profits in their response to the outbreaks. Reuters '
                'published a report on the corporation’s financial success '
                'in late March. The head of W.H. Group had touted to the '
                'media that it got through the pandemic in China with very '
                'limited impact on production.\n\nIt is true that many '
                'Smithfield workers are reasonably afraid for their jobs and '
                'want to keep working. A 25-year-old employee explained, '
                '“I have a lot of bills. My baby’s coming soon — I have to '
                'work.” At the same time, he was afraid of infecting his '
                'pregnant wife. His spouse, a former employee, '
                'said bitterly, “Smithfield— they don’t care about '
                'employees. They only care about their money.”\n\nWorkers '
                'are pressured in these two painful directions. Nonetheless, '
                'work can mean solidarity. Before Smithfield even checked '
                'temperatures, there was a “sick-out” strike without union '
                'support by 800 to 1,000 workers at a JBS meat factory in '
                'Colorado. Hundreds of workers also called in sick days at a '
                'Nebraska JBS plant.\n\nTrade union leaders won’t even '
                'whisper the word “strike” when thousands of workers are '
                'thinking about it. They are limiting themselves to polite '
                'requests. We need a workers’ movement that asks who '
                'controls the factory, that threatens to disrupt the bosses’ '
                'profits, and that allows workers to use their immense power '
                '— this could change the meat industry and the world. '
            },
            {
                'text':
                'Smithfield employs 3,700 people at its plant in Sioux '
                'Falls, South Dakota. The plant slaughters 19,500 pigs a day '
                '— 5 percent of U.S. pork. Most of the workers are '
                'immigrants from Ethiopia, Mexico, South Sudan, Honduras, '
                'Myanmar, Somalia, Guatemala, and other poor '
                'countries.\n\nInevitably workers must pass within one foot '
                'of hundreds of colleagues in the hallways, locker rooms, '
                'cafeterias, and cutting lines. The same conditions have '
                'spurred Covid-19 outbreaks at meat plants from Minnesota '
                'and Wisconsin to Colorado, Nebraska, Missouri, Iowa, '
                'Pennsylvania, North Carolina, and Georgia.\n\n801 workers '
                'at the Sioux Falls plant have tested positive, together '
                'with 206 people close to them. The outbreak has killed '
                'Agustín Rodríguez Martínez, aged 64, an employee with two '
                'decades of experience originally from El Salvador, '
                'and Craig Allen Franken, 61, who worked for Smithfield his '
                'entire adult life.\n\nThe company knew of its first '
                'infection on March 24 or earlier. The virus spread '
                'exponentially for several weeks. Ahead of Easter Sunday and '
                'Monday (April 12-13), Smithfield promised to “completely '
                'shutter” to sanitize and put up cardboard and plastic sheet '
                'dividers. This would not end transmission, as potentially '
                'hundreds of staff were already carrying the virus. But even '
                'during this “shutdown,” many cars were seen in the parking '
                'lot. The mayor admits that the company lied, and the local '
                'AFL-CIO alleges the plant ran 60 percent production. On '
                'Easter, with 238 known infections, Smithfield finally '
                'agreed to shut down indefinitely after a request from the '
                'mayor and the governor. Yet the company insisted on waiting '
                'three more days to actually halt production.\n\nSmithfield '
                'denied contributing to the outbreak, saying it took a “very '
                'proactive approach.” Relying on racism, the company blamed '
                'workers for getting themselves sick. A spokesperson said '
                'the outbreak was so severe because of the plant’s “large '
                'immigrant population,” claming “Living circumstances in '
                'certain cultures are different than they are with your '
                'traditional American family.” They slandered the workers as '
                'dirty, ignorant, and untrustworthy with help from governor '
                'Kristi Noem, who claimed, “99 percent of what’s going on '
                'today wasn’t happening inside the facility. It was more at '
                'home, where these employees were going home and spreading '
                'some of the virus” by living too close together.\n\nOne '
                'sick worker, Michael Bul Gayo Gatluak, 22 and originally '
                'from South Sudan, says, “With how we work on the line, '
                'I would say I got sick because of them not taking safety '
                'measures.” His job is “really, really close” to other '
                'workers chopping fresh-killed pigs. “The job is so heavy. '
                'You have to breathe so hard.”\n\nIn early March, '
                'union officials requested masks, overcoats, entrance '
                'checking for fevers, and less crowding in 500-capacity '
                'cafeterias. But Smithfield waited on most safety measures '
                'until early April. Only April 6 did they start checking for '
                'fevers. Instead of protective masks, they gave out beard '
                'nets.\n\nSmithfield concealed infections with a policy of '
                'informing only employees whose work stations were in the '
                'same area as a person who tested positive. The fact that '
                'workers are required to move around was willfully ignored. '
                'One worker who tested positive said, “I clearly would have '
                'gotten it at the factory. This week I have worked on three '
                'different floors. I’ve eaten in two different cafeterias … '
                'I’ve been walking through the whole place.” Employees from '
                'the eighth floor of the plant were quarantined, '
                'but everyone else was told to keep working.\n\nWhat Is '
                'Really Going On?\n\nAverage plant wages are around $16 an '
                'hour. Smithfield never raised them. Instead, they offered '
                '$500 to employees who could go all of April without an '
                'unapproved day off. The company says their “Responsibility '
                'Bonuses” show their “immense gratefulness” to employees '
                '“for their selfless sacrifices.”\n\nMeanwhile, the local '
                'Argus Leader wrote union members wanted essential-worker '
                'hazard pay, which “would be considered hourly compensation '
                'about 1.5 or two times their normal pay.” One worker said, '
                '“I feel like they’re bribing us with [the bonus] to come to '
                'work sick. That’s how you know they don’t care.”\n\nBoth '
                'Sioux Falls workers killed by Covid-19 were in their '
                'sixties. It is unconscionable that they were still working. '
                'All meatpackers over 50 should be on paid leave. Agustín '
                'Rodríguez, 64, had a rough job sawing the legs off dead '
                'pigs. He mopped floors with a fever shortly before he was '
                'hospitalized.\n\nWhen CEO Kenneth Sullivan closed the '
                'plant, he claimed, “We have continued to run our facilities '
                'for one reason: to sustain our nation’s food supply.” This '
                'is an effort to sweep Smithfield’s abuses under the rug, '
                'as if the company were operating for public benefit. This '
                'patriotic propaganda that all Americans are in it together '
                'is like a drug to keep workers from getting organized. '
            },
        ]
        dataset = self.generate_dataset(ds_list)
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        work_dir = os.path.join(cur_dir, 'english_dedup')
        op = RayBTSMinhashDeduplicator(ignore_pattern=r'\p{P}', work_dir=work_dir)
        self._run_minhash_dedup(dataset, tgt_list, op)
        shutil.rmtree(work_dir)

        dataset = self.generate_dataset(ds_list)
        op = RayBTSMinhashCppDeduplicator(ignore_pattern=r'\p{P}',
                                          work_dir=work_dir)
        self._run_minhash_dedup(dataset, tgt_list, op)
        shutil.rmtree(work_dir)

        for i, ds in enumerate(ds_list):
            ds[HashKeys.uid] = i
        dataset = self.generate_dataset(ds_list)
        op = RayBTSMinhashDeduplicatorWithUid(ignore_pattern=r'\p{P}')
        self._run_minhash_dedup(dataset, tgt_list, op)

    @TEST_TAG("ray")
    def test_chinese_deduplication(self):
        ds_list = [
            {
                'text': '你好，请问你是谁'
            },
            {
                'text': '你好，请问你是谁'
            },
            {
                'text': '欢迎来到阿里巴巴通义实验室！'
            },
            {
                'text':
                '第九届会议\n2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1. 国际'
                '海底管理局大会第八届会议请秘书长采取一项临时措施，设立一个自愿信托基金，'
                '以便支付来自发展中国家的法律和技术委员会成员以及来自发展中国家的财务委员'
                '会成员参加委员会会议的费用。\n2. 由于秘书长向会员国发出为该信托基金捐款'
                '的请求，已收到三笔捐款，共计10 500美元。 管理局已为基金设立一个单独的账'
                '户。\n3. 管理局第八届会议还决定，由财务委员会审查资助参加这两个委员会会'
                '议的方式，包括审查是否可能从管理局行政预算中提供经费。\n4. 自愿信托基金'
                '迄今收到的捐款数额很小。 这两个委员会成员虽然由缔约国提名，但他们以个人身'
                '份当选。 因此，必须确保这些机构的成员在任期内能够参加会议并且持续不断地履'
                '行职务。 现已注意到，这两个委员会若干成员因旅费和生活津贴费用方面有困难而'
                '未能出席会议。 来自发展中国家成员参加会议的费用估计数见附件，其中比较了经'
                '济舱和公务舱机票价格以及适用于金斯敦的每日生活津贴费用。 从表中可以看出，'
                '根据不同的人数、机舱等级和会议持续时间，每年平均需要捐款120 000美元至'
                '215 000美元。\n5. 为了指导委员会确定提供经费的方式，对某些国际组织的现'
                '行办法作了一次简要调查。 为支付参加会议的旅费和生活费而设立信托基金最相关'
                '的实例是2000年大会为来自发展中国家的大陆架界限委员会成员设立的自愿信托基'
                '金。 目前这一基金正在运作，但现有资源有限。 联合国制定的程序表明，委员会'
                '成员的政府应在规定时间内尽可能提前提出请求。 这种请求按照先到先核可的办法'
                '处理。 提供的机票将是最直接路线的经济舱机票，每日生活津贴将按照联合国费率'
                '提供。 购买机票的所有安排均由联合国秘书处执行。\n6. 虽然已经设立了临时性'
                '的自愿信托基金，但是，对该基金的捐款数额很小，捐款速度很慢。 因此，除了对'
                '信托基金提供自愿捐款的办法之外，建议委员会还可以考虑采用下列办法：\n(a) '
                '从管理局一般行政经费累计利息中拨出一定数额的经费；\n(b) 每年从上一年预算'
                '未动用部分中拨出规定的数额；\n(c) 从先驱投资者基金利息中拨出规定的数额。'
                '\n7. 委员会还不妨建议由管理局秘书处依照行政规则和程序管理该基金，并向财'
                '务委员会提出一份报告。\n附件\n资助来自发展中国家的法律和技术委员会以及财'
                '务\n委员会成员出席会议的指示性费用（美元）\n成员\n机票\n机场\n费用\n金'
                '斯敦每日生活\n津贴\n转机途中每日生活\n7日\n共计\n14日\n经济舱\n公务舱'
                '\n7天=(8天每日生活\n津贴)\n14天= (15天每日生活津贴)\n商务舱\n法律和技'
                '术委员会\n印度尼西亚\n(纽约)\n黎巴嫩\n巴基斯坦\n阿根廷\n喀麦隆\n墨西哥'
                '\n巴西\n塞内加尔\n莫桑比克\n埃及(纽约)\n大韩民国\n印度\n斐济\n智利\n'
                '中国\n纳米比亚\n小计\n财务委员会\n缅甸\n乌干达\n牙买加\n印度(纽约)\n尼'
                '日利亚\n总计\n注：估计费用表表明每年资助每个机构一次会议需要经费120 000'
                '美元至215 000美元(四舍五入)。'
            },
            {
                'text':
                '第九届会议\n时间：2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1. 国际'
                '海底管理局大会第八届会议请秘书长采取一项临时措施，设立一个自愿信托基金，'
                '以便支付来自发展中国家的法律和技术委员会成员以及来自发展中国家的财务委员'
                '会成员参加委员会会议的费用。\n2. 由于秘书长向会员国发出为该信托基金捐款'
                '的请求，已收到三笔捐款，共计10 500美元。 管理局已为基金设立一个单独的账'
                '户。\n3. 管理局第八届会议还决定，由财务委员会审查资助参加这两个委员会会'
                '议的方式，包括审查是否可能从管理局行政预算中提供经费。\n4. 自愿信托基金'
                '迄今收到的捐款数额很小。 这两个委员会成员虽然由缔约国提名，但他们以个人身'
                '份当选。 因此，必须确保这些机构的成员在任期内能够参加会议并且持续不断地履'
                '行职务。 现已注意到，这两个委员会若干成员因旅费和生活津贴费用方面有困难而'
                '未能出席会议。 来自发展中国家成员参加会议的费用估计数见附件，其中比较了经'
                '济舱和公务舱机票价格以及适用于金斯敦的每日生活津贴费用。 从表中可以看出，'
                '根据不同的人数、机舱等级和会议持续时间，每年平均需要捐款120 000美元至'
                '215 000美元。\n5. 为了指导委员会确定提供经费的方式，对某些国际组织的现'
                '行办法作了一次简要调查。 为支付参加会议的旅费和生活费而设立信托基金最相关'
                '的实例是2000年大会为来自发展中国家的大陆架界限委员会成员设立的自愿信托基'
                '金。 目前这一基金正在运作，但现有资源有限。 联合国制定的程序表明，委员会'
                '成员的政府应在规定时间内尽可能提前提出请求。 这种请求按照先到先核可的办法'
                '处理。 提供的机票将是最直接路线的经济舱机票，每日生活津贴将按照联合国费率'
                '提供。 购买机票的所有安排均由联合国秘书处执行。\n6. 虽然已经设立了临时性'
                '的自愿信托基金，但是，对该基金的捐款数额很小，捐款速度很慢。 因此，除了对'
                '信托基金提供自愿捐款的办法之外，建议委员会还可以考虑采用下列办法：\n(a) '
                '从管理局一般行政经费累计利息中拨出一定数额的经费；\n(b) 每年从上一年预算'
                '未动用部分中拨出规定的数额；\n(c) 从先驱投资者基金利息中拨出规定的数额。'
                '\n7. 委员会还不妨建议由管理局秘书处依照行政规则和程序管理该基金，并向财'
                '务委员会提出一份报告。\n附件\n资助来自发展中国家的法律和技术委员会以及财'
                '务\n委员会成员出席会议的指示性费用（美元）\n成员\n机票\n机场\n费用\n金'
                '斯敦每日生活\n津贴\n转机途中每日生活\n7日\n共计\n14日\n经济舱\n公务舱'
                '\n7天=(8天每日生活\n津贴)\n14天= (15天每日生活津贴)\n商务舱\n法律和技'
                '术委员会\n印度尼西亚\n(纽约)\n黎巴嫩\n巴基斯坦\n阿根廷\n喀麦隆\n墨西哥'
                '\n巴西\n塞内加尔\n莫桑比克\n埃及(纽约)\n大韩民国\n印度\n斐济\n智利\n'
                '中国\n纳米比亚\n小计\n财务委员会\n缅甸\n乌干达\n牙买加\n印度(纽约)\n尼'
                '日利亚\n总计\n注：估计费用表表明每年资助每个机构一次会议需要经费120 000'
                '美元至215 000美元(四舍五入)。'
            },
        ]
        tgt_list = [
            {
                'text': '你好，请问你是谁'
            },
            {
                'text': '欢迎来到阿里巴巴通义实验室！'
            },
            {
                'text':
                '第九届会议\n2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1. 国际'
                '海底管理局大会第八届会议请秘书长采取一项临时措施，设立一个自愿信托基金，'
                '以便支付来自发展中国家的法律和技术委员会成员以及来自发展中国家的财务委员'
                '会成员参加委员会会议的费用。\n2. 由于秘书长向会员国发出为该信托基金捐款'
                '的请求，已收到三笔捐款，共计10 500美元。 管理局已为基金设立一个单独的账'
                '户。\n3. 管理局第八届会议还决定，由财务委员会审查资助参加这两个委员会会'
                '议的方式，包括审查是否可能从管理局行政预算中提供经费。\n4. 自愿信托基金'
                '迄今收到的捐款数额很小。 这两个委员会成员虽然由缔约国提名，但他们以个人身'
                '份当选。 因此，必须确保这些机构的成员在任期内能够参加会议并且持续不断地履'
                '行职务。 现已注意到，这两个委员会若干成员因旅费和生活津贴费用方面有困难而'
                '未能出席会议。 来自发展中国家成员参加会议的费用估计数见附件，其中比较了经'
                '济舱和公务舱机票价格以及适用于金斯敦的每日生活津贴费用。 从表中可以看出，'
                '根据不同的人数、机舱等级和会议持续时间，每年平均需要捐款120 000美元至'
                '215 000美元。\n5. 为了指导委员会确定提供经费的方式，对某些国际组织的现'
                '行办法作了一次简要调查。 为支付参加会议的旅费和生活费而设立信托基金最相关'
                '的实例是2000年大会为来自发展中国家的大陆架界限委员会成员设立的自愿信托基'
                '金。 目前这一基金正在运作，但现有资源有限。 联合国制定的程序表明，委员会'
                '成员的政府应在规定时间内尽可能提前提出请求。 这种请求按照先到先核可的办法'
                '处理。 提供的机票将是最直接路线的经济舱机票，每日生活津贴将按照联合国费率'
                '提供。 购买机票的所有安排均由联合国秘书处执行。\n6. 虽然已经设立了临时性'
                '的自愿信托基金，但是，对该基金的捐款数额很小，捐款速度很慢。 因此，除了对'
                '信托基金提供自愿捐款的办法之外，建议委员会还可以考虑采用下列办法：\n(a) '
                '从管理局一般行政经费累计利息中拨出一定数额的经费；\n(b) 每年从上一年预算'
                '未动用部分中拨出规定的数额；\n(c) 从先驱投资者基金利息中拨出规定的数额。'
                '\n7. 委员会还不妨建议由管理局秘书处依照行政规则和程序管理该基金，并向财'
                '务委员会提出一份报告。\n附件\n资助来自发展中国家的法律和技术委员会以及财'
                '务\n委员会成员出席会议的指示性费用（美元）\n成员\n机票\n机场\n费用\n金'
                '斯敦每日生活\n津贴\n转机途中每日生活\n7日\n共计\n14日\n经济舱\n公务舱'
                '\n7天=(8天每日生活\n津贴)\n14天= (15天每日生活津贴)\n商务舱\n法律和技'
                '术委员会\n印度尼西亚\n(纽约)\n黎巴嫩\n巴基斯坦\n阿根廷\n喀麦隆\n墨西哥'
                '\n巴西\n塞内加尔\n莫桑比克\n埃及(纽约)\n大韩民国\n印度\n斐济\n智利\n'
                '中国\n纳米比亚\n小计\n财务委员会\n缅甸\n乌干达\n牙买加\n印度(纽约)\n尼'
                '日利亚\n总计\n注：估计费用表表明每年资助每个机构一次会议需要经费120 000'
                '美元至215 000美元(四舍五入)。'
            },
        ]
        dataset = self.generate_dataset(ds_list)
        cur_dir = os.path.dirname(os.path.abspath(__file__))
        work_dir = os.path.join(cur_dir, 'chinese_dedup')
        op = RayBTSMinhashDeduplicator(tokenization='character',
                                       ignore_pattern=r'\p{P}',
                                       work_dir=work_dir)
        self._run_minhash_dedup(dataset, tgt_list, op)
        shutil.rmtree(work_dir)

        dataset = self.generate_dataset(ds_list)
        op = RayBTSMinhashCppDeduplicator(tokenization='character',
                                          ignore_pattern=r'\p{P}',
                                          work_dir=work_dir)
        self._run_minhash_dedup(dataset, tgt_list, op)
        shutil.rmtree(work_dir)

        for i, ds in enumerate(ds_list):
            ds[HashKeys.uid] = i
        dataset = self.generate_dataset(ds_list)
        op = RayBTSMinhashDeduplicatorWithUid(tokenization='character',
                                              ignore_pattern=r'\p{P}')
        self._run_minhash_dedup(dataset, tgt_list, op)


class RayBTSMinhashBandParamTest(unittest.TestCase):

    def test_bands_exceeding_permutations_rejected(self):
        # 30 bands x 10 rows needs 300 permutations. The check runs before
        # the op touches the Ray cluster, so no cluster is needed here.
        for op_cls in (RayBTSMinhashDeduplicator, RayBTSMinhashCppDeduplicator):
            with self.subTest(op=op_cls.__name__):
                with self.assertRaises(ValueError):
                    op_cls(num_permutations=256, num_bands=30, num_rows_per_band=10)


if __name__ == '__main__':
    unittest.main()
