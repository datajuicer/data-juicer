"""Clustering tests independent of the optional native SimHash extension."""

import importlib.util
import random
import unittest
from collections import defaultdict
from unittest.mock import patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.deduplicator import document_simhash_deduplicator as module
from data_juicer.utils.constant import HashKeys


def graph_oracle(rows, edges, show_num):
    graph = defaultdict(set)
    for x, y in edges:
        graph[x].add(y)
        graph[y].add(x)
    remaining = set(int(row[HashKeys.simhash]) for row in rows)
    components = {}
    traces = {}
    cluster = 0
    while remaining:
        value = remaining.pop()
        if value not in graph or value in components:
            continue
        pending = [value]
        components[value] = cluster
        while pending:
            for neighbor in graph[pending.pop()]:
                if neighbor not in components:
                    components[neighbor] = cluster
                    pending.append(neighbor)
        if len(traces) < show_num:
            traces[cluster] = []
        cluster += 1
    seen = set()
    kept = []
    exact = {}
    for row in rows:
        value = int(row[HashKeys.simhash])
        key = ("cluster", components[value]) if value in components else ("hash", value)
        if key[0] == "cluster" and key[1] in traces and len(traces[key[1]]) < 2:
            traces[key[1]].append(row)
        if key not in seen:
            seen.add(key)
            kept.append(row)
        elif key[0] == "hash" and value not in exact and len(traces) + len(exact) < show_num:
            exact[value] = row
    # exact duplicates outside clusters use the remaining trace budget
    for value, row in exact.items():
        traces[cluster] = [next(r for r in rows if int(r[HashKeys.simhash]) == value), row]
        cluster += 1
    return kept, traces


def hamming_edges(hashes, distance):
    unique = list(dict.fromkeys(hashes))
    return [(x, y) for i, x in enumerate(unique) for y in unique[i + 1 :] if (x ^ y).bit_count() <= distance]


def clustered_hashes(rng, centers, per_center, max_flips):
    hashes = []
    for _ in range(centers):
        center = rng.getrandbits(64)
        for _ in range(per_center):
            value = center
            for bit in rng.sample(range(64), rng.randint(0, max_flips)):
                value ^= 1 << bit
            hashes.append(value)
    return hashes


class SimhashClusteringTest(unittest.TestCase):
    def check_graph(self, hashes, num_blocks=6, hamming_distance=4):
        rows = [{"id": i, "text": f"payload-{i}", HashKeys.simhash: str(h)} for i, h in enumerate(hashes)]
        dataset = Dataset.from_list(rows)
        edges = hamming_edges(hashes, hamming_distance)
        op = module.DocumentSimhashDeduplicator(num_blocks=num_blocks, hamming_distance=hamming_distance)
        for show_num in (0, 1, 3, 100):
            with self.subTest(show_num=show_num):
                result, traces = op.process(dataset, show_num=show_num)
                expected_rows, expected_traces = graph_oracle(rows, edges, show_num)
                self.assertEqual(result.to_list(), expected_rows)
                self.assertEqual(traces, expected_traces)
        self.assertEqual(dataset.to_list(), rows)

    def test_transitive_matches_duplicates_and_isolates(self):
        # 0x0 and 0xFF only match through 0xF; 0xF0F0F0F000000000 and its
        # 3-bit neighbor form a pair; the remaining values are isolated.
        pair = 0xF0F0F0F000000000
        large = 2**64 - 1
        self.check_graph([0xFF, 0x0, 0x5555555555555555, 0xF, 0x0, large, large, pair ^ 0b111, pair])

    def test_hamming_matches(self):
        hashes = [0, 1, 3, 7, 15, 2**63, 2**64 - 1, 1]
        self.check_graph(hashes, hamming_distance=1)

    def test_random_clusters(self):
        rng = random.Random(29)
        for num_blocks, hamming_distance in ((6, 4), (6, 3), (5, 4), (8, 3), (3, 2), (12, 6)):
            hashes = clustered_hashes(rng, 15, 4, hamming_distance + 2)
            rows = rng.choices(hashes, k=30) + hashes
            with self.subTest(num_blocks=num_blocks, hamming_distance=hamming_distance):
                self.check_graph(rows, num_blocks, hamming_distance)

    def test_long_gray_code_path(self):
        # consecutive Gray codes differ in one bit
        self.check_graph([i ^ (i >> 1) for i in range(2000, 0, -1)], num_blocks=2, hamming_distance=1)

    def test_dense_cluster_merges_matches_in_batches(self):
        # A center and all 64 one-bit neighbors are pairwise within 2 bits:
        # 2,080 matches for 65 hashes, merged in batches of at least 65.
        center = 0x0123456789ABCDEF
        hashes = [center] + [center ^ (1 << bit) for bit in range(64)]
        merges = []
        components = module.csgraph.connected_components

        def count_merges(*args, **kwargs):
            merges.append(1)
            return components(*args, **kwargs)

        with patch.object(module, "_MATCH_BATCH_EDGES", 1), patch.object(
            module.csgraph, "connected_components", count_merges
        ):
            parent = module._cluster_simhashes(np.array(hashes, dtype=np.uint64), 6, 2)
        self.assertEqual(parent, {value: min(hashes) for value in hashes})
        self.assertGreater(len(merges), 1)

    def test_small_batches_and_chunks_match_oracle(self):
        # merges and chunk boundaries fall inside the runs of every table
        rng = random.Random(5)
        with patch.object(module, "_MATCH_BATCH_EDGES", 1), patch.object(module, "_MATCH_CHUNK_PAIRS", 3):
            for num_blocks, hamming_distance in ((6, 4), (8, 3), (4, 2)):
                hashes = clustered_hashes(rng, 12, 8, hamming_distance + 2) + clustered_hashes(rng, 1, 60, 2)
                with self.subTest(num_blocks=num_blocks, hamming_distance=hamming_distance):
                    self.check_graph(hashes, num_blocks, hamming_distance)

    def test_byte_popcount_matches_bit_count(self):
        rng = random.Random(3)
        values = [0, 1, 2**63, 2**64 - 1] + [rng.getrandbits(64) for _ in range(200)]
        counts = module._popcount_bytes(np.array(values, dtype=np.uint64))
        self.assertEqual(counts.tolist(), [value.bit_count() for value in values])

    @unittest.skipUnless(importlib.util.find_spec("simhash"), "simhash-pybind is not installed")
    def test_components_match_native_find_all(self):
        rng = random.Random(11)
        for num_blocks, hamming_distance in ((6, 4), (6, 3), (8, 3), (4, 3)):
            hashes = clustered_hashes(rng, 40, 6, hamming_distance + 2)
            values = np.array(hashes, dtype=np.uint64)
            edges = module.simhash.find_all(values, num_blocks, hamming_distance)
            expected = graph_oracle([{HashKeys.simhash: str(h)} for h in hashes], edges, 0)[0]
            with self.subTest(num_blocks=num_blocks, hamming_distance=hamming_distance):
                rows = [{HashKeys.simhash: str(h)} for h in hashes]
                op = module.DocumentSimhashDeduplicator(num_blocks=num_blocks, hamming_distance=hamming_distance)
                result, _ = op.process(Dataset.from_list(rows))
                self.assertEqual(result.to_list(), expected)

    def test_sieve_path_with_small_batches_and_chunks_matches_oracle(self):
        rng = random.Random(17)
        background = [rng.getrandbits(64) for _ in range(300)]
        sparse_clusters = clustered_hashes(rng, 5, 3, 2)
        dense_cluster = clustered_hashes(rng, 1, 50, 2)
        hashes = background + sparse_clusters + dense_cluster + [dense_cluster[0]] * 3
        with (
            patch.object(module, "_SIEVE_MIN_SIZE", 64),
            patch.object(module, "_MATCH_BATCH_EDGES", 1),
            patch.object(module, "_MATCH_CHUNK_PAIRS", 3),
        ):
            for num_blocks, hamming_distance in ((6, 4), (8, 3), (12, 6)):
                with self.subTest(num_blocks=num_blocks, hamming_distance=hamming_distance):
                    self.check_graph(hashes, num_blocks, hamming_distance)

    def test_empty_and_singleton_do_not_query(self):
        for rows in ([], [{"text": "only", HashKeys.simhash: "1"}]):
            dataset = Dataset.from_list(rows)
            with patch.object(module, "simhash", None):
                result, traces = module.DocumentSimhashDeduplicator().process(dataset, show_num=1)
            self.assertEqual(result.to_list(), rows)
            self.assertEqual(traces, {})

    def test_exact_duplicates_without_matches_are_traced(self):
        # Every pair of distinct values differs in 32 bits, so none match.
        a, b, c, d = 0x0F0F0F0F0F0F0F0F, 0x00FF00FF00FF00FF, 0x3333333333333333, 2**64 - 1
        rows = [{"id": i, HashKeys.simhash: str(h)} for i, h in enumerate([a, a, b, a, d, b, c, d])]
        dataset = Dataset.from_list(rows)
        expected = {0: [rows[0], rows[1]], 1: [rows[2], rows[5]], 2: [rows[4], rows[7]]}
        for show_num, count in ((0, 0), (1, 1), (2, 2), (10, 3)):
            with self.subTest(show_num=show_num):
                with patch.object(module, "simhash") as backend:
                    backend.find_all.return_value = set()
                    result, traces = module.DocumentSimhashDeduplicator().process(dataset, show_num=show_num)
                self.assertEqual(result.to_list(), [rows[i] for i in (0, 2, 4, 6)])
                self.assertEqual(traces, dict(list(expected.items())[:count]))

    def test_clusters_keep_priority_over_exact_duplicates(self):
        # Only 1 and 3 are within the default distance of each other.
        far = 0x0F0F0F0F0F0F0F0F
        rows = [{"id": i, HashKeys.simhash: str(h)} for i, h in enumerate([far, far, 1, 3, 1])]
        dataset = Dataset.from_list(rows)
        for show_num, expected in (
            (1, {0: [rows[2], rows[3]]}),
            (2, {0: [rows[2], rows[3]], 1: [rows[0], rows[1]]}),
        ):
            with self.subTest(show_num=show_num):
                with patch.object(module, "simhash") as backend:
                    backend.find_all.return_value = {(1, 3)}
                    result, traces = module.DocumentSimhashDeduplicator().process(dataset, show_num=show_num)
                self.assertEqual(result.to_list(), [rows[0], rows[2]])
                self.assertEqual(traces, expected)
