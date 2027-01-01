import unittest
from unittest.mock import Mock, call

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
    DocumentMinhashDeduplicatorWithUid,
)
from data_juicer.utils.constant import HashKeys

ORIGINAL = " ".join(f"a{i}" for i in range(20))
# Shares 8 of 32 distinct words with ORIGINAL, a Jaccard similarity of 0.25.
DIFFERENT = " ".join([f"a{i}" for i in range(8)] + [f"b{i}" for i in range(12)])
# Shares 19 of 21 distinct words with ORIGINAL, a Jaccard similarity of 0.90.
NEAR_DUPLICATE = " ".join([f"a{i}" for i in range(19)] + ["c0"])

# One row per band makes a collision between the first two texts certain.
SINGLE_ROW_BANDS = dict(window_size=1, num_permutations=64, num_bands=64, num_rows_per_band=1)


def signature(*values):
    return np.array(values, dtype=np.uint64)


def bands(values, rows_per_band):
    data = values.byteswap().tobytes()
    width = rows_per_band * values.itemsize
    return [data[start : start + width] for start in range(0, len(data), width)]


def estimated_similarity(first, second):
    first = np.frombuffer(b"".join(first), dtype=np.uint64)
    second = np.frombuffer(b"".join(second), dtype=np.uint64)
    return np.count_nonzero(first == second) / first.size


class MinhashFalsePositiveCheckTest(unittest.TestCase):

    def run_op(self, op, rows, show_num=0):
        dataset = Dataset.from_list(rows).map(op.compute_hash)
        result, pairs = op.process(dataset, show_num=show_num)
        return result.to_list(), pairs

    def test_band_collision_below_threshold_is_kept(self):
        rows = [{"text": ORIGINAL}, {"text": DIFFERENT}, {"text": NEAR_DUPLICATE}]
        op = DocumentMinhashDeduplicator(**SINGLE_ROW_BANDS)
        hashed = [op.compute_hash(dict(row))[HashKeys.minhash] for row in rows]
        self.assertTrue(set(hashed[0]) & set(hashed[1]))
        self.assertLess(estimated_similarity(hashed[0], hashed[1]), 0.7)
        self.assertGreaterEqual(estimated_similarity(hashed[0], hashed[2]), 0.7)

        result, _ = self.run_op(op, rows)
        self.assertEqual(result, [{"text": ORIGINAL}])

        op = DocumentMinhashDeduplicator(check_false_positive=True, **SINGLE_ROW_BANDS)
        result, pairs = self.run_op(op, rows, show_num=5)
        self.assertEqual(result, [{"text": ORIGINAL}, {"text": DIFFERENT}])
        self.assertEqual(pairs, {0: [{"text": ORIGINAL}, {"text": NEAR_DUPLICATE}]})

    def test_uid_variant_merges_only_verified_candidates(self):
        rows = [
            {"text": ORIGINAL, HashKeys.uid: 30},
            {"text": DIFFERENT, HashKeys.uid: 20},
            {"text": NEAR_DUPLICATE, HashKeys.uid: 10},
        ]
        op = DocumentMinhashDeduplicatorWithUid(**SINGLE_ROW_BANDS)
        result, _ = self.run_op(op, rows)
        self.assertEqual(result, [rows[2]])

        op = DocumentMinhashDeduplicatorWithUid(check_false_positive=True, **SINGLE_ROW_BANDS)
        result, pairs = self.run_op(op, rows, show_num=5)
        self.assertEqual(result, [rows[1], rows[2]])
        self.assertEqual(pairs, {2: [rows[2], rows[0]]})

    def test_every_passing_candidate_matches_unchecked_result(self):
        texts = [ORIGINAL, DIFFERENT, NEAR_DUPLICATE, ORIGINAL, "x y z", DIFFERENT, "x y z w", ""]
        rows = [{"text": text, "id": i} for i, text in enumerate(texts)]
        for show_num in (0, 1, 10):
            with self.subTest(show_num=show_num):
                expected = self.run_op(DocumentMinhashDeduplicator(**SINGLE_ROW_BANDS), rows, show_num)
                op = DocumentMinhashDeduplicator(check_false_positive=True, jaccard_threshold=0, **SINGLE_ROW_BANDS)
                self.assertEqual(self.run_op(op, rows, show_num), expected)

    def test_candidate_is_compared_with_unmatched_bucket_members(self):
        # All rows share the first band. Row 1 matches 2 of 4 values of row 0,
        # so it stays separate; row 2 matches 3 of 4 values of row 1.
        signatures = [signature(1, 1, 10, 11), signature(1, 1, 20, 21), signature(1, 1, 20, 22)]
        rows = [{"id": i, HashKeys.minhash: bands(values, 2)} for i, values in enumerate(signatures)]
        options = dict(num_permutations=4, num_bands=2, num_rows_per_band=2)

        result, _ = DocumentMinhashDeduplicator(**options).process(Dataset.from_list(rows))
        self.assertEqual(result.to_list(), [{"id": 0}])

        op = DocumentMinhashDeduplicator(check_false_positive=True, **options)
        result, pairs = op.process(Dataset.from_list(rows), show_num=5)
        self.assertEqual(result.to_list(), [{"id": 0}, {"id": 1}])
        self.assertEqual(pairs, {1: [{"id": 1}, {"id": 2}]})

    def test_large_bucket_preserves_order_threshold_and_partial_block(self):
        op = DocumentMinhashDeduplicator(
            window_size=1,
            num_permutations=4,
            num_bands=4,
            num_rows_per_band=1,
            check_false_positive=True,
            jaccard_threshold=0.75,
        )
        op._reset_hash_tables()
        query = bands(signature(1, 2, 3, 4), 1)
        # Even keys meet the threshold exactly. Multiple bands point to
        # the same candidates, including the final incomplete block.
        bucket = [b"".join(bands(signature(1, 2, 3 + i % 2, i + 10), 1)) for i in range(515)]
        signatures = {raw: i for i, raw in enumerate(bucket)}
        for index in (0, 1):
            op.hash_tables[index][query[index]] = bucket.copy()
        unions = Mock()
        op._union_verified_candidates([query, query], [515, 516], signatures, unions)
        self.assertEqual(
            unions.union.call_args_list,
            [call(515, i) for i in range(0, 515, 2)] + [call(516, 515)],
        )

    def test_matching_signature_can_bridge_two_groups(self):
        # Each endpoint matches three of the bridge's four permutations,
        # but only two of the other endpoint's permutations.
        ends = [signature(1, 1, 2, 3), signature(1, 1, 4, 5)]
        bridge = signature(1, 1, 2, 5)
        for order in ([*ends, bridge], [ends[0], bridge, ends[1]]):
            with self.subTest(order=order):
                rows = [{"id": i, HashKeys.minhash: bands(v, 2)} for i, v in enumerate(order)]
                op = DocumentMinhashDeduplicator(
                    check_false_positive=True, num_permutations=4, num_bands=2, num_rows_per_band=2
                )
                result, _ = op.process(Dataset.from_list(rows))
                self.assertEqual(result.to_list(), [{"id": 0}])

    def test_repeated_process_resets_candidate_buckets(self):
        rows = [{"text": ORIGINAL}, {"text": DIFFERENT}, {"text": NEAR_DUPLICATE}]
        op = DocumentMinhashDeduplicator(check_false_positive=True, **SINGLE_ROW_BANDS)
        dataset = Dataset.from_list(rows).map(op.compute_hash)
        first, _ = op.process(dataset)
        second, _ = op.process(dataset)
        self.assertEqual(first.to_list(), second.to_list())


if __name__ == "__main__":
    unittest.main()
