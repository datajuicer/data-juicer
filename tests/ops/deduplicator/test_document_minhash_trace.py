import unittest

from datasets import Dataset

from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
    DocumentMinhashDeduplicatorWithUid,
)
from data_juicer.utils.constant import HashKeys


def indexed_dataset(dataset_type=NestedDataset):
    groups = [(b"a", 100), (b"b", 30), (b"a", 6), (b"a", 82), (b"b", 9), (b"c", 4)]
    rows = [
        {
            "id": index,
            "text": str(index),
            "meta": {"tags": [{"value": str(index)}]},
            HashKeys.minhash: [band],
            HashKeys.uid: uid,
        }
        for index, (band, uid) in enumerate(groups)
    ]
    return dataset_type.from_list(rows[::-1]).select(list(range(len(rows) - 1, -1, -1)))


class DocumentMinhashTraceTest(unittest.TestCase):
    def test_trace_preserves_group_limits_and_nested_rows(self):
        for dataset_type in (Dataset, NestedDataset):
            with self.subTest(dataset_type=dataset_type):
                dataset = indexed_dataset(dataset_type)
                op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
                output, trace = op.process(dataset, show_num=2)
                self.assertEqual(list(output["id"]), [0, 1, 5])
                self.assertEqual(list(trace), [0, 1])
                self.assertEqual([[row["id"] for row in rows] for rows in trace.values()], [[0, 2, 3], [1, 4]])
                self.assertEqual(trace[0][2]["meta"]["tags"][0]["value"], "3")
                if dataset_type is NestedDataset:
                    self.assertEqual(trace[0][2]["meta.tags.value"], ["3"])
                _, limited = op.process(dataset, show_num=1)
                self.assertEqual([row["id"] for row in limited[0]], [0, 2])
                self.assertEqual(op.process(dataset, show_num=0)[1], {})

    def test_uid_trace_preserves_minimum_uid_and_first_pair(self):
        dataset = indexed_dataset()
        op = DocumentMinhashDeduplicatorWithUid(num_permutations=4, num_bands=1, num_rows_per_band=4)
        output, trace = op.process(dataset, show_num=2)
        self.assertEqual(list(output["id"]), [2, 4, 5])
        self.assertEqual(list(trace), [2, 4])
        self.assertEqual([[row["id"] for row in rows] for rows in trace.values()], [[2, 0], [4, 1]])
        limited_output, limited_trace = op.process(dataset, show_num=1)
        self.assertEqual(list(limited_output["id"]), [2, 4, 5])
        self.assertEqual(list(limited_trace), [2])
        self.assertEqual([row["id"] for row in limited_trace[2]], [2, 0])

    def test_batches_preserve_order_through_large_trace_group(self):
        dataset = Dataset.from_dict(
            {"id": list(range(270)), "text": ["sample"] * 270, HashKeys.minhash: [[b"a"]] * 270}
        )
        op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
        _, trace = op.process(dataset, show_num=2)
        self.assertEqual([row["id"] for row in trace[0]], list(range(270)))

    def test_custom_format_still_reads_scalar_trace_rows(self):
        def transform(batch):
            count = len(next(iter(batch.values())))
            return {**batch, "batch_length": [count] * count}

        dataset = indexed_dataset(Dataset).with_transform(transform)
        op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
        _, trace = op.process(dataset, show_num=2)
        self.assertEqual([row["batch_length"] for rows in trace.values() for row in rows], [1] * 5)
