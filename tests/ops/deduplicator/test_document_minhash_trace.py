import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from datasets import Dataset

from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.core.tracer.tracer import Tracer
from data_juicer.ops.common.helper_func import UnionFind
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
    DocumentMinhashDeduplicatorWithUid,
    _iter_trace_rows,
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

    def test_survivor_selection_leaves_singletons_outside_union_find(self):
        dataset = indexed_dataset()
        for cls, collision_rows, kept_ids, first_pair in (
            (DocumentMinhashDeduplicator, {0, 1, 2, 3, 4}, [0, 1, 5], [0, 2]),
            (DocumentMinhashDeduplicatorWithUid, {100, 30, 6, 82, 9}, [2, 4, 5], [2, 0]),
        ):
            op = cls(num_permutations=4, num_bands=1, num_rows_per_band=4)
            for limit in (0, 1):
                with self.subTest(operator=cls.__name__, trace_limit=limit):
                    forest = UnionFind()
                    with patch(f"{cls.__module__}.UnionFind", return_value=forest):
                        retained, trace = op.process(dataset, show_num=limit)
                    self.assertEqual(list(retained["id"]), kept_ids)
                    self.assertEqual(set(forest.parent), collision_rows)
                    self.assertEqual(
                        [[row["id"] for row in rows] for rows in trace.values()], [first_pair] if limit else []
                    )

    def test_batches_preserve_order_through_large_trace_group(self):
        dataset = Dataset.from_dict(
            {"id": list(range(270)), "text": ["sample"] * 270, HashKeys.minhash: [[b"a"]] * 270}
        )
        op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
        _, trace = op.process(dataset, show_num=2)
        self.assertEqual([row["id"] for row in trace[0]], list(range(270)))

    def test_run_streams_the_same_trace_jsonl_and_reads_two_rows_per_group(self):
        group_count = 260
        samples = [
            {
                "id": idx,
                "text": f"文本 {idx}",
                "meta": {"values": [idx, idx + 0.25]},
                HashKeys.minhash: [str(idx % group_count).encode()],
                HashKeys.uid: (1 << 62) - idx,
            }
            for idx in range(group_count * 3)
        ]
        dataset = NestedDataset.from_list(samples[::-1]).select(list(range(len(samples) - 1, -1, -1)))
        for cls in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid):
            with self.subTest(operator=cls.__name__), TemporaryDirectory() as tmp:
                op = cls(num_permutations=4, num_bands=1, num_rows_per_band=4, auto_op_parallelism=False)
                expected, groups = op.process(dataset, show_num=1000)
                old = Tracer(Path(tmp) / "old", show_num=1000)
                old.trace_deduplicator(op._name, groups)
                new = Tracer(Path(tmp) / "new", show_num=1000)
                target = f"duplicate-{op._name}.jsonl"
                with patch(f"{cls.__module__}._iter_trace_rows", wraps=_iter_trace_rows) as reader:
                    actual = op.run(dataset, tracer=new)
                self.assertEqual(actual.to_list(), expected.to_list())
                self.assertEqual((Path(new.work_dir) / target).read_bytes(), (Path(old.work_dir) / target).read_bytes())
                reader.assert_called_once()
                indices = reader.call_args.args[1]
                self.assertEqual(len(indices), group_count)
                self.assertTrue(all(len(group) == 2 for group in indices.values()))

    def test_custom_format_still_reads_scalar_trace_rows(self):
        def transform(batch):
            count = len(next(iter(batch.values())))
            return {**batch, "batch_length": [count] * count}

        dataset = indexed_dataset(Dataset).with_transform(transform)
        op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
        _, trace = op.process(dataset, show_num=2)
        self.assertEqual([row["batch_length"] for rows in trace.values() for row in rows], [1] * 5)

    def test_trace_format_with_no_visible_columns(self):
        for dataset_type in (Dataset, NestedDataset):
            with self.subTest(dataset_type=dataset_type):
                dataset = indexed_dataset(dataset_type).with_format(None, columns=[HashKeys.minhash])
                op = DocumentMinhashDeduplicator(num_permutations=4, num_bands=1, num_rows_per_band=4)
                retained, trace = op.process(dataset, show_num=2)
                self.assertEqual(len(retained), 3)
                self.assertEqual(trace, {0: [{}, {}, {}], 1: [{}, {}]})
