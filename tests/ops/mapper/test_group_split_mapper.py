import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops


def mapper(**kwargs):
    [op] = load_ops([{"group_split_mapper": {"num_proc": 1, **kwargs}}])
    return op


class GroupSplitMapperTest(unittest.TestCase):
    def test_partition_is_stable_across_shards_order_and_appends(self):
        rows = [{"thread": f"会话-{i % 32}", "text": str(i)} for i in range(96)]
        op = mapper(group_key="thread", validation_ratio=0.25, test_ratio=0.25, seed=17)
        result = op.run(NestedDataset.from_list(rows))
        by_group = {row["thread"]: row["split"] for row in result}
        self.assertEqual(set(by_group.values()), {"train", "validation", "test"})
        self.assertEqual(result.remove_columns("split").to_list(), rows)
        self.assertEqual(list(result["split"]), [by_group[row["thread"]] for row in rows])
        for shard in (rows[::2], rows[1::2][::-1] + [{"thread": "new", "text": "more"}]):
            for row in op.run(NestedDataset.from_list(shard)):
                if row["thread"] in by_group:
                    self.assertEqual(row["split"], by_group[row["thread"]])
        self.assertEqual(op.run(result).to_list(), result.to_list())

    def test_fixed_assignments(self):
        ids = [0, 2**60 + 1, 5, 12345, -100, 120, 9]
        op = mapper(validation_ratio=0.25, test_ratio=0.25, output_key="fold")
        self.assertEqual(
            [op.process_single({"id": i})["fold"] for i in ids],
            ["test", "validation", "test", "validation", "train", "test", "validation"],
        )

    def test_ratios_and_invalid_keys(self):
        from data_juicer.ops.mapper import GroupSplitMapper

        for ratio in [-0.01, float("nan"), 1.1]:
            with self.assertRaises(ValueError):
                GroupSplitMapper(test_ratio=ratio)
        with self.assertRaises(ValueError):
            GroupSplitMapper(test_ratio=0.6, validation_ratio=0.5)
        with self.assertRaises(ValueError):
            GroupSplitMapper(group_key="text", output_key="text")
        op = GroupSplitMapper(validation_ratio=0, test_ratio=1)
        self.assertEqual(op.process_single({"id": 0})["split"], "test")
        for bad in [None, "", "   ", True, {}, 1.2]:
            with self.assertRaises(ValueError):
                op.process_single({"id": bad})
        with self.assertRaises(ValueError):
            op.process_single({})
