import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import RobotActionChunkMapper


class RobotActionChunkMapperTest(unittest.TestCase):
    def example(self):
        return {
            "steps": [{"action": [0]}, {"action": [1]}, {"action": [2]}],
            "valid_segments": [{"start_index": 0, "end_index": 2}, {"start_index": 2, "end_index": 3}],
        }

    def test_registered_mapper_and_sparse_batches(self):
        [op] = load_ops([{"robot_action_chunk_mapper": {}}])
        rows = [{"steps": [], "valid_segments": []}, self.example()]
        dataset = NestedDataset.from_list(copy.deepcopy(rows))
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(2)]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["action_chunks"], op.process_single(rows[1])["action_chunks"])

    def test_output_collision(self):
        with self.assertRaises(ValueError):
            RobotActionChunkMapper(output_field="steps")

    def test_padding_and_missing_actions(self):
        row = self.example()
        chunks = RobotActionChunkMapper(stride=2).process_single(row)["action_chunks"]
        self.assertEqual([c["action_indices"] for c in chunks], [[0, 1, None], [2, None, None]])
        row["steps"][1]["action"] = None
        self.assertEqual(
            RobotActionChunkMapper().process_single(row)["action_chunks"][0]["action_mask"], [True, False, False]
        )

    def test_invalid_segments(self):
        for bounds in [(-1, 2), (0, 4), (2, 2), (1, 3)]:
            row = self.example()
            row["valid_segments"][1] = dict(zip(["start_index", "end_index"], bounds))
            with self.assertRaises(ValueError):
                RobotActionChunkMapper().process_single(row)
        with self.assertRaises(ValueError):
            RobotActionChunkMapper(stride=0)

    def test_segment_mapper_gap(self):
        from data_juicer.ops.mapper import RobotValidSegmentMapper

        steps = [{"timestamp_ms": t, "state": {"valid": True}, "action": t, "cameras": []} for t in (0, 1, 3000, 3001)]
        row = RobotValidSegmentMapper().process_single({"steps": steps})
        chunks = RobotActionChunkMapper().process_single(row)["action_chunks"]
        self.assertEqual(chunks[1]["action_indices"], [1, None, None])
        self.assertEqual(chunks[2]["action_indices"], [2, 3, None])
