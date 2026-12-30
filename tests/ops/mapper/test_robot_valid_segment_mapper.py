import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import RobotValidSegmentMapper


class RobotValidSegmentMapperTest(unittest.TestCase):
    def example(self):
        return {
            "steps": [
                {"timestamp_ms": 0, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
                {"timestamp_ms": 10, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
                {"timestamp_ms": 20, "state": {"valid": True}, "cameras": [{"name": "front", "valid": False}]},
                {"timestamp_ms": 30, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
                {"timestamp_ms": 40, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
                {"timestamp_ms": 2000, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
                {"timestamp_ms": 2010, "state": {"valid": True}, "cameras": [{"name": "front", "valid": True}]},
            ]
        }

    def test_expected_output(self):
        output = RobotValidSegmentMapper().process_single(self.example())["valid_segments"]
        self.assertEqual([(s["start_index"], s["end_index"]) for s in output], [(0, 2), (3, 5), (5, 7)])
        self.assertEqual(output[1]["start_ms"], 30)
        self.assertEqual(output[1]["end_ms"], 40)

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"robot_valid_segment_mapper": {}}])
        rows = [{"steps": []}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["valid_segments"], op.process_single(copy.deepcopy(rows[1]))["valid_segments"])

    def test_non_increasing_times_and_required_camera(self):
        row = self.example()
        row["steps"][1]["timestamp_ms"] = 0
        op = RobotValidSegmentMapper(min_steps=1, required_cameras=[])
        result = op.process_single(row)["valid_segments"]
        self.assertEqual([(s["start_index"], s["end_index"]) for s in result], [(0, 1), (1, 5), (5, 7)])
        self.assertEqual(RobotValidSegmentMapper(required_cameras=["absent"]).process_single(row)["valid_segments"], [])
        with self.assertRaises(ValueError):
            RobotValidSegmentMapper(max_gap_ms=0)

    def test_chained_with_episode_alignment(self):
        from data_juicer.ops.mapper import RobotEpisodeAlignmentMapper

        episode = {
            "actions": [{"timestamp_ms": i, "action": [1.0]} for i in (0, 10, 50)],
            "states": [{"timestamp_ms": i, "state": [2.0]} for i in (0, 10, 50)],
            "cameras": [
                {
                    "name": "front",
                    "frames": [
                        {"timestamp_ms": 0, "frame_index": 0},
                        {"timestamp_ms": 10, "frame_index": 1},
                    ],
                }
            ],
        }
        dataset = RobotEpisodeAlignmentMapper(max_delay_ms=5).run(NestedDataset.from_list([{"episode": episode}]))
        result = RobotValidSegmentMapper().run(dataset)[0]["valid_segments"]
        self.assertEqual([(item["start_index"], item["end_index"]) for item in result], [(0, 2)])
