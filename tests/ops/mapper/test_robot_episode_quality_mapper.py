import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import RobotEpisodeQualityMapper


class RobotEpisodeQualityMapperTest(unittest.TestCase):
    def example(self):
        return {
            "steps": [
                {
                    "state": {"valid": True, "delay_ms": 2},
                    "cameras": [
                        {"name": "front", "valid": True, "delay_ms": 4},
                        {"name": "wrist", "valid": True, "delay_ms": 1},
                    ],
                },
                {"state": {"valid": True, "delay_ms": 3}, "cameras": [{"name": "front", "valid": True, "delay_ms": 9}]},
                {
                    "state": {"valid": False, "delay_ms": None},
                    "cameras": [
                        {"name": "front", "valid": False, "delay_ms": None},
                        {"name": "wrist", "valid": True, "delay_ms": 5},
                    ],
                },
            ]
        }

    def test_expected_output(self):
        output = RobotEpisodeQualityMapper().process_single(self.example())["episode_quality"]
        self.assertEqual(output["step_count"], 3)
        self.assertEqual(output["fully_observed_count"], 1)
        self.assertAlmostEqual(output["fully_observed_ratio"], 1 / 3)
        self.assertEqual(output["state"]["max_delay_ms"], 3)
        self.assertEqual(output["cameras"][0]["max_delay_ms"], 9)
        self.assertAlmostEqual(output["cameras"][1]["coverage"], 2 / 3)

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"robot_episode_quality_mapper": {}}])
        rows = [{"steps": []}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["episode_quality"], op.process_single(copy.deepcopy(rows[1]))["episode_quality"])

    def test_empty_episode_and_duplicate_camera(self):
        op = RobotEpisodeQualityMapper()
        empty = op.process_single({"steps": []})["episode_quality"]
        self.assertIsNone(empty["fully_observed_ratio"])
        self.assertEqual(empty["cameras"], [])
        row = self.example()
        row["steps"][0]["cameras"].append(row["steps"][0]["cameras"][0])
        with self.assertRaises(ValueError):
            op.process_single(row)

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
        result = RobotEpisodeQualityMapper().run(dataset)[0]["episode_quality"]
        self.assertEqual(result["fully_observed_count"], 2)
        self.assertEqual(result["step_count"], 3)
        self.assertAlmostEqual(result["cameras"][0]["coverage"], 2 / 3)
