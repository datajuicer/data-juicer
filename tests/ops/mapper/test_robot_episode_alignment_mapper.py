import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import RobotEpisodeAlignmentMapper


class RobotEpisodeAlignmentMapperTest(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "episode": {
                "actions": [
                    {"timestamp_ms": 100, "action": [0.1]},
                    {"timestamp_ms": 120, "action": [0.2]},
                    {"timestamp_ms": 140, "action": [0.3]},
                ],
                "states": [
                    {"timestamp_ms": 110, "state": [1.1]},
                    {"timestamp_ms": 95, "state": [1.0]},
                ],
                "cameras": [
                    {
                        "name": "wrist",
                        "frames": [
                            {"timestamp_ms": 141, "frame_index": 9},
                            {"timestamp_ms": 90, "frame_index": 3},
                            {"timestamp_ms": 90, "frame_index": 4},
                            {"timestamp_ms": 101, "frame_index": 7},
                        ],
                    },
                    {
                        "name": "front",
                        "frames": [
                            {"timestamp_ms": 100, "frame_index": 0},
                            {"timestamp_ms": 115, "frame_index": 2},
                        ],
                    },
                ],
            },
        }

    def test_causal_matching_and_inclusive_tolerance(self):
        steps = RobotEpisodeAlignmentMapper(max_delay_ms=10)(self.sample)["steps"]

        self.assertEqual([step["timestamp_ms"] for step in steps], [100, 120, 140])
        self.assertEqual([step["action"] for step in steps], [[0.1], [0.2], [0.3]])
        self.assertEqual(steps[0]["state"], {"state": [1.0], "timestamp_ms": 95, "delay_ms": 5, "valid": True})
        self.assertEqual(
            steps[0]["cameras"],
            [
                {"name": "wrist", "frame_index": 4, "timestamp_ms": 90, "delay_ms": 10, "valid": True},
                {"name": "front", "frame_index": 0, "timestamp_ms": 100, "delay_ms": 0, "valid": True},
            ],
        )
        self.assertEqual(steps[1]["state"]["delay_ms"], 10)
        self.assertEqual(steps[1]["cameras"][1]["frame_index"], 2)
        self.assertEqual(
            steps[1]["cameras"][0],
            {"name": "wrist", "frame_index": None, "timestamp_ms": None, "delay_ms": None, "valid": False},
        )
        self.assertEqual(steps[2]["state"], {"state": None, "timestamp_ms": None, "delay_ms": None, "valid": False})
        self.assertEqual([camera["valid"] for camera in steps[2]["cameras"]], [False, False])

    def test_null_observations_break_valid_segments(self):
        from data_juicer.ops.mapper import RobotValidSegmentMapper

        episode = {
            "actions": [{"timestamp_ms": i, "action": [i]} for i in range(6)],
            "states": [{"timestamp_ms": i, "state": None if i == 2 else [i]} for i in range(6)],
            "cameras": [
                {
                    "name": "front",
                    "frames": [{"timestamp_ms": i, "frame_index": None if i == 3 else i} for i in range(6)],
                }
            ],
        }
        aligned = RobotEpisodeAlignmentMapper(max_delay_ms=2)(pa.Table.from_pylist([{"episode": episode}]))
        steps = aligned["steps"][0].as_py()
        self.assertTrue(steps[0]["cameras"][0]["valid"])
        self.assertEqual(steps[0]["cameras"][0]["frame_index"], 0)
        with self.subTest(stream="state"):
            self.assertEqual(
                steps[2]["state"], {"state": None, "timestamp_ms": None, "delay_ms": None, "valid": False}
            )
        with self.subTest(stream="camera"):
            self.assertEqual(
                steps[3]["cameras"][0],
                {"name": "front", "frame_index": None, "timestamp_ms": None, "delay_ms": None, "valid": False},
            )
        segments = RobotValidSegmentMapper()(aligned)["valid_segments"][0].as_py()
        self.assertEqual([(s["start_index"], s["end_index"]) for s in segments], [(0, 2), (4, 6)])

    def test_empty_streams_and_action_order(self):
        episode = self.sample["episode"]
        episode["actions"].reverse()
        episode["states"] = []
        episode["cameras"][0]["frames"] = []
        mapper = RobotEpisodeAlignmentMapper()
        steps = mapper(self.sample)["steps"]

        self.assertEqual([step["timestamp_ms"] for step in steps], [140, 120, 100])
        self.assertTrue(all(not step["state"]["valid"] for step in steps))
        self.assertTrue(all(not step["cameras"][0]["valid"] for step in steps))
        self.assertTrue(all(step["cameras"][1]["valid"] for step in steps))
        episode["actions"] = []
        self.assertEqual(mapper(self.sample)["steps"], [])

    def test_validation(self):
        for tolerance in (-1, float("inf"), float("nan"), True):
            with self.subTest(tolerance=tolerance), self.assertRaisesRegex(ValueError, "max_delay_ms"):
                RobotEpisodeAlignmentMapper(max_delay_ms=tolerance)

        mapper = RobotEpisodeAlignmentMapper()
        self.sample["episode"]["actions"][0]["timestamp_ms"] = float("nan")
        with self.assertRaisesRegex(ValueError, "actions timestamp_ms"):
            mapper.process_single(self.sample)

        self.sample["episode"]["cameras"].append(self.sample["episode"]["cameras"][0])
        with self.assertRaisesRegex(ValueError, "Duplicate camera name"):
            mapper.process_single(self.sample)

    def test_registered_mapper_runs_on_dataset(self):
        [mapper] = load_ops(
            [
                {
                    "robot_episode_alignment_mapper": {
                        "episode_field": "trajectory",
                        "steps_field": "aligned_steps",
                        "max_delay_ms": 0,
                        "num_proc": 1,
                    }
                }
            ]
        )
        trajectory = self.sample["episode"]
        dataset = NestedDataset.from_list([{"trajectory": trajectory}])

        result = mapper.run(dataset)[0]

        self.assertEqual(result["trajectory"], trajectory)
        steps = result["aligned_steps"]
        self.assertFalse(steps[0]["state"]["valid"])
        self.assertFalse(steps[0]["cameras"][0]["valid"])
        self.assertEqual(steps[0]["cameras"][1]["frame_index"], 0)
        self.assertEqual(steps[0]["cameras"][1]["delay_ms"], 0)

    def _samples_with_empty_streams(self):
        empty = {"episode": {"actions": [], "states": [], "cameras": []}}
        missing = deepcopy(self.sample)
        missing["episode"]["states"] = []
        for camera in missing["episode"]["cameras"]:
            camera["frames"] = []
        return [empty, missing, self.sample]

    def test_missing_matches_and_empty_episodes_across_workers(self):
        dataset = NestedDataset.from_list(self._samples_with_empty_streams())
        mapper = RobotEpisodeAlignmentMapper(num_proc=2, max_delay_ms=10)

        result = mapper.run(dataset)

        self.assertEqual(result[0]["steps"], [])
        self.assertIsNone(result[1]["steps"][0]["state"]["state"])
        self.assertIsNone(result[1]["steps"][0]["cameras"][0]["frame_index"])
        self.assertEqual(result[2]["steps"], mapper(deepcopy(self.sample))["steps"])

    def test_arrow_batches_write_compatible_parquet_shards(self):
        rows = self._samples_with_empty_streams()
        table = pa.Table.from_pylist(rows)
        mapper = RobotEpisodeAlignmentMapper(max_delay_ms=10)
        empty_batch = mapper(table.slice(0, 0))
        self.assertEqual(empty_batch.num_rows, 0)

        with TemporaryDirectory() as directory:
            for index in range(table.num_rows):
                batch = mapper(table.slice(index, 1))
                self.assertEqual(batch.schema, empty_batch.schema)
                self.assertEqual(batch.schema.field("episode"), table.schema.field("episode"))
                pq.write_table(batch, Path(directory) / f"{index}.parquet")
            result = pq.read_table(directory).to_pylist()

        self.assertEqual(result, [mapper(row) for row in rows])

    def test_ray_blocks_share_schema_when_stream_types_are_inferred_independently(self):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        rows = self._samples_with_empty_streams()
        blocks = [pa.Table.from_pylist([row]) for row in rows]
        self.assertNotEqual(blocks[0].schema, blocks[-1].schema)
        self.assertNotEqual(blocks[1].schema, blocks[-1].schema)
        if not ray.is_initialized():
            ray.init(
                address="local",
                num_cpus=2,
                include_dashboard=False,
                object_store_memory=256 * 1024**2,
                log_to_driver=False,
            )
            self.addCleanup(ray.shutdown)

        for mode in ("task", "actor"):
            with self.subTest(mode=mode), TemporaryDirectory() as directory:
                dataset = RayDataset(ray.data.from_arrow(blocks), auto_op_parallelism=False)
                mapper = RobotEpisodeAlignmentMapper(num_proc=1, max_delay_ms=10, ray_execution_mode=mode)
                result = dataset.process(mapper).data.materialize()

                schemas = []
                for index, block in enumerate(result.iter_batches(batch_size=None, batch_format="pyarrow")):
                    shard = Path(directory) / f"{index}.parquet"
                    pq.write_table(block, shard)
                    schemas.append(pq.read_schema(shard))
                self.assertEqual(len(schemas), len(rows))
                self.assertTrue(all(schema == schemas[0] for schema in schemas))
                self.assertCountEqual(pq.read_table(directory).to_pylist(), [mapper(row) for row in rows])

    def test_fixed_size_state_vector_can_be_missing_in_parquet_output(self):
        block = pa.Table.from_pylist([self.sample])
        episode_type = block.schema.field("episode").type
        state_record_type = pa.struct([("timestamp_ms", pa.int64()), ("state", pa.list_(pa.float32(), list_size=1))])
        episode_type = pa.struct(
            [
                field.with_type(pa.list_(state_record_type)) if field.name == "states" else field
                for field in episode_type
            ]
        )
        block = pa.Table.from_pylist([self.sample], schema=pa.schema([("episode", episode_type)]))

        result = RobotEpisodeAlignmentMapper(max_delay_ms=10)(block)

        with TemporaryDirectory() as directory:
            shard = Path(directory) / "aligned.parquet"
            pq.write_table(result, shard)
            restored = pq.read_table(shard)

        state_type = restored.schema.field("steps").type.value_type.field("state").type.field("state").type
        self.assertEqual(state_type, pa.list_(pa.float32()))
        self.assertEqual(restored["episode"].to_pylist(), block["episode"].to_pylist())
        steps = restored["steps"][0].as_py()
        self.assertEqual(steps[0]["state"]["state"], [1.0])
        self.assertIsNone(steps[-1]["state"]["state"])
        self.assertFalse(steps[-1]["state"]["valid"])


if __name__ == "__main__":
    unittest.main()
