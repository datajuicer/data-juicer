import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoPredictionWindowQualityMapper


class VideoPredictionWindowQualityMapperTest(unittest.TestCase):
    def example(self):
        return {
            "video_prediction_windows": [
                {
                    "video_index": 0,
                    "history_frames": [{"timestamp_seconds": 0}, {"timestamp_seconds": 1}],
                    "future_frames": [{"timestamp_seconds": 3}, {"timestamp_seconds": 4}],
                },
                {
                    "video_index": 1,
                    "history_frames": [{"timestamp_seconds": 0}, {"timestamp_seconds": None}],
                    "future_frames": [{"timestamp_seconds": 4}],
                },
            ]
        }

    def test_expected_output(self):
        output = VideoPredictionWindowQualityMapper().process_single(self.example())["video_window_quality"]
        self.assertTrue(output[0]["valid"])
        self.assertEqual(output[0]["duration_seconds"], 4)
        self.assertEqual(output[0]["prediction_gap_seconds"], 2)
        self.assertAlmostEqual(output[0]["mean_interval_seconds"], 4 / 3)
        self.assertAlmostEqual(output[0]["max_interval_deviation_seconds"], 2 / 3)
        self.assertFalse(output[1]["valid"])
        self.assertEqual(output[1]["missing_timestamp_count"], 1)
        self.assertIsNone(output[1]["duration_seconds"])

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"video_prediction_window_quality_mapper": {}}])
        rows = [{"video_prediction_windows": []}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(
            result[1]["video_window_quality"], op.process_single(copy.deepcopy(rows[1]))["video_window_quality"]
        )

    def test_duplicate_and_backwards_timestamps(self):
        row = self.example()
        row["video_prediction_windows"][0]["future_frames"] = [{"timestamp_seconds": 1}, {"timestamp_seconds": 0}]
        result = VideoPredictionWindowQualityMapper().process_single(row)["video_window_quality"][0]
        self.assertFalse(result["valid"])
        self.assertEqual(result["non_increasing_count"], 2)
        self.assertIsNone(result["mean_interval_seconds"])

    def test_chained_with_video_prediction_window_mapper(self):
        from pathlib import Path
        from data_juicer.ops.mapper import VideoPredictionWindowMapper

        source = str(Path(__file__).resolve().parents[1] / "data" / "video1.mp4")
        dataset = VideoPredictionWindowMapper(history_length=2, prediction_length=2).run(
            NestedDataset.from_list([{"videos": [source]}])
        )
        output = VideoPredictionWindowQualityMapper().run(dataset)[0]["video_window_quality"]
        self.assertGreater(len(output), 0)
        self.assertTrue(output[0]["valid"])
        self.assertGreater(output[0]["prediction_gap_seconds"], 0)
