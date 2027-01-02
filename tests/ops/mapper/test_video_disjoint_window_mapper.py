import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoDisjointWindowMapper


class VideoDisjointWindowMapperTest(unittest.TestCase):
    def example(self):
        return {
            "video_prediction_windows": [
                {"video_index": 0, "history_frames": [{"frame_index": 0}], "future_frames": [{"frame_index": 5}]},
                {"video_index": 0, "history_frames": [{"frame_index": 1}], "future_frames": [{"frame_index": 2}]},
                {"video_index": 0, "history_frames": [{"frame_index": 3}], "future_frames": [{"frame_index": 4}]},
            ]
        }

    def test_registered_mapper_and_sparse_batches(self):
        [op] = load_ops([{"video_disjoint_window_mapper": {"num_proc": 1, "auto_op_parallelism": False}}])
        rows = [{"video_prediction_windows": []}, self.example()]
        dataset = NestedDataset.from_list(copy.deepcopy(rows))
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(2)]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["disjoint_windows"], op.process_single(rows[1])["disjoint_windows"])

    def test_output_collision(self):
        with self.assertRaises(ValueError):
            VideoDisjointWindowMapper(output_field="video_prediction_windows")

    def test_earliest_finish_gap_and_independent_videos(self):
        row = self.example()
        windows = row["video_prediction_windows"]
        windows.append(dict(windows[0], video_index=1))
        windows.append(windows[1])
        for gap, expected in [(0, [1, 2, 3]), (1, [1, 3])]:
            records = VideoDisjointWindowMapper(gap_frames=gap).process_single(row)["disjoint_windows"]
            self.assertEqual([r["window_index"] for r in records], expected)

    def test_invalid_frames(self):
        row = self.example()
        row["video_prediction_windows"][0]["future_frames"][0]["frame_index"] = 0
        with self.assertRaises(ValueError):
            VideoDisjointWindowMapper().process_single(row)

    def test_prediction_mapper_output(self):
        from pathlib import Path

        from data_juicer.ops.mapper.video_prediction_window_mapper import (
            VideoPredictionWindowMapper,
        )

        video = Path(__file__).parents[1] / "data" / "video1.mp4"
        row = VideoPredictionWindowMapper(history_length=2, prediction_length=1, stride=1).process_single(
            {"videos": [str(video)]}
        )
        records = VideoDisjointWindowMapper().process_single(row)["disjoint_windows"]
        self.assertGreater(len(records), 1)
        self.assertEqual([r["window_index"] for r in records], list(range(0, len(row["video_prediction_windows"]), 3)))
