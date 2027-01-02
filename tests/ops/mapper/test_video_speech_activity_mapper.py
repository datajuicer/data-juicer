import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoSpeechActivityMapper


class VideoSpeechActivityMapperTest(unittest.TestCase):
    def example(self):
        return {
            "videos": ["a.mp4", "b.mp4", "c.mp4"],
            "video_durations_ms": [100, 50, 0],
            "speech_segments": [
                {"video_index": 0, "start_ms": 30, "end_ms": 70},
                {"video_index": 0, "start_ms": 10, "end_ms": 40},
                {"video_index": 0, "start_ms": 70, "end_ms": 80},
            ],
        }

    def test_expected_output(self):
        output = VideoSpeechActivityMapper().process_single(self.example())["speech_activity"]
        self.assertEqual(output[0]["speech"], [{"start_ms": 10, "end_ms": 80}])
        self.assertEqual(output[0]["unannotated"], [{"start_ms": 0, "end_ms": 10}, {"start_ms": 80, "end_ms": 100}])
        self.assertAlmostEqual(output[0]["coverage"], 0.7)
        self.assertEqual(output[1]["unannotated"], [{"start_ms": 0, "end_ms": 50}])
        self.assertIsNone(output[2]["coverage"])

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"video_speech_activity_mapper": {}}])
        rows = [{"videos": [], "video_durations_ms": [], "speech_segments": []}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["speech_activity"], op.process_single(copy.deepcopy(rows[1]))["speech_activity"])

    def test_invalid_annotation(self):
        row = self.example()
        row["speech_segments"][0]["end_ms"] = 101
        with self.assertRaises(ValueError):
            VideoSpeechActivityMapper().process_single(row)
        row = self.example()
        row["video_durations_ms"] = []
        with self.assertRaises(ValueError):
            VideoSpeechActivityMapper().process_single(row)
