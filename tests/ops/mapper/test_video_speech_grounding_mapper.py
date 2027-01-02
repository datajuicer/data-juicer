import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import VideoSpeechGroundingMapper


def interval(video, start, end, text=None):
    result = {"video_index": video, "start_ms": start, "end_ms": end}
    if text is not None:
        result["text"] = text
    return result


class VideoSpeechGroundingMapperTest(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "videos": ["first.mp4", "second.mp4"],
            "speech_segments": [
                interval(0, 40, 60, "spans a cut"),
                interval(0, 100, 120, "touches a boundary"),
                interval(1, 10, 20, "other video"),
                interval(0, 10, 20, " "),
            ],
            "visual_intervals": [interval(0, 50, 100), interval(0, 0, 50), interval(1, 0, 30)],
        }

    def test_regression_decimal_overlap_threshold(self):
        mapper = VideoSpeechGroundingMapper(min_speech_overlap=0.5)
        for end, expected in [(0.29999, 0), (0.3, 1), (0.30001, 1)]:
            sample = {
                "videos": ["clip.mp4"],
                "speech_segments": [interval(0, 0.1, 0.5, "hello")],
                "visual_intervals": [interval(0, 0.1, end)],
            }
            result = mapper.process_single(sample)["speech_grounding"]
            self.assertEqual(result["retained_segment_count"], expected)

    def test_exact_intersections_without_cross_video_matches(self):
        result = VideoSpeechGroundingMapper(min_speech_overlap=0.5).process_single(self.sample)["speech_grounding"]
        matches = result["matches"]
        self.assertEqual(
            [(m["video_index"], m["speech_index"], m["visual_index"]) for m in matches],
            [(0, 0, 1), (0, 0, 0), (1, 2, 2)],
        )
        self.assertEqual([(m["start_ms"], m["end_ms"]) for m in matches], [(40, 50), (50, 60), (10, 20)])
        self.assertEqual([match["speech_overlap_ratio"] for match in matches], [0.5, 0.5, 1.0])
        self.assertEqual(result["valid_segment_count"], 3)
        self.assertEqual(result["retained_segment_count"], 2)
        self.assertAlmostEqual(result["retention_rate"], 2 / 3)
        self.assertAlmostEqual(result["mean_best_overlap_ratio"], 0.5)

    def test_default_requires_whole_utterance_and_invalid_intervals_raise(self):
        op = VideoSpeechGroundingMapper()
        self.assertEqual(
            [m["speech_index"] for m in op.process_single(self.sample)["speech_grounding"]["matches"]], [2]
        )
        self.sample["visual_intervals"].append(interval(0, 5, 10))
        with self.assertRaisesRegex(ValueError, "Visual intervals overlap"):
            op.process_single(self.sample)
        self.sample["visual_intervals"].pop()
        self.sample["speech_segments"].append(interval(4, 0, 10, "bad video"))
        with self.assertRaisesRegex(ValueError, "invalid video_index"):
            op.process_single(self.sample)

    def test_registry_and_arrow_batches_preserve_empty_output_schema(self):
        [op] = load_ops([{"video_speech_grounding_mapper": {"num_proc": 2}}])
        empty = {"videos": [], "speech_segments": [], "visual_intervals": []}
        dataset = NestedDataset.from_list([empty, self.sample])
        expected = op.run(dataset).to_list()
        self.assertEqual(expected[0]["speech_grounding"]["matches"], [])
        self.assertIsNone(expected[0]["speech_grounding"]["retention_rate"])
        self.assertEqual(len(expected[1]["speech_grounding"]["matches"]), 1)
        table = dataset.data.table
        self.assertEqual(pa.concat_tables([op(table.slice(0, 1)), op(table.slice(1, 1))]).to_pylist(), expected)

    def test_zero_threshold_still_requires_positive_intersection(self):
        sample = {
            "videos": ["clip.mp4"],
            "speech_segments": [interval(0, 10, 20, "adjacent")],
            "visual_intervals": [interval(0, 0, 10), interval(0, 20, 30)],
        }
        result = VideoSpeechGroundingMapper(min_speech_overlap=0).process_single(sample)["speech_grounding"]
        self.assertEqual(result["matches"], [])
        self.assertEqual(result["retention_rate"], 0.0)
        self.assertEqual(result["mean_best_overlap_ratio"], 0.0)
