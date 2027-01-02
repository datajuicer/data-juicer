import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import ActionConditionedVideoWindowMapper


def episode(episode_id, frame_offset, length=6):
    return {
        "id": episode_id,
        "steps": [
            {
                "episode_id": episode_id,
                "timestamp_ms": index * 10,
                "action": {"joint": [frame_offset + index]} if index < length - 1 else None,
                "cameras": [
                    {"name": "front", "frame_index": index, "valid": True},
                    {"name": "wrist", "frame_index": frame_offset + 2 * index, "valid": True},
                ],
            }
            for index in range(length)
        ],
    }


class ActionConditionedVideoWindowMapperTest(unittest.TestCase):
    def test_target_frame_is_the_next_step_for_every_action(self):
        op = ActionConditionedVideoWindowMapper(history_length=2, prediction_length=2, stride=2)
        sample = episode("first", 100)
        output = op.process_single(sample)["action_video_windows"]
        self.assertEqual(output["candidate_count"], 2)
        self.assertEqual(output["emitted_count"], 2)
        self.assertEqual([w["history_frames"][0]["step_index"] for w in output["windows"]], [0, 2])
        for window in output["windows"]:
            for action, frame in zip(window["actions"], window["future_frames"], strict=True):
                self.assertEqual(action["target_step_index"], action["source_step_index"] + 1)
                self.assertEqual(frame["step_index"], action["target_step_index"])
                self.assertEqual(frame["frame_index"], 100 + 2 * frame["step_index"])
                self.assertEqual(action["action"], sample["steps"][action["source_step_index"]]["action"])

    def test_missing_inputs_are_counted_and_mixed_episodes_raise(self):
        op = ActionConditionedVideoWindowMapper(history_length=1)
        sample = episode("first", 100)
        sample["steps"][1]["cameras"][1]["valid"] = False
        sample["steps"][3]["action"] = None
        output = op.process_single(sample)["action_video_windows"]
        self.assertEqual(output["candidate_count"], 5)
        self.assertEqual(output["missing_frame_count"], 2)
        self.assertEqual(output["missing_action_count"], 1)
        self.assertEqual(output["emitted_count"], 2)
        sample["steps"][3]["episode_id"] = "other"
        with self.assertRaisesRegex(ValueError, "one episode"):
            op.process_single(sample)

    def test_registry_keeps_episodes_separate_and_preserves_arrow_schema(self):
        [op] = load_ops([{"action_conditioned_video_window_mapper": {"num_proc": 2}}])
        dataset = NestedDataset.from_list([episode("empty", 0, 0), episode("first", 100), episode("second", 200)])
        expected = op.run(dataset).to_list()
        self.assertEqual(expected[0]["action_video_windows"]["windows"], [])
        for row, offset in zip(expected[1:], (100, 200), strict=True):
            for window in row["action_video_windows"]["windows"]:
                self.assertTrue(
                    all(
                        offset <= f["frame_index"] < offset + 100
                        for f in window["history_frames"] + window["future_frames"]
                    )
                )
        table = dataset.data.table
        self.assertEqual(pa.concat_tables([op(table.slice(i, 1)) for i in range(3)]).to_pylist(), expected)

    def test_rejects_duplicate_timestamps_and_camera_names(self):
        op = ActionConditionedVideoWindowMapper()
        sample = episode("first", 100)
        sample["steps"][1]["timestamp_ms"] = 0
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            op.process_single(sample)
        sample["steps"][1]["timestamp_ms"] = 10
        cameras = sample["steps"][1]["cameras"]
        cameras.append(cameras[1])
        with self.assertRaisesRegex(ValueError, "duplicate camera"):
            op.process_single(sample)
