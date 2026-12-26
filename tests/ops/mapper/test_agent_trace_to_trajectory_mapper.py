import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import AgentTraceToTrajectoryMapper


def call_message(*call_ids):
    return {
        "role": "assistant",
        "tool_calls": [{"id": call_id, "function": {"name": "lookup", "arguments": "{}"}} for call_id in call_ids],
    }


def tool_result(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "result"}


class AgentTraceToTrajectoryMapperTest(unittest.TestCase):
    def setUp(self):
        self.sample = {
            "messages": [
                {"role": "system", "content": "Use tools if needed"},
                {"role": "user", "content": "Compare two values"},
                call_message("a", "b"),
                tool_result("b"),
                tool_result("a"),
                call_message("c"),
                tool_result("c"),
                {"role": "assistant", "content": "They differ"},
                {"role": "user", "content": "Check again"},
                call_message("a"),
                tool_result("a"),
                {"role": "assistant", "content": "Confirmed"},
            ]
        }

    def test_parallel_results_and_call_ids_reused_across_turns(self):
        trajectory = AgentTraceToTrajectoryMapper().process_single(self.sample)["trajectory"]
        self.assertTrue(trajectory["complete"])
        self.assertEqual(trajectory["pairing_rate"], 1.0)
        self.assertEqual(trajectory["paired_call_count"], 4)
        self.assertEqual(trajectory["orphan_result_count"], 0)
        first, second = trajectory["turns"]
        self.assertEqual((first["user_message_index"], first["response_message_index"]), (1, 7))
        self.assertEqual([call["result_message_index"] for call in first["tool_calls"]], [4, 3, 6])
        self.assertEqual([call["call_index"] for call in first["tool_calls"]], [0, 1, 0])
        self.assertEqual(second["tool_calls"][0]["result_message_index"], 10)
        self.assertEqual(len(self.sample["messages"]), 12)

    def test_blank_final_response_is_not_a_completed_turn(self):
        op = AgentTraceToTrajectoryMapper()
        for content in ("   \t\n", "\u3000", "", None):
            with self.subTest(content=content):
                self.sample["messages"][-1]["content"] = content
                trajectory = op.process_single(self.sample)["trajectory"]
                self.assertFalse(trajectory["complete"])
                self.assertFalse(trajectory["turns"][-1]["complete"])
                self.assertIsNone(trajectory["turns"][-1]["response_message_index"])
                self.assertEqual(trajectory["pairing_rate"], 1.0)

    def test_structured_response_is_preserved(self):
        self.sample["messages"][-1]["content"] = [{"type": "text", "text": "Confirmed"}]
        trajectory = AgentTraceToTrajectoryMapper().process_single(self.sample)["trajectory"]
        self.assertTrue(trajectory["complete"])

    def test_early_duplicate_and_cross_turn_results_stay_unpaired(self):
        user = {"role": "user", "content": "Try a lookup"}
        messages = [
            user,
            tool_result("early"),
            call_message("early", "dup", "dup", "late", "repeat"),
            tool_result("dup"),
            tool_result("repeat"),
            tool_result("repeat"),
            {"role": "assistant", "content": "Partial"},
            user,
            tool_result("late"),
        ]
        result = AgentTraceToTrajectoryMapper().process_single({"messages": messages})["trajectory"]
        self.assertEqual(result["paired_call_count"], 0)
        self.assertEqual(result["tool_call_count"], 5)
        self.assertEqual(result["orphan_result_count"], 5)
        self.assertFalse(result["complete"])
        self.assertFalse(result["turns"][0]["complete"])
        self.assertIsNone(result["turns"][1]["response_message_index"])

    def test_registry_and_empty_trajectory_keep_arrow_schema_across_batches(self):
        [op] = load_ops([{"agent_trace_to_trajectory_mapper": {"num_proc": 2}}])
        rows = [{"messages": []}, self.sample]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        self.assertEqual(result[0]["trajectory"]["turns"], [])
        self.assertIsNone(result[0]["trajectory"]["pairing_rate"])
        self.assertFalse(result[0]["trajectory"]["complete"])
        self.assertTrue(result[1]["trajectory"]["complete"])
        table = dataset.data.table
        batches = [op(table.slice(index, 1)) for index in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)

    def test_completeness_yield_distinguishes_plain_and_truncated_turns(self):
        user = {"role": "user", "content": "Hello"}
        response = {"role": "assistant", "content": "Hi"}
        op = AgentTraceToTrajectoryMapper()
        complete, truncated, orphan = [
            op.process_single({"messages": messages})["trajectory"]
            for messages in ([user, response], [user], [tool_result("orphan"), user, response])
        ]
        self.assertEqual([item["complete"] for item in (complete, truncated, orphan)], [True, False, False])
        self.assertIsNone(complete["pairing_rate"])
        self.assertEqual(orphan["orphan_result_count"], 1)
