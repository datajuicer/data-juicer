import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import AgentRepeatedToolCallMapper


class AgentRepeatedToolCallMapperTest(unittest.TestCase):
    def example(self):
        return {
            "messages": [
                {
                    "tool_calls": [
                        {"function": {"name": "read", "arguments": "{}"}},
                        {"function": {"name": "read", "arguments": "{}"}},
                    ]
                }
            ],
            "trajectory": {
                "turns": [
                    {
                        "tool_calls": [
                            {"call_message_index": 0, "call_index": 0},
                            {"call_message_index": 0, "call_index": 1},
                        ]
                    }
                ]
            },
        }

    def test_registered_mapper_and_sparse_batches(self):
        [op] = load_ops([{"agent_repeated_tool_call_mapper": {}}])
        rows = [{"messages": [], "trajectory": {"turns": []}}, self.example()]
        dataset = NestedDataset.from_list(copy.deepcopy(rows))
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(2)]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["repeated_tool_calls"], op.process_single(rows[1])["repeated_tool_calls"])

    def test_output_collision(self):
        with self.assertRaises(ValueError):
            AgentRepeatedToolCallMapper(output_field="messages")

    def test_normalized_arguments_and_turn_boundaries(self):
        from data_juicer.ops.mapper import AgentTraceToTrajectoryMapper

        messages = []
        for args in [['{"x":1,"y":2}', '{ "y":2, "x":1 }', "bad"], ['{"x":1,"y":2}']]:
            messages.append({"role": "user"})
            for arg in args:
                messages.append({"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": arg}}]})
        row = AgentTraceToTrajectoryMapper().process_single({"messages": messages})
        self.assertEqual(
            AgentRepeatedToolCallMapper().process_single(row)["repeated_tool_calls"],
            [
                {
                    "turn_index": 0,
                    "first_message_index": 1,
                    "first_call_index": 0,
                    "call_message_index": 2,
                    "call_index": 0,
                }
            ],
        )

    def test_distinct_names_and_bad_references(self):
        row = self.example()
        row["messages"][0]["tool_calls"][1]["function"]["name"] = "write"
        self.assertEqual(AgentRepeatedToolCallMapper().process_single(row)["repeated_tool_calls"], [])
        row["trajectory"]["turns"][0]["tool_calls"][1]["call_index"] = -1
        with self.assertRaises(ValueError):
            AgentRepeatedToolCallMapper().process_single(row)
