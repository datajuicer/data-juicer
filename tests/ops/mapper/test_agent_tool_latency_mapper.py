import copy
import unittest

import pyarrow as pa

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import AgentToolLatencyMapper


class AgentToolLatencyMapperTest(unittest.TestCase):
    def example(self):
        return {
            "messages": [{"timestamp_ms": 100}, {"timestamp_ms": 150}, {"timestamp_ms": 120}],
            "trajectory": {
                "turns": [
                    {
                        "tool_calls": [
                            {"call_message_index": 0, "call_index": 0, "result_message_index": 1},
                            {"call_message_index": 0, "call_index": 1, "result_message_index": 2},
                            {"call_message_index": 0, "call_index": 2, "result_message_index": None},
                        ]
                    }
                ]
            },
        }

    def test_expected_output(self):
        output = AgentToolLatencyMapper().process_single(self.example())["tool_latency"]
        self.assertEqual([r["latency_ms"] for r in output["calls"]], [50, 20, None])
        self.assertEqual(output["valid_count"], 2)
        self.assertEqual(output["missing_count"], 1)
        self.assertEqual(output["mean_latency_ms"], 35)

    def test_registered_mapper_and_sparse_arrow_batches(self):
        [op] = load_ops([{"agent_tool_latency_mapper": {}}])
        rows = [{"messages": [], "trajectory": {"turns": []}}, self.example()]
        dataset = NestedDataset.from_list(rows)
        result = op.run(dataset).to_list()
        table = dataset.data.table
        batches = [op(table.slice(i, 1)) for i in range(len(rows))]
        self.assertEqual(pa.concat_tables(batches).to_pylist(), result)
        self.assertEqual(result[1]["tool_latency"], op.process_single(copy.deepcopy(rows[1]))["tool_latency"])

    def test_backwards_and_missing_timestamps(self):
        row = self.example()
        row["messages"][1]["timestamp_ms"] = 90
        row["messages"][2]["timestamp_ms"] = None
        result = AgentToolLatencyMapper().process_single(row)["tool_latency"]
        self.assertEqual(result["valid_count"], 0)
        self.assertIsNone(result["mean_latency_ms"])
        self.assertEqual(result["missing_count"], 3)

    def test_invalid_reference(self):
        row = self.example()
        row["trajectory"]["turns"][0]["tool_calls"][0]["result_message_index"] = 99
        with self.assertRaises(ValueError):
            AgentToolLatencyMapper().process_single(row)

    def test_chained_with_agent_trace_mapper(self):
        from data_juicer.ops.mapper import AgentTraceToTrajectoryMapper

        messages = [
            {"role": "user", "content": "Compare", "timestamp_ms": 0},
            {
                "role": "assistant",
                "timestamp_ms": 10,
                "tool_calls": [
                    {"id": "a", "function": {"name": "lookup", "arguments": "{}"}},
                    {"id": "b", "function": {"name": "lookup", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "B", "timestamp_ms": 20},
            {"role": "tool", "tool_call_id": "a", "content": "A", "timestamp_ms": 40},
            {"role": "assistant", "content": "Done", "timestamp_ms": 50},
        ]
        dataset = AgentTraceToTrajectoryMapper().run(NestedDataset.from_list([{"messages": messages}]))
        output = AgentToolLatencyMapper().run(dataset)[0]["tool_latency"]
        self.assertEqual([r["latency_ms"] for r in output["calls"]], [30, 10])
        self.assertEqual(output["mean_latency_ms"], 20)
