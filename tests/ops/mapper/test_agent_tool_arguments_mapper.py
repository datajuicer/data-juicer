import copy
import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import AgentToolArgumentsMapper


def call(arguments, name="search"):
    return {"type": "function", "function": {"name": name, "arguments": arguments}}


def messages(*calls):
    return [{"role": "user", "content": "Query"}, {"role": "assistant", "tool_calls": list(calls)}]


class AgentToolArgumentsMapperTest(unittest.TestCase):
    def test_parallel_calls_with_declarations(self):
        row = {
            "messages": messages(
                call('{"query":"北京"}'), call("{}"), call("{}", "lookup"), call("[]"), call("{"), call(None), None
            ),
            "tools": [{"type": "function", "function": {"name": "search", "parameters": {"required": ["query"]}}}],
        }
        original = copy.deepcopy(row)
        result = AgentToolArgumentsMapper(tools_field="tools").process_single(row)
        report = result.pop("tool_arguments")
        self.assertEqual(result, original)
        self.assertEqual((report["valid_count"], report["invalid_count"]), (1, 6))
        self.assertEqual([c["status"] for c in report["calls"]], [
            "ok", "missing_required", "unknown_tool", "not_object", "invalid_json", "missing_arguments", "invalid_call"
        ])
        self.assertEqual(report["calls"][1]["missing_keys"], ["query"])
        self.assertEqual([(c["message_index"], c["call_index"]) for c in report["calls"]], [(1, i) for i in range(7)])
        self.assertNotIn("北京", str(report))

    def test_malformed_containers_and_duplicate_requirements(self):
        op = AgentToolArgumentsMapper(tools_field="tools")
        for field in ("tools", "tool_calls"):
            row = {"messages": messages(call("{}")), "tools": []}
            target = row if field == "tools" else row["messages"][1]
            target[field] = "unexpected string"
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                op.process_single(row)
        row = {
            "messages": messages(call("{}")),
            "tools": [{"function": {"name": "search", "parameters": {"required": ["q", "k", "q"]}}}],
        }
        self.assertEqual(op.process_single(row)["tool_arguments"]["calls"][0]["missing_keys"], ["q", "k"])

    def test_strict_json_objects_and_name(self):
        row = {"chat": messages(call('{"n":NaN}'), call('{"x":1,"x":2}'), call("null"), call("{}", ""), call("{}"))}
        op = AgentToolArgumentsMapper(messages_field="chat", output_field="report")
        self.assertEqual(
            [c["status"] for c in op.process_single(row)["report"]["calls"]],
            ["invalid_json", "invalid_json", "not_object", "invalid_call", "ok"],
        )

    def test_sparse_batch_and_repeat(self):
        [op] = load_ops([{"agent_tool_arguments_mapper": {"tools_field": "tools", "num_proc": 1}}])
        tools = [{"function": {"name": "search", "parameters": {"required": ["query"]}}}]
        ds = NestedDataset.from_list([
            {"messages": [], "tools": []},
            {"messages": messages(call("{}")), "tools": tools},
            {"messages": messages(call('{"query":"x"}')), "tools": tools},
        ])
        result = op.run(ds)
        self.assertEqual([r["invalid_count"] for r in result["tool_arguments"]], [0, 1, 0])
        self.assertEqual(result[0]["tool_arguments"]["calls"], [])
        self.assertEqual(result[1]["tool_arguments"]["calls"][0]["missing_keys"], ["query"])
        self.assertEqual(result.remove_columns("tool_arguments").to_list(), ds.to_list())
        self.assertEqual(op.run(result).to_list(), result.to_list())

    def test_preparsed_and_missing_declarations(self):
        # Only raw JSON strings retain key presence across Arrow struct unification.
        row = {"messages": messages(call({}), call("{}"))}
        report = AgentToolArgumentsMapper(tools_field="tools").process_single(row)["tool_arguments"]
        self.assertEqual([c["status"] for c in report["calls"]], ["not_string", "missing_tools"])
        with self.assertRaises(ValueError):
            AgentToolArgumentsMapper(tools_field="messages")
        with self.assertRaises(ValueError):
            AgentToolArgumentsMapper(output_field="messages")
        with self.assertRaises(ValueError):
            AgentToolArgumentsMapper(tools_field="tools").process_single({
                "messages": messages(call("{}")),
                "tools": [{"function": {"name": "x"}}, {"function": {"name": "x"}}],
            })
