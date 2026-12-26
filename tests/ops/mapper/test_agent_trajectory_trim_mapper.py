import copy
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
from datasets import load_dataset

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import AgentTraceToTrajectoryMapper, AgentTrajectoryTrimMapper


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text}


def call(*call_ids):
    return {
        "role": "assistant",
        "content": None,
        "tool_calls": [{"id": call_id, "function": {"name": "lookup", "arguments": "{}"}} for call_id in call_ids],
    }


def result(call_id):
    return {"role": "tool", "tool_call_id": call_id, "content": "ready"}


SYSTEM = {"role": "system", "content": "Use tools if needed"}
TOOL_TURN = [user("Check a and b"), call("a", "b"), result("b"), result("a"), assistant("Both are ready")]
PLAIN_TURN = [user("Thanks"), assistant("You are welcome")]


class AgentTrajectoryTrimMapperTest(unittest.TestCase):
    def reconstruct(self, messages):
        return AgentTraceToTrajectoryMapper().process_single({"messages": copy.deepcopy(messages)})

    def trim(self, messages):
        return AgentTrajectoryTrimMapper().process_single(self.reconstruct(messages))

    def test_incomplete_turn_and_later_turns_are_removed(self):
        prefix = [SYSTEM, *TOOL_TURN, *PLAIN_TURN]
        tails = {
            "no response": [user("Again")],
            "call without result": [user("Again"), call("c")],
            "no response after result": [user("Again"), call("c"), result("c")],
            "result without call": [user("Again"), result("c"), assistant("Done")],
            "result in the next turn": [user("Again"), call("c"), user("Hurry"), result("c"), assistant("Done")],
            "complete turn after a gap": [user("Again"), call("c"), *TOOL_TURN],
        }
        for name, tail in tails.items():
            with self.subTest(name):
                output = self.trim(prefix + tail)
                self.assertEqual(output["messages"], prefix)
                # The updated trajectory is the one the remaining messages produce.
                self.assertEqual(output, self.reconstruct(prefix))
                self.assertTrue(output["trajectory"]["complete"])
                self.assertEqual(output["trajectory"]["tool_call_count"], 2)

    def test_pairing_rate_is_null_without_remaining_calls(self):
        output = self.trim([*PLAIN_TURN, user("Check c"), call("c")])
        self.assertEqual(output, self.reconstruct(PLAIN_TURN))
        self.assertIsNone(output["trajectory"]["pairing_rate"])

    def test_traces_without_a_usable_prefix_are_unchanged(self):
        traces = {
            "complete": [SYSTEM, *TOOL_TURN, *PLAIN_TURN],
            "empty": [],
            "no user message": [SYSTEM, assistant("Hello")],
            "first turn incomplete": [user("Check c"), call("c"), *PLAIN_TURN],
            "result before the first user message": [result("z"), *PLAIN_TURN, user("Again")],
            "call before the first user message": [call("z"), *PLAIN_TURN, user("Again")],
        }
        for name, messages in traces.items():
            with self.subTest(name):
                row = self.reconstruct(messages)
                output = AgentTrajectoryTrimMapper().process_single(copy.deepcopy(row))
                self.assertEqual(output, row)
                self.assertEqual(output["trajectory"]["complete"], name == "complete")

    def test_null_and_missing_fields(self):
        op = AgentTrajectoryTrimMapper()
        row = {"messages": None, "trajectory": None}
        self.assertEqual(op.process_single(dict(row)), row)
        with self.assertRaises(KeyError):
            op.process_single({"messages": PLAIN_TURN})

    def test_invalid_turn_boundaries_do_not_trim_messages(self):
        for field in ("user_message_index", "response_message_index"):
            for index in (-1, None, False, 999):
                row = self.reconstruct([*PLAIN_TURN, user("Again")])
                row["trajectory"]["turns"][0][field] = index
                with self.subTest(field=field, index=index), self.assertRaisesRegex(ValueError, "does not match"):
                    AgentTrajectoryTrimMapper().process_single(row)
                self.assertEqual(row["messages"], [*PLAIN_TURN, user("Again")])

    def test_empty_dataset_and_skipping_incomplete_schema(self):
        op = AgentTrajectoryTrimMapper(skip_op_error=True, num_proc=1)
        ds = NestedDataset.from_list([{"messages": PLAIN_TURN}])
        self.assertEqual(len(op.run(ds.select([]))), 0)
        self.assertEqual(len(op.run(ds)), 0)

    def test_trajectory_of_other_messages_is_rejected(self):
        row = self.reconstruct([SYSTEM, *PLAIN_TURN, user("Again")])
        for messages in (row["messages"][1:], row["messages"][:2]):
            with self.subTest(messages=messages), self.assertRaisesRegex(ValueError, "does not match"):
                AgentTrajectoryTrimMapper().process_single({**row, "messages": messages})

    def test_field_names(self):
        with self.assertRaises(ValueError):
            AgentTrajectoryTrimMapper(messages_field="x", trajectory_field="x")
        row = self.reconstruct([*PLAIN_TURN, user("Again")])
        output = AgentTrajectoryTrimMapper(messages_field="chat", trajectory_field="turns").process_single(
            {"chat": row["messages"], "turns": row["trajectory"], "id": 7}
        )
        self.assertEqual(output["chat"], PLAIN_TURN)
        self.assertEqual(output["id"], 7)

    def test_recipe_exports_loadable_training_rows(self):
        rows = [
            {"id": "truncated", "messages": [SYSTEM, *TOOL_TURN, user("Check c"), call("c")]},
            {"id": "complete", "messages": PLAIN_TURN},
            {"id": "unusable", "messages": [user("Check c"), call("c")]},
            {"id": "empty", "messages": []},
        ]
        dataset = NestedDataset.from_list(rows)
        for op in load_ops(
            [
                {"agent_trace_to_trajectory_mapper": {}},
                {"agent_trajectory_trim_mapper": {}},
                {"specified_field_filter": {"field_key": "trajectory.complete", "target_value": [True]}},
            ]
        ):
            dataset = op.run(dataset)

        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "train.jsonl")
            dataset.select_columns(["id", "messages"]).to_json(path)
            loaded = load_dataset("json", data_files=path, split="train", cache_dir=directory).to_list()
        self.assertEqual([row["id"] for row in loaded], ["truncated", "complete"])
        self.assertEqual([len(row["messages"]) for row in loaded], [1 + len(TOOL_TURN), len(PLAIN_TURN)])
        for row in loaded:
            self.assertTrue(self.reconstruct(row["messages"])["trajectory"]["complete"])

    def test_arrow_schema_is_kept_when_all_calls_are_removed(self):
        [op] = load_ops([{"agent_trajectory_trim_mapper": {}}])
        rows = [self.reconstruct([*PLAIN_TURN, user("Check c"), call("c")]), self.reconstruct(TOOL_TURN)]
        dataset = NestedDataset.from_list(rows)
        table = dataset.data.table
        batches = [op(table.slice(index, 1)) for index in range(len(rows))]
        self.assertEqual([batch.schema.types for batch in batches], [table.schema.types] * 2)
        self.assertEqual(pa.concat_tables(batches).to_pylist(), op.run(dataset).to_list())


if __name__ == "__main__":
    unittest.main()
