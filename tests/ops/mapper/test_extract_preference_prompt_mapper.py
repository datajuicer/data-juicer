import copy
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
from datasets import load_dataset

from data_juicer.core.data import NestedDataset
from data_juicer.core.exporter import Exporter
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import ExtractPreferencePromptMapper


def system(text):
    return {"role": "system", "content": text}


def user(text):
    return {"role": "user", "content": text}


def assistant(text, **fields):
    return {"role": "assistant", "content": text, **fields}


def tool(text):
    return {"role": "tool", "content": text, "tool_call_id": "a"}


CALL = [{"id": "a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}]
CONTEXT = [system("Be brief"), user("Hi"), assistant("Hello"), user("Is the sky blue?")]


class ExtractPreferencePromptMapperTest(unittest.TestCase):

    def split(self, chosen, rejected):
        row = {"id": 1, "chosen": chosen, "rejected": rejected}
        output = ExtractPreferencePromptMapper().process_single(copy.deepcopy(row))
        self.assertEqual(output["id"], 1)
        # No content is lost, whether or not the row is split.
        prompt = output["prompt"] or type(chosen or [])()
        if output["preference_status"] in ("ok", "multi_turn"):
            self.assertTrue(prompt)
            self.assertEqual(prompt + output["chosen"], chosen)
            self.assertEqual(prompt + output["rejected"], rejected)
        else:
            self.assertIsNone(output["prompt"])
            self.assertEqual((output["chosen"], output["rejected"]), (chosen, rejected))
        return output["preference_status"], output["prompt"], output["chosen"], output["rejected"]

    def test_messages_with_shared_context(self):
        chosen, rejected = [assistant("Yes, it is.")], [assistant("Yes, but no.")]
        self.assertEqual(self.split(CONTEXT + chosen, CONTEXT + rejected), ("ok", CONTEXT, chosen, rejected))

    def test_prompt_ends_before_the_assistant_turn(self):
        first, last = assistant("Let me think."), assistant("Yes")
        prompt = [user("Is the sky blue?")]
        # Shared assistant messages right before the difference are part of both responses.
        self.assertEqual(
            self.split(prompt + [first, last], prompt + [first, assistant("No")]),
            ("ok", prompt, [first, last], [first, assistant("No")]),
        )
        self.assertEqual(
            self.split(prompt + [first], prompt + [first, last]), ("ok", prompt, [first], [first, last])
        )
        # A shared tool call and its result are part of the prompt.
        context = prompt + [assistant(None, tool_calls=CALL), tool("blue")]
        self.assertEqual(
            self.split(context + [last], context + [assistant("No")]), ("ok", context, [last], [assistant("No")])
        )

    def test_completions_with_other_roles_are_multi_turn(self):
        prompt = [user("Plan a trip")]
        chosen = [assistant("Where to?"), user("Rome"), assistant("Here is a plan.")]
        rejected = [assistant("OK."), user("Rome"), assistant("Go there.")]
        self.assertEqual(self.split(prompt + chosen, prompt + rejected), ("multi_turn", prompt, chosen, rejected))

        chosen = [assistant(None, tool_calls=CALL), tool("sunny"), assistant("It is sunny.")]
        rejected = [assistant("I do not know.")]
        self.assertEqual(self.split(prompt + chosen, prompt + rejected), ("multi_turn", prompt, chosen, rejected))

    def test_rows_without_a_valid_split_are_unchanged(self):
        question, yes, no = user("Is the sky blue?"), assistant("Yes"), assistant("No")
        cases = {
            "identical": [([question, yes], [question, yes])],
            "context_mismatch": [
                ([question, yes], [user("Is the sky green?"), no]),
                ([system("A"), question, yes], [system("B"), question, no]),
                ([system("A"), question, yes], [question, no]),
                ([question, yes], [question, yes, user("Sure?"), yes]),
                ([question, yes, user("Sure?"), yes], [question, yes, user("Why?"), no]),
                (
                    [question, assistant(None, tool_calls=CALL), tool("blue"), yes],
                    [question, assistant(None, tool_calls=CALL), tool("green"), no],
                ),
            ],
            "no_prompt": [([yes], [no]), ([system("A"), yes], [system("A"), no])],
            "empty_response": [
                ([question, yes], [question, assistant(" \n")]),
                ([question, assistant(None)], [question, no]),
                ([question, yes], [question]),
            ],
            "invalid": [
                (None, [question, no]),
                ([question, yes], []),
                (None, None),
                ([question, yes], "\n\nHuman: Is the sky blue?\n\nAssistant: No"),
                ([{"from": "human", "value": "Hi"}], [{"from": "human", "value": "Hello"}]),
                (["Yes"], ["No"]),
                ("Yes", "No"),
                ("Q\n\nHuman: Is it?\n\nAssistant: Yes", "Q\n\nHuman: Is it?\n\nAssistant: No"),
            ],
        }
        for status, pairs in cases.items():
            for chosen, rejected in pairs:
                with self.subTest(status, chosen=chosen, rejected=rejected):
                    self.assertEqual(self.split(chosen, rejected)[0], status)

    def test_tool_call_without_text_is_a_response(self):
        chosen, rejected = [assistant(None, tool_calls=CALL)], [assistant("I cannot.")]
        self.assertEqual(self.split(CONTEXT + chosen, CONTEXT + rejected), ("ok", CONTEXT, chosen, rejected))

    def test_transcripts(self):
        context = "\n\nHuman: Hi\n\nAssistant: Hello\n\nHuman: Is the sky blue?"
        # Both responses start with the same words, which must stay in the responses.
        self.assertEqual(
            self.split(f"{context}\n\nAssistant: I think so.", f"{context}\n\nAssistant: I think not.\n\nReally."),
            ("ok", f"{context}\n\nAssistant:", " I think so.", " I think not.\n\nReally."),
        )
        self.assertEqual(
            self.split(f"{context}\n\nAssistant: Yes\n\nHuman: Sure?\n\nAssistant: Yes", f"{context}\n\nAssistant: No"),
            ("multi_turn", f"{context}\n\nAssistant:", " Yes\n\nHuman: Sure?\n\nAssistant: Yes", " No"),
        )
        cases = {
            "identical": (f"{context}\n\nAssistant: Yes", f"{context}\n\nAssistant: Yes"),
            "empty_response": (f"{context}\n\nAssistant: Yes", f"{context}\n\nAssistant:"),
            "context_mismatch": (f"{context}\n\nAssistant: Yes", f"{context} Or not?\n\nAssistant: Yes"),
            "no_prompt": ("\n\nAssistant: Yes", "\n\nAssistant: No"),
        }
        for status, (chosen, rejected) in cases.items():
            with self.subTest(status):
                self.assertEqual(self.split(chosen, rejected)[0], status)

    def run_recipe(self, rows, *ops):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            dataset = NestedDataset(load_dataset("json", data_files=str(path), split="train", cache_dir=directory))
            for op in load_ops(list(ops)):
                dataset = op.run(dataset)
            path = Path(directory) / "train.jsonl"
            Exporter(str(path)).export(dataset)
            return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]

    def test_recipe_exports_training_rows(self):
        prompt = [user("Check the weather")]
        rows = [
            {"id": "identical", "chosen": CONTEXT + [assistant("Yes")], "rejected": CONTEXT + [assistant("Yes")]},
            {"id": "null", "chosen": None, "rejected": CONTEXT + [assistant("Yes")]},
            {"id": "text", "chosen": CONTEXT + [assistant("Yes")], "rejected": CONTEXT + [assistant("No")]},
            # Only one side has tool calls, so Arrow gives the two columns different message fields.
            {
                "id": "tool",
                "chosen": prompt + [assistant(None, tool_calls=CALL)],
                "rejected": prompt + [assistant("I cannot.")],
            },
        ]
        output = self.run_recipe(
            rows,
            {"extract_preference_prompt_mapper": {}},
            {"specified_field_filter": {"field_key": "preference_status", "target_value": ["ok"]}},
        )
        self.assertEqual([row["id"] for row in output], ["text", "tool"])
        for row, source in zip(output, rows[2:]):
            for side in ("chosen", "rejected"):
                messages = [
                    {key: value for key, value in message.items() if value is not None or key == "content"}
                    for message in row["prompt"] + row[side]
                ]
                self.assertEqual(messages, source[side])

    def test_direct_call_protects_an_existing_prompt(self):
        row = {"prompt": "original", "chosen": "yes", "rejected": "no"}
        with self.assertRaises(ValueError):
            ExtractPreferencePromptMapper().process_single(row)
        self.assertEqual(row["prompt"], "original")

    def test_existing_prompt_is_not_overwritten_by_default(self):
        context = [user("Is the sky blue?")]
        rows = [
            {"prompt": "Is the sky blue?", "chosen": context + [assistant("Yes")], "rejected": context + [assistant("No")]}
        ]
        with self.assertRaisesRegex(ValueError, "already has a 'prompt' field"):
            self.run_recipe(rows, {"extract_preference_prompt_mapper": {}})
        [row] = self.run_recipe(rows, {"extract_preference_prompt_mapper": {"prompt_key": "context"}})
        self.assertEqual((row["prompt"], row["context"]), ("Is the sky blue?", context))
        [row] = self.run_recipe(rows, {"extract_preference_prompt_mapper": {"overwrite_prompt": True}})
        self.assertEqual(row["prompt"], context)

    def test_field_names(self):
        with self.assertRaises(ValueError):
            ExtractPreferencePromptMapper(prompt_key="chosen")
        op = ExtractPreferencePromptMapper(chosen_key="winner", rejected_key="loser", status_key="state")
        row = op.process_single({"winner": CONTEXT + [assistant("Yes")], "loser": CONTEXT + [assistant("No")]})
        self.assertEqual(
            row, {"prompt": CONTEXT, "winner": [assistant("Yes")], "loser": [assistant("No")], "state": "ok"}
        )

    def test_arrow_schema_does_not_depend_on_the_batch(self):
        [op] = load_ops([{"extract_preference_prompt_mapper": {}}])
        pair = CONTEXT + [assistant("Yes")]
        dataset = NestedDataset.from_list(
            [{"chosen": pair, "rejected": pair}, {"chosen": pair, "rejected": CONTEXT + [assistant("No")]}]
        )
        table = dataset.data.table
        batches = [op(table.slice(index, 1)) for index in range(2)]
        self.assertEqual(batches[0].schema.types, batches[1].schema.types)
        self.assertEqual(pa.concat_tables(batches).to_pylist(), op.run(dataset).to_list())


if __name__ == "__main__":
    unittest.main()
