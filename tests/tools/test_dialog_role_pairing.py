import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

TOOLS = Path(__file__).resolve().parents[2] / "tools/fmt_conversion/post_tuning_dialog"
IMPORT_DIR = TOOLS / "source_format_to_data_juicer_format"
EXPORT_DIR = TOOLS / "data_juicer_format_to_target_format"

# Use the wrappers' sibling imports just as when running the scripts directly.
with patch.object(sys, "path", [str(IMPORT_DIR), str(EXPORT_DIR), *sys.path]), patch.dict(
    sys.modules, fire=ModuleType("fire")
):
    import dj_to_messages
    import messages_to_dj
    from llama_factory_sharegpt_to_dj import llama_factory_sharegpt_to_dj


class DialogRolePairingTest(unittest.TestCase):
    def test_assistant_greeting_does_not_shift_following_turns(self):
        row = {
            "id": "parcel-7",
            "messages": [
                {"role": "assistant", "content": "How can I help?"},
                {"role": "user", "content": "Where is my parcel?"},
                {"role": "assistant", "content": "At the depot."},
                {"role": "user", "content": "When is delivery?"},
                {"role": "assistant", "content": "Tomorrow."},
            ],
        }
        expected = {
            "id": "parcel-7",
            "system": "",
            "instruction": "",
            "history": [["", "How can I help?"], ["Where is my parcel?", "At the depot."]],
            "query": "When is delivery?",
            "response": "Tomorrow.",
        }
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source.json"
            target = Path(tmp) / "dialog.jsonl"
            exported = Path(tmp) / "exported.json"
            source.write_text(json.dumps([row]), encoding="utf-8")
            messages_to_dj.main(str(source), str(target))
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), expected)
            dj_to_messages.main(str(target), str(exported))
            messages_to_dj.main(str(exported), str(target))
            self.assertEqual(json.loads(target.read_text(encoding="utf-8")), expected)

    def test_follow_up_user_text_never_becomes_the_training_answer(self):
        sample = {
            "conversations": [
                {"from": "human", "value": "Check my order."},
                {"from": "human", "value": "Its number is 321."},
                {"from": "gpt", "value": "It shipped today."},
                {"from": "human", "value": "Which carrier?"},
            ]
        }
        row = llama_factory_sharegpt_to_dj(sample)
        self.assertEqual(row["history"], [["Check my order.", ""], ["Its number is 321.", "It shipped today."]])
        self.assertEqual((row["query"], row["response"]), ("Which carrier?", ""))

    def test_repeated_assistant_messages_keep_their_side(self):
        turns = [
            {"speaker": "user", "text": "Check both flights."},
            {"speaker": "assistant", "text": "Flight A is on time."},
            {"speaker": "assistant", "text": "Flight B was delayed."},
        ]
        row = llama_factory_sharegpt_to_dj({"conversations": turns}, from_key="speaker", value_key="text")
        self.assertEqual(row["history"], [["Check both flights.", "Flight A is on time."]])
        self.assertEqual((row["query"], row["response"]), ("", "Flight B was delayed."))

    def test_alternating_content_and_custom_role_names_keep_their_order(self):
        for user, assistant in [("user", "assistant"), ("customer", "agent")]:
            with self.subTest(user=user):
                turns = [
                    {"from": user, "value": "Stock?"},
                    {"from": assistant, "value": 'Inventory result: {"available": 0}'},
                    {"from": user, "value": "Restock date?"},
                ]
                row = llama_factory_sharegpt_to_dj({"conversations": turns})
                self.assertEqual(row["history"], [["Stock?", 'Inventory result: {"available": 0}']])
                self.assertEqual((row["query"], row["response"]), ("Restock date?", ""))


if __name__ == "__main__":
    unittest.main()
