import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools/fmt_conversion/post_tuning_dialog"
TO_DJ = TOOLS_DIR / "source_format_to_data_juicer_format"
FROM_DJ = TOOLS_DIR / "data_juicer_format_to_target_format"

# Data-Juicer exports a missing field as null when other samples have it.
DJ_SAMPLES = [
    {
        "instruction": "Translate to French.",
        "id": 0,
        "query": "Good morning",
        "response": "Bonjour",
        "system": None,
        "history": None,
        "verified": None,
    },
    {
        "instruction": "",
        "id": 1,
        "query": "What is 2+2?",
        "response": "4",
        "system": "You are a math tutor.",
        "history": [["Hi", "Hello! How can I help?"]],
        "verified": None,
    },
    {"instruction": "Name a primary color.", "id": 2, "query": "", "response": "Red", "verified": False},
]


class DialogExportTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.dj_path = self.tmp / "dj.jsonl"
        self.dj_path.write_text("".join(json.dumps(s) + "\n" for s in DJ_SAMPLES), encoding="utf-8")

    def convert(self, script, src, tgt, expect_error=False):
        result = subprocess.run(
            [sys.executable, str(script), "--src_ds_path", str(src), "--tgt_ds_path", str(tgt)],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if expect_error:
            self.assertNotEqual(result.returncode, 0, result.stdout)
            return result
        self.assertEqual(result.returncode, 0, result.stderr[-2000:])
        text = tgt.read_text(encoding="utf-8")
        return json.loads(text) if tgt.suffix == ".json" else [json.loads(line) for line in text.splitlines()]

    def test_llama_factory_sharegpt_and_messages(self):
        def turn(role, value):
            return {"from": role, "value": value}

        expected = [
            {
                "id": 0,
                "conversations": [
                    turn("instruction", "Translate to French."),
                    turn("user", "Good morning"),
                    turn("assistant", "Bonjour"),
                ],
            },
            {
                "id": 1,
                "conversations": [
                    turn("system", "You are a math tutor."),
                    turn("user", "Hi"),
                    turn("assistant", "Hello! How can I help?"),
                    turn("user", "What is 2+2?"),
                    turn("assistant", "4"),
                ],
            },
            {
                "id": 2,
                "verified": False,
                "conversations": [
                    turn("instruction", "Name a primary color."),
                    turn("user", ""),
                    turn("assistant", "Red"),
                ],
            },
        ]
        self.assertEqual(
            self.convert(FROM_DJ / "dj_to_llama_factory_sharegpt.py", self.dj_path, self.tmp / "sharegpt.json"),
            expected,
        )

        messages = self.convert(FROM_DJ / "dj_to_messages.py", self.dj_path, self.tmp / "messages.json")
        self.assertEqual(
            [[(m["role"], m["content"]) for m in s["messages"]] for s in messages],
            [[(t["from"], t["value"]) for t in s["conversations"]] for s in expected],
        )

    def test_ms_swift_sharegpt(self):
        converted = self.convert(FROM_DJ / "dj_to_ms_swift_sharegpt.py", self.dj_path, self.tmp / "swift.json")
        self.assertEqual(
            [s["conversation"] for s in converted],
            [
                [{"human": "Good morning", "assistant": "Bonjour"}],
                [
                    {"human": "Hi", "assistant": "Hello! How can I help?"},
                    {"human": "What is 2+2?", "assistant": "4"},
                ],
                [{"human": "", "assistant": "Red"}],
            ],
        )
        self.assertEqual([s["id"] for s in converted], [0, 1, 2])
        self.assertNotIn("verified", converted[0])
        self.assertNotIn("verified", converted[1])
        self.assertNotIn("system", converted[0])
        self.assertEqual(converted[0]["instruction"], "Translate to French.")
        self.assertEqual(converted[1]["system"], "You are a math tutor.")
        self.assertNotIn("instruction", converted[1])
        self.assertNotIn("system", converted[2])
        self.assertEqual(converted[2]["instruction"], "Name a primary color.")
        self.assertIs(converted[2]["verified"], False)

    def test_alpaca_round_trip_keeps_falsy_values(self):
        source = [
            {"instruction": "Translate to French.", "input": "Good morning", "output": "Bonjour", "id": 0},
            {
                "system": "You are a math tutor.",
                "instruction": "",
                "input": "What is 2+2?",
                "output": "4",
                "history": [["Hi", "Hello! How can I help?"]],
                "id": 1,
            },
            {"instruction": "Name a primary color.", "input": "", "output": "Red", "id": 2, "verified": False},
        ]
        src_path = self.tmp / "alpaca.json"
        src_path.write_text(json.dumps(source), encoding="utf-8")

        # empty fields other than input and output are still left out
        expected = [source[0], {k: v for k, v in source[1].items() if k != "instruction"}, source[2]]

        self.convert(TO_DJ / "alpaca_to_dj.py", src_path, self.tmp / "from_alpaca.jsonl")
        round_trip = self.convert(FROM_DJ / "dj_to_alpaca.py", self.tmp / "from_alpaca.jsonl", self.tmp / "back.json")
        self.assertEqual(round_trip, expected)

        exported = self.convert(FROM_DJ / "dj_to_alpaca.py", self.dj_path, self.tmp / "exported.json")
        self.assertEqual(exported, expected)

    def test_large_integer_metadata_stays_distinct(self):
        ids = [2**64, 2**64 + 1]
        rows = [{"id": key, "query": "Q", "response": "A", "meta": {"source_id": key}} for key in ids]
        self.dj_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        for target in ("alpaca", "llama_factory_sharegpt", "ms_swift_sharegpt"):
            with self.subTest(target=target):
                result = self.convert(FROM_DJ / f"dj_to_{target}.py", self.dj_path, self.tmp / f"{target}.json")
                self.assertEqual([row["id"] for row in result], ids)
                self.assertEqual([row["meta"]["source_id"] for row in result], ids)

    def test_no_fabricated_turns(self):
        rows = [
            {"id": 0},
            {"query": None, "response": None},
            {"history": [["起", "答"]], "query": "", "response": ""},
            {"query": None, "response": "answer"},
        ]
        self.dj_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        for script, key, content in [
            ("dj_to_messages.py", "messages", "content"),
            ("dj_to_llama_factory_sharegpt.py", "conversations", "value"),
            ("dj_to_ms_swift_sharegpt.py", "conversation", "assistant"),
        ]:
            with self.subTest(script=script):
                out = self.convert(FROM_DJ / script, self.dj_path, self.tmp / "output.json")
                turns = [[turn[content] for turn in row[key]] for row in out]
                pair = ["答"] if key == "conversation" else ["起", "答"]
                self.assertEqual(turns, [[], [], pair, ["answer"]])

    def test_unanswered_history_fails_before_writing(self):
        self.dj_path.write_text(json.dumps({"history": [["question", None]]}) + "\n")
        for script in ("dj_to_llama_factory_sharegpt.py", "dj_to_ms_swift_sharegpt.py"):
            with self.subTest(script=script):
                dest = self.tmp / "output.json"
                dest.write_text("[sentinel]")
                result = self.convert(FROM_DJ / script, self.dj_path, dest, expect_error=True)
                self.assertIn("non-empty response", result.stderr)
                self.assertEqual(dest.read_text(), "[sentinel]")


if __name__ == "__main__":
    unittest.main()
