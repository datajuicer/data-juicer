import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools/fmt_conversion/post_tuning_dialog"


def load_tool(relative_path):
    script = TOOLS_DIR / relative_path
    spec = importlib.util.spec_from_file_location(script.stem, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class LlamaFactoryShareGPTToDJTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.to_dj = load_tool("source_format_to_data_juicer_format/llama_factory_sharegpt_to_dj.py")
        self.from_dj = load_tool("data_juicer_format_to_target_format/dj_to_llama_factory_sharegpt.py")

    def test_system_and_instruction_messages_keep_first_turn(self):
        sample = {
            "messages": [
                {"role": "system", "content": "Be brief."},
                {"role": "instruction", "content": "Translate to French."},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Bonjour"},
                {"role": "user", "content": "Good night"},
                {"role": "assistant", "content": "Bonne nuit"},
            ]
        }

        result = self.to_dj.llama_factory_sharegpt_to_dj(
            sample, conversations_key="messages", from_key="role", value_key="content"
        )

        self.assertEqual(result["system"], "Be brief.")
        self.assertEqual(result["instruction"], "Translate to French.")
        self.assertEqual(result["history"], [["Hello", "Bonjour"]])
        self.assertEqual(result["query"], "Good night")
        self.assertEqual(result["response"], "Bonne nuit")

    def test_round_trip_keeps_dialog_with_system_and_instruction(self):
        sample = {
            "id": 1,
            "system": "Be brief.",
            "instruction": "Translate to French.",
            "query": "Good night",
            "response": "Bonne nuit",
            "history": [["Hello", "Bonjour"], ["Thank you", "Merci"]],
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            src_path = os.path.join(tmp_dir, "dj.jsonl")
            sharegpt_path = os.path.join(tmp_dir, "sharegpt.json")
            back_path = os.path.join(tmp_dir, "back.jsonl")
            with open(src_path, "w", encoding="utf-8") as f:
                f.write(json.dumps(sample) + "\n")

            self.from_dj.main(src_path, sharegpt_path)
            self.to_dj.main(sharegpt_path, back_path)

            with open(back_path, encoding="utf-8") as f:
                restored = [json.loads(line) for line in f]

        self.assertEqual(restored, [sample])


if __name__ == "__main__":
    unittest.main()
