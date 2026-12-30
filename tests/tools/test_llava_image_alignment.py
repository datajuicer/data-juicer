import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from data_juicer.utils.mm_utils import SpecialTokens

SCRIPTS = Path(__file__).resolve().parents[2] / "tools/fmt_conversion/multimodal"
IMPORTER = SCRIPTS / "source_format_to_data_juicer_format/llava_to_dj.py"
EXPORTER = SCRIPTS / "data_juicer_format_to_target_format/dj_to_llava.py"


class TestLlavaImageAlignment(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        # tests/run.py imports tests/tools as "tools". Fire is only used by the CLI.
        missing = object()
        previous_fire = sys.modules.get("fire", missing)
        try:
            sys.modules["fire"] = ModuleType("fire")
            self.to_dj = runpy.run_path(str(IMPORTER))["main"]
            self.to_llava = runpy.run_path(str(EXPORTER))["main"]
        finally:
            if previous_fire is missing:
                sys.modules.pop("fire", None)
            else:
                sys.modules["fire"] = previous_fire

    def _check_multi_turn(self, second_question, broadcast, expected_counts):
        source = self.root / "input.json"
        intermediate = self.root / "dj.jsonl"
        restored = self.root / "output.json"
        sample = {
            "id": "bike",
            "image": "photos/bike.jpg",
            "conversations": [
                {"from": "human", "value": "<image>\nWhat is this?"},
                {"from": "gpt", "value": "A bike with a flat tire."},
                {"from": "human", "value": second_question},
                {"from": "gpt", "value": "The front one."},
                {"from": "human", "value": "What color is it?"},
                {"from": "gpt", "value": "Red."},
            ],
        }
        source.write_text(json.dumps([sample]))
        self.to_dj(
            str(source), str(intermediate), split_chunk=True, image_broadcast=broadcast, image_broadcast_pos="follow"
        )
        row = json.loads(intermediate.read_text())
        chunks = row["text"].split(SpecialTokens.eoc)
        self.assertEqual(chunks.pop(), "")
        self.assertEqual([chunk.count("<image>") for chunk in chunks], expected_counts)
        self.assertEqual(row["images"], [sample["image"]] * sum(expected_counts))

        self.to_llava(str(intermediate), str(restored), keep_only_first_image=False)
        if broadcast:
            if second_question == "Which wheel?":
                sample["conversations"][2]["value"] = "<image>\nWhich wheel?"
            sample["conversations"][4]["value"] = "<image>\nWhat color is it?"
        self.assertEqual(json.loads(restored.read_text()), [sample])

    def test_first_turn_image_only(self):
        self._check_multi_turn("Which wheel?", False, [1, 0, 0])

    def test_explicit_follow_up_image(self):
        self._check_multi_turn("Which wheel?\n<image>", False, [1, 1, 0])

    def test_broadcast_keeps_explicit_marker(self):
        self._check_multi_turn("Which wheel?\n<image>", True, [1, 1, 1])

    def test_broadcast_fills_missing_markers(self):
        self._check_multi_turn("Which wheel?", True, [1, 1, 1])

    def _check_caption(self, image, rounds):
        source = self.root / "input.json"
        target = self.root / "dj.jsonl"
        turns = [
            {"from": "human", "value": "<pic>\nDescribe it." if image else "Describe it."},
            {"from": "gpt", "value": "A bridge."},
            {"from": "human", "value": "In more detail?"},
            {"from": "gpt", "value": "A wooden bridge."},
        ]
        sample = {"id": "bridge", "conversations": turns[: 2 * rounds]}
        if image:
            sample["image"] = image
        source.write_text(json.dumps([sample]))
        self.to_dj(str(source), str(target), split_chunk=True, image_special_token="<pic>", only_keep_caption=True)
        row = json.loads(target.read_text())
        self.assertEqual(row["images"], [image] * rounds if image else [])
        expected = ["<pic>\nA bridge.", "<pic>\nA wooden bridge."] if image else ["A bridge."]
        self.assertEqual(row["text"], "\n".join(f"{caption} {SpecialTokens.eoc}" for caption in expected[:rounds]))

    def test_text_only_caption(self):
        self._check_caption("", 1)

    def test_single_caption(self):
        self._check_caption("bridge.jpg", 1)

    def test_two_captions(self):
        self._check_caption("bridge.jpg", 2)


if __name__ == "__main__":
    unittest.main()
