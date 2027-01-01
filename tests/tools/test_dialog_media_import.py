import json
import sys
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

# Exercise the converters and their file entry points without invoking the CLI parser.
with patch.dict(sys.modules, fire=ModuleType("fire")):
    from tools.fmt_conversion.post_tuning_dialog.source_format_to_data_juicer_format import (
        alpaca_to_dj,
        llama_factory_sharegpt_to_dj,
        ms_swift_sharegpt_to_dj,
    )


class DialogMediaImportTest(unittest.TestCase):
    def test_mixed_media_batch_keeps_row_and_turn_order_on_rerun(self):
        rows = [
            {
                "id": "map",
                "images": "map.png",
                "conversation": [
                    {"human": "<image>Where is the river?", "assistant": "North of town."},
                    {"human": "Which bank has a path?", "assistant": "The south bank."},
                ],
            },
            {"id": "text", "conversation": [{"human": "What is a bank?", "assistant": "The edge of a river."}]},
            {
                "id": "walk",
                "videos": ["start.mp4", "end.mp4"],
                "conversation": [{"human": "<video><video>Did it rain?", "assistant": "Only at the end."}],
            },
        ]
        expected = [
            {
                "id": "map",
                "images": ["map.png"],
                "history": [["<image>Where is the river?", "North of town."]],
                "query": "Which bank has a path?",
                "response": "The south bank.",
            },
            {"id": "text", "history": [], "query": "What is a bank?", "response": "The edge of a river."},
            {
                "id": "walk",
                "videos": ["start.mp4", "end.mp4"],
                "history": [],
                "query": "<video><video>Did it rain?",
                "response": "Only at the end.",
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            src, dest = Path(tmp) / "dialog.json", Path(tmp) / "rows.jsonl"
            src.write_text(json.dumps(rows), encoding="utf-8")
            for _ in range(2):
                ms_swift_sharegpt_to_dj.main(str(src), str(dest), multimodal_keys=["images", "videos"])
                self.assertEqual([json.loads(line) for line in dest.read_text(encoding="utf-8").splitlines()], expected)

    converters = (
        (alpaca_to_dj.alpaca_to_dj, {"input": "What color?", "output": "Red."}),
        (
            llama_factory_sharegpt_to_dj.llama_factory_sharegpt_to_dj,
            {"conversations": [{"from": "human", "value": "Hi"}]},
        ),
        (ms_swift_sharegpt_to_dj.ms_swift_sharegpt_to_dj, {"conversation": [{"human": "Hi", "assistant": "Hello"}]}),
    )

    def test_single_key_is_a_field_name(self):
        for convert, dialog in self.converters:
            with self.subTest(convert=convert.__name__):
                sample = dict(dialog, images="red.jpg", i="metadata")
                before = deepcopy(sample)
                row = convert(sample, multimodal_keys="images")
                self.assertEqual((row["images"], row["i"]), (["red.jpg"], "metadata"))
                self.assertEqual(sample, before)

    def test_missing_media_stays_absent(self):
        for convert, dialog in self.converters:
            with self.subTest(convert=convert.__name__):
                self.assertNotIn("videos", convert(dialog, multimodal_keys=["videos"]))

    def test_null_media_does_not_add_an_attachment(self):
        for convert, dialog in self.converters:
            with self.subTest(convert=convert.__name__):
                row = convert(dict(dialog, images=None), multimodal_keys=["images"])
                self.assertIsNone(row["images"])

    def test_present_media_keep_list_order_and_scalar_wrapping(self):
        for convert, dialog in self.converters:
            with self.subTest(convert=convert.__name__):
                sample = dict(dialog, images=["b.jpg", "a.jpg"], audios="clip.wav", videos=[])
                row = convert(sample, multimodal_keys=["images", "audios", "videos"])
                self.assertEqual((row["images"], row["audios"], row["videos"]), (sample["images"], ["clip.wav"], []))


if __name__ == "__main__":
    unittest.main()
