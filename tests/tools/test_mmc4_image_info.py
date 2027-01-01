import json
import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType

from data_juicer.utils.mm_utils import SpecialTokens

SCRIPTS = Path(__file__).resolve().parents[2] / "tools/fmt_conversion/multimodal"
IMPORTER = SCRIPTS / "source_format_to_data_juicer_format/mmc4_to_dj.py"
EXPORTER = SCRIPTS / "data_juicer_format_to_target_format/dj_to_mmc4.py"


class TestMmc4ImageInfo(unittest.TestCase):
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
            self.to_mmc4 = runpy.run_path(str(EXPORTER))["main"]
        finally:
            if previous_fire is missing:
                sys.modules.pop("fire", None)
            else:
                sys.modules["fire"] = previous_fire

    def _check_without_metadata(self, position):
        source = self.root / "source.jsonl"
        intermediate = self.root / "dj.jsonl"
        target = self.root / "result.jsonl"
        sample = {
            "text_list": ["Two maps.", "An introduction.", "The route."],
            "image_info": [
                {"image_name": "route.jpg", "matched_text_index": 2},
                {"image_name": "north.jpg", "matched_text_index": 0},
                {"image_name": "south.jpg", "matched_text_index": 0},
            ],
        }
        source.write_text(json.dumps(sample) + "\n")
        self.to_dj(str(source), str(intermediate), keep_other_fields=False, image_special_token_insert_pos=position)
        row = json.loads(intermediate.read_text())
        self.assertNotIn("image_info", row)
        self.assertEqual(row["images"], ["north.jpg", "south.jpg", "route.jpg"])
        self.to_mmc4(str(intermediate), str(target))
        result = json.loads(target.read_text())
        self.assertEqual(result["text_list"], sample["text_list"])
        self.assertEqual(result["image_info"], [sample["image_info"][i] for i in (1, 2, 0)])

    def test_discard_metadata_before_text(self):
        self._check_without_metadata("before")

    def test_discard_metadata_after_text(self):
        self._check_without_metadata("after")

    def _check_original_order(self, directory, later, earlier):
        source = self.root / "source.jsonl"
        intermediate = self.root / "dj.jsonl"
        target = self.root / "result.jsonl"
        sample = {
            "text_list": ["A boat.", "Across the bay."],
            "image_info": [
                {"image_name": later, "matched_text_index": 1, "matched_sim": 0.4, "raw_url": "source-1"},
                {"image_name": earlier, "matched_text_index": 0, "matched_sim": 0.8, "raw_url": "source-0"},
            ],
            "similarity_matrix": [[0.1, 0.4], [0.8, 0.2]],
        }
        source.write_text(json.dumps(sample) + "\n")
        self.to_dj(str(source), str(intermediate), image_dir=directory)
        self.to_mmc4(str(intermediate), str(target))
        for entry in sample["image_info"]:
            entry["image_name"] = os.path.join(directory, entry["image_name"])
        self.assertEqual(json.loads(target.read_text()), sample)

    def test_original_image_order(self):
        self._check_original_order("photos", "bridge.jpg", "boat.jpg")

    def test_filename_suffix_collision(self):
        self._check_original_order("photos", "1.jpg", "11.jpg")

    def test_nested_filename_collision(self):
        self._check_original_order("photos", "boat.jpg", os.path.join("bay", "boat.jpg"))

    def test_duplicate_filename_per_occurrence(self):
        self._check_original_order("photos", "boat.jpg", "boat.jpg")

    def test_relative_image_directory(self):
        self._check_original_order("images", os.path.join("images", "a.jpg"), "a.jpg")

    def test_absolute_image_directory(self):
        self._check_original_order(os.path.abspath("images"), os.path.join("images", "a.jpg"), "a.jpg")

    def _check_current_order(self, first_image):
        source = self.root / "dj.jsonl"
        target = self.root / "result.jsonl"
        token = SpecialTokens.image
        row = {
            "images": [first_image, "kept.png"],
            "text": f"{token} {token} A pair. {SpecialTokens.eoc}",
            "image_info": [
                {"image_name": "removed.png", "matched_text_index": 0, "matched_sim": 0.8},
                {"image_name": "kept.png", "matched_text_index": 2, "matched_sim": 0.7},
                {"image_name": "reordered.png", "matched_text_index": 2},
            ],
        }
        source.write_text(json.dumps(row) + "\n")
        self.to_mmc4(str(source), str(target), keep_dj_fields=True)
        result = json.loads(target.read_text())
        self.assertEqual(result["text_list"], ["A pair."])
        self.assertEqual(
            result["image_info"],
            [
                {"image_name": first_image, "matched_text_index": 0},
                {"image_name": "kept.png", "matched_text_index": 0, "matched_sim": 0.7},
            ],
        )
        self.assertEqual(result["images"], row["images"])
        self.assertEqual(result["text"], row["text"])
        reimported = self.root / "reimported.jsonl"
        self.to_dj(str(target), str(reimported), keep_other_fields=False)
        self.assertEqual(json.loads(reimported.read_text())["images"], row["images"])

    def test_new_image(self):
        self._check_current_order("new.png")

    def test_reordered_image(self):
        self._check_current_order("reordered.png")

    def test_removed_image_suffix(self):
        self._check_current_order("unremoved.png")

    def _check_edits(self, names, kept, expected):
        source = self.root / "source.jsonl"
        intermediate = self.root / "dj.jsonl"
        target = self.root / "result.jsonl"
        original = [
            {
                "image_name": os.path.normpath(name),
                "matched_text_index": 0,
                "matched_sim": (0.8, 0.4, 0.3)[i],
                "raw_url": f"source-{i}",
            }
            for i, name in enumerate(names)
        ]
        source.write_text(json.dumps({"image_info": original, "text_list": ["A map."]}) + "\n")
        self.to_dj(str(source), str(intermediate), image_dir="images")
        row = json.loads(intermediate.read_text())
        row["images"] = [row["images"][i] for i in kept]
        row["text"] = f"{SpecialTokens.image} " * len(kept) + "A map."
        intermediate.write_text(json.dumps(row) + "\n")
        self.to_mmc4(str(intermediate), str(target))
        self.assertEqual(
            json.loads(target.read_text())["image_info"],
            [
                {**(original[i] if i is not None else {}), "image_name": image, "matched_text_index": 0}
                for image, i in zip(row["images"], expected)
            ],
        )
        self.to_dj(str(target), str(intermediate))
        self.assertEqual(json.loads(intermediate.read_text())["images"], row["images"])

    def test_nested_names(self):
        self._check_edits(["a.jpg", "images/a.jpg"], [0, 1], [0, 1])

    def test_reordered_nested_names(self):
        self._check_edits(["images/a.jpg", "a.jpg"], [1, 0], [1, 0])

    def test_shared_prefix(self):
        self._check_edits(["a.jpg", "images/a.jpg", "b.jpg"], [0, 2], [0, 2])

    def test_absolute_name(self):
        self._check_edits([os.path.abspath("a.jpg"), "a.jpg", "b.jpg"], [1, 0, 2], [1, 0, 2])

    def test_ambiguous_short_name(self):
        self._check_edits(["a.jpg", "images/a.jpg"], [0], [None])

    def test_ambiguous_nested_name(self):
        self._check_edits(["a.jpg", "images/a.jpg"], [1], [None])

    def test_both_occurrences(self):
        self._check_edits(["a.jpg", "a.jpg"], [0, 1], [0, 1])

    def test_removed_duplicate(self):
        self._check_edits(["a.jpg", "a.jpg", "b.jpg"], [1, 2], [None, 2])

    def test_added_duplicate(self):
        self._check_edits(["a.jpg"], [0, 0], [None, None])


if __name__ == "__main__":
    unittest.main()
