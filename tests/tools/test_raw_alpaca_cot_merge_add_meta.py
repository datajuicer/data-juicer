import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from datasets import Dataset


class AlpacaCotMetadataTest(unittest.TestCase):
    def test_subset_directory_takes_precedence_over_filename(self):
        script = Path(__file__).resolve().parents[2] / "tools/preprocess/raw_alpaca_cot_merge_add_meta.py"
        with patch.dict(sys.modules, fire=ModuleType("fire")):
            convert = runpy.run_path(str(script))["merge_and_add_meta"]

        # Keep the one-row conversion in-process.
        dataset_map = Dataset.map

        def map_inline(dataset, *args, num_proc=None, **kwargs):
            return dataset_map(dataset, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp, patch.object(Dataset, "map", map_inline):
            root = Path(tmp) / "Alpaca-CoT"
            (root / "alpaca").mkdir(parents=True)
            for subset, filename in [("Chain-of-Thought", "instructions.json"), ("xP3", "train.json")]:
                with self.subTest(subset=subset):
                    base = root if subset == "Chain-of-Thought" else root / "alpaca" / ".."
                    source = base / subset / filename
                    source.parent.mkdir()
                    source.write_text('[{"instruction": "Solve", "input": "1+1", "output": "2"}]', encoding="utf-8")
                    target = Path(tmp) / "out"

                    convert(str(source), str(target))

                    result = target / subset / source.with_suffix(".jsonl").name
                    row = json.loads(result.read_text(encoding="utf-8"))
                    self.assertEqual(row["text"], "Solve 1+1 2")
                    self.assertEqual(row["meta"]["origin_path"], str(source.relative_to(tmp)))
                    self.assertEqual(row["meta"]["Dataset"], subset)
                    if subset == "Chain-of-Thought":
                        self.assertTrue(row["meta"]["IFT"])
                        self.assertFalse(row["meta"]["CFT-SR"])
