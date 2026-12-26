import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from datasets import Dataset

SCRIPT = Path(__file__).resolve().parents[2] / "tools/preprocess/reformat_csv_nan_value.py"


class ReformatCsvTest(unittest.TestCase):
    def _convert(self, content, keep_default_na=False, **kwargs):
        # Exercise the real CSV reader and JSONL writer without the optional CLI.
        with patch.dict(sys.modules, fire=ModuleType("fire")):
            convert = runpy.run_path(str(SCRIPT))["reformat_nan_value"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "scores.csv"
            target = source.with_suffix(".jsonl")
            source.write_text(content, encoding="utf-8")
            convert(str(source), str(target), keep_default_na, kwargs)
            return [json.loads(line) for line in target.read_text(encoding="utf-8").splitlines()]

    def test_non_ascii_quotes_allow_python_parser_fallback(self):
        rows = self._convert("text,weight\n＂甲,乙＂,0.25\n例,0.125\n", quotechar="＂")
        self.assertEqual(rows, [{"text": "甲,乙", "weight": 0.25}, {"text": "例", "weight": 0.125}])

    def test_distinct_small_weights_and_close_scores(self):
        rows = self._convert(
            "text,sample weight,meta.score\n甲,1e-12,0.12345678901234567\n乙,2e-12,0.12345678901234568\n",
            chunksize=1,
        )
        self.assertEqual(
            rows,
            [
                {"text": "甲", "sample weight": 1e-12, "meta.score": 0.12345678901234567},
                {"text": "乙", "sample weight": 2e-12, "meta.score": 0.12345678901234568},
            ],
        )

    def test_tsv_nonfinite_and_missing_values_remain_null(self):
        rows = self._convert(
            "text\tweight\nA\t-1e-11\nB\tNaN\nC\tinf\nD\t-inf\n",
            keep_default_na=True,
            sep="\t",
        )
        self.assertEqual([row["weight"] for row in rows], [-1e-11, None, None, None])

    def test_explicit_precision_is_respected(self):
        content = "text,score\na,0.12345678901234567\n"
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "legacy.csv"
            source.write_text(content, encoding="utf-8")
            expected = Dataset.from_csv(str(source), float_precision="legacy")[0]
        self.assertEqual(self._convert(content, float_precision="legacy"), [expected])

    def test_custom_binary_column_keeps_dataset_serialization(self):
        rows = self._convert("text,score\nalpha,0.5\n", converters={"text": str.encode})
        self.assertEqual(rows, [{"text": "alpha", "score": 0.5}])

    def test_literal_na_and_integer_ids_with_python_engine(self):
        rows = self._convert("text,id,flag\nNA,9007199254740993,true\n", engine="python")
        self.assertEqual(rows, [{"text": "NA", "id": 9007199254740993, "flag": True}])


if __name__ == "__main__":
    unittest.main()
