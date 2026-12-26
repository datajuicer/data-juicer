import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

SCRIPT = Path(__file__).resolve().parents[2] / "tools/preprocess/raw_stackexchange_to_jsonl.py"


class RawStackExchangeTest(unittest.TestCase):
    def _convert(self, answers):
        # Fire is only used by the command-line entry point.
        with patch.dict(sys.modules, fire=ModuleType("fire")):
            converter = runpy.run_path(str(SCRIPT))
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory) / "example.com.xml"
            rows = ['<row Id="1" Title="Question" Body="Body" Score="12" />']
            rows.extend(
                f'<row Id="{i}" ParentId="1" Body="{body}" Score="{score}" />'
                for i, (body, score) in enumerate(answers, start=2)
            )
            site.write_text('<?xml version="1.0"?>\n<posts>\n' + "\n".join(rows) + "\n</posts>\n", encoding="utf-8")
            counts, _ = converter["get_sites_count"](directory)
            parents = converter["get_parents"](site, counts)
            (pair,) = converter["get_qapairs"](site, counts, parents)
            return converter["process_qa_pair"](pair, site.stem, counts[site.name])

    def test_numeric_scores_and_stable_ties(self):
        sample = self._convert([("nine", 9), ("first", 10), ("low", -9), ("second", 10), ("higher", -2)])
        self.assertEqual(sample["text"].split("\nA: ")[1:], ["first", "second", "nine", "higher", "low"])
        self.assertEqual(sample["meta"]["question_score"], "12")
        self.assertEqual(sample["meta"]["url"], "https://example.com/questions/1")

    def test_unanswered_question(self):
        sample = self._convert([])
        self.assertEqual(sample["text"], "Q: Question Body")
        self.assertEqual(sample["meta"]["site_count"], 1)


if __name__ == "__main__":
    unittest.main()
