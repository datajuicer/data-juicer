import os
import unittest
from unittest.mock import patch

import triage


class TriageTest(unittest.TestCase):
    def setUp(self):
        self.x = dict(head="abc", merge_base="def", title="small fix", files=[])
        self.s = dict(state=False, dependency=False, credentials=False, architecture=False)
        self.row = [1, "bugfix", "low", "high", ["mapper"], True, False, False, None, False, "check"]

    def test_batch(self):
        result = triage.route(self.x, self.s, self.row)
        self.assertEqual(result["labels"], ["L1: Small change"])
        self.assertEqual(result["recommendation"], "batch_review")
        self.assertIsNone(result["review"]["findings"])

    def test_floors(self):
        for path, expected in [
            ("data_juicer/ops/mapper/new.py", "L2"),
            ("data_juicer/core/data/x.py", "L3"),
            ("data_juicer/utils/ckpt_utils.py", "L3"),
            ("data_juicer/core/executor/new_executor.py", "L4"),
        ]:
            self.x["files"] = [dict(path=path, new=True)]
            self.assertEqual(triage.route(self.x, self.s, self.row)["category"], expected)

    def test_specialist_preserves_design_level(self):
        self.s.update(dependency=True, credentials=True)
        result = triage.route(self.x, self.s, self.row)
        self.assertEqual(result["category"], "L4")
        self.assertEqual(result["labels"], ["L4: Architecture or dependency", "security"])
        self.assertEqual(result["recommendation"], "manual_specialist")

    def test_invalid(self):
        self.assertTrue(triage.valid(self.row))
        self.row[1] = "bugfix\nlabels=other"
        self.assertFalse(triage.valid(self.row))

    @patch.dict(os.environ, {}, clear=True)
    @patch("triage.predict")
    def test_rules_without_provider(self, predict):
        for path, level in [
            ("README.md", 1),
            ("data_juicer/ops/mapper/new.py", 2),
            ("data_juicer/core/data/x.py", 3),
            ("data_juicer/core/executor/new_executor.py", 4),
            (".github/workflows/test.yml", 3),
        ]:
            with self.subTest(path=path):
                self.x["files"] = [dict(path=path, new=True)]
                result = triage.classify(self.x, self.s)
                self.assertEqual(result["review"]["status"], "rules_only")
                self.assertEqual(result["category"], f"L{level}")
                self.assertEqual(result["labels"][0], triage.LEVEL_LABELS[level])
                self.assertEqual("security" in result["labels"], path.startswith(".github/"))
                self.assertIsNone(result["model_level"])
                self.assertIsNone(result["confidence"])
        predict.assert_not_called()

    @patch.dict(os.environ, {}, clear=True)
    def test_title_change_refreshes_rule_level(self):
        self.x["title"] = "fix: improve text processing"
        self.assertEqual(triage.classify(self.x, self.s)["category"], "L1")
        self.x["title"] = "feat: improve text processing"
        result = triage.classify(self.x, self.s)
        self.assertEqual(result["review"]["status"], "rules_only")
        self.assertEqual(result["category"], "L2")

    @patch.dict(os.environ, {"OCR_LLM_TOKEN": "test"}, clear=True)
    def test_incomplete_configuration(self):
        self.assertEqual(triage.classify(self.x, self.s)["review"]["status"], "model_error")

    @patch.dict(os.environ, {"OCR_LLM_URL": "https://example.invalid", "OCR_LLM_TOKEN": "test"})
    @patch("triage.predict", side_effect=ValueError)
    def test_unavailable(self, mock):
        result = triage.classify(self.x, self.s)
        self.assertEqual(result["review"]["status"], "model_error")
        self.assertEqual(result["labels"], ["L3: Core framework"])
        self.assertEqual(result["recommendation"], "deep_review")

    @patch.dict(os.environ, {"OCR_LLM_URL": "https://example.invalid", "OCR_LLM_TOKEN": "test"})
    @patch("triage.predict")
    def test_large(self, mock):
        mock.return_value = self.row
        self.x["files"] = [dict(path="docs/doc", new=False)] * 260 + [dict(path=".github/workflows/a.yml", new=True)]
        result = triage.classify(self.x, self.s)
        self.assertEqual(len(mock.call_args.args[0]["files"]), 250)
        self.assertTrue(result["manual_specialist"])
        self.assertEqual(result["labels"], ["L3: Core framework", "security"])
