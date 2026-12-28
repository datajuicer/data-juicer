import unittest
from unittest.mock import patch

from report import render


class ReviewReportTest(unittest.TestCase):
    def setUp(self):
        self.path = "data_juicer/example.py"
        self.report = {
            "manifest": {
                "coverage": {"completed": [{"path": self.path}], "failed": []},
                "input": {"exact_range": "old..new"},
            },
            "status": "complete",
            "summary": {"total_tokens": 1000},
            "comments": [],
        }

    def add(self, line, **kwargs):
        self.report["comments"].append(
            {
                "path": self.path,
                "start_line": line,
                "end_line": line,
                "severity": "medium",
                "content": f"Trigger: row {line}. Expected: retain its ID. Actual: ID is lost.",
                "category": "bug",
                **kwargs,
            }
        )

    def test_partial_or_superseded_report(self):
        for status in ["failed", "partial"]:
            with self.assertRaises(ValueError):
                render(dict(self.report, status=status), "old", "new")
        with self.assertRaises(ValueError):
            render(self.report, "old", "other")
        with self.assertRaises(ValueError):
            render(self.report, "old", "new", {self.path, "data_juicer/missing.py"})
        for warning in ["review_limit_reached", "token_budget_reached"]:
            self.report["warnings"] = [{"type": warning}]
            with self.assertRaises(ValueError):
                render(self.report, "old", "new")

    def test_no_clean_summary_above_budget(self):
        self.report["summary"]["total_tokens"] = 156392
        with self.assertRaises(ValueError):
            render(self.report, "old", "new")

    @patch("report.changed_lines", return_value=[5])
    def test_complete_over_budget_can_surface_evidence(self, _):
        self.report["summary"]["total_tokens"] = 136307
        self.add(5)
        self.assertEqual(render(self.report, "old", "new", {self.path})[1], 1)
        self.report["warnings"] = [{"type": "review_limit_reached"}]
        with self.assertRaises(ValueError):
            render(self.report, "old", "new", {self.path})

    @patch("report.changed_lines", return_value=[5, 7, 8, 9])
    def test_only_anchored_bugs_with_evidence(self, _):
        self.add(4)
        self.add(5, category="style")
        self.add(7, severity="critical", content="Could be a problem.")
        self.add(8, path="other.py")
        self.add(9, content="Trigger: A. Expected: B. Actual: B.")
        self.assertEqual(render(self.report, "old", "new")[1], 0)

    @patch("report.changed_lines", return_value=[5, 7])
    def test_minor_and_repeated_finding(self, _):
        detail = "Trigger: 1.5 ms. Expected: above 1 ms. Actual: truncated to 1 ms. Fix: compare directly."
        self.add(5, severity="low", content=detail)
        self.add(7, severity="low", content=detail)
        body, count = render(self.report, "old", "new")
        self.assertEqual(count, 1)
        self.assertIn("1.5 ms", body)
        self.assertNotIn("**low**", body)

    @patch("report.changed_lines", return_value=[5, 7, 8, 9])
    def test_prioritize_deduplicate_cap_and_quote(self, _):
        self.add(5)
        self.add(
            4, end_line=5, severity="high", content="Trigger: @user\n```\n![img](url) Expected: text Actual: empty"
        )
        for line in [7, 8, 9]:
            self.add(line)
        body, count = render(self.report, "old", "new")
        self.assertEqual(count, 3)
        self.assertIn("example.py:5", body)
        self.assertNotIn("row 5", body)
        self.assertNotIn("@user", body)
        self.assertNotIn("example.py:9", body)
        self.assertEqual(body.count("```"), 6)
