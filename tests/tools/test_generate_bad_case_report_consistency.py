"""Run both HTML and JSONL exporters with a small, mixed report."""

import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "demos/agent/scripts/generate_bad_case_report.py"


def _row(model, i, *, flagged=False):
    rid = f"{model}_{i}"
    meta = {
        "agent_bad_case_tier": "high_precision",
        "agent_request_model": model,
        "agent_request_id": rid,
        "agent_insight_llm": {
            "headline": f"Headline {rid}",
            "human_review_priority": "P0" if flagged else "P1",
        },
    }
    if flagged:
        meta["pii_llm_suspect"] = {"suspected": [{"field": "query", "category": "email"}]}
    return {"id": rid, "query": "example", "response": "reply", "__dj__meta__": meta}


def _report(tmp_path, rows, *options):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(source),
            "--output",
            str(tmp_path / "safe.html"),
            "--report-pii-variants",
            "both",
            "--report-lang",
            "en",
            "--no-charts",
            "--no-insight-semantic-cluster",
            "--no-audit-display-diversify",
            "--insight-model-tab-limit",
            "2",
            "--sample-headlines",
            "3",
            *options,
        ],
        env=dict(os.environ, BAD_CASE_REPORT_LLM="0"),
        check=True,
        timeout=60,
    )


def _ids(tmp_path, stem):
    lines = (tmp_path / f"{stem}_drilldown_full.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["request_id"] for line in lines]


class TestBadCaseReportConsistency(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)

    def _check_safe_pool(self, flagged_first):
        flagged = [_row("flagged", i, flagged=True) for i in range(3)]
        clean = [_row("clean", i) for i in range(3)]
        rows = flagged + clean if flagged_first else clean + flagged
        _report(self.tmp_path, rows, "--drill-retention-cap", "2", "--insight-retention-cap", "2")
        self.assertEqual(_ids(self.tmp_path, "safe"), ["clean_0", "clean_1"])
        self.assertEqual(_ids(self.tmp_path, "safe_pii_audit"), ["flagged_0", "flagged_1"])
        page = (self.tmp_path / "safe.html").read_text(encoding="utf-8")
        self.assertIn("Headline clean_0", page)
        self.assertNotIn("Headline flagged_", page)
        self.assertIn("<strong>3</strong> rows in this report", page)

    def test_flagged_before_clean(self):
        self._check_safe_pool(True)

    def test_clean_before_flagged(self):
        self._check_safe_pool(False)

    def _check_model_tabs(self, mode):
        rows = [_row(model, i) for model in ("first", "second", "third") for i in range(4)]
        _report(self.tmp_path, rows, "--insight-retention-cap", "10", "--drilldown-limit", "2", *mode)
        self.assertEqual(len(_ids(self.tmp_path, "safe")), 2)
        page = (self.tmp_path / "safe.html").read_text(encoding="utf-8")
        labels = re.findall(r"id='sec-insights-hp-tab-m\d+'[^>]*>([^<]+)</button>", page)
        self.assertEqual(labels, ["first (2/4)", "second (2/4)", "third (2/4)"])
        self.assertIn("Headline third_0", page)
        self.assertIn("<strong>2</strong> rows written", page)

    def test_streaming_model_tabs(self):
        self._check_model_tabs([])

    def test_eager_model_tabs(self):
        self._check_model_tabs(["--eager-load-all-rows"])

    def _check_tab_coverage(self, cap, shown):
        rows = [_row(f"small{i:02}", 0) for i in range(24)]
        rows += [_row("large", i, flagged=True) for i in range(4)]
        _report(self.tmp_path, rows, "--insight-retention-cap", str(cap))
        page = (self.tmp_path / "safe_pii_audit.html").read_text(encoding="utf-8")
        self.assertIn(f"Showing {shown} of 25 model groups", page)
        labels = re.findall(r"id='sec-insights-hp-tab-m\d+'[^>]*>([^<]+)</button>", page)
        self.assertEqual(len(labels), shown)
        self.assertEqual(labels[0], "large (2/4)")
        self.assertEqual("Increase --insight-retention-cap" in page, cap == 2)

    def test_small_retention_cap(self):
        self._check_tab_coverage(2, 1)

    def test_model_group_limit(self):
        self._check_tab_coverage(100, 16)


if __name__ == "__main__":
    unittest.main()
