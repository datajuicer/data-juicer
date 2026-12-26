"""Check the optional human review priority breakdown on real CSV output."""

import csv
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "demos" / "agent" / "scripts" / "analyze_bad_case_cohorts.py"


def case(priority, model="a"):
    meta = {"agent_request_model": model, "agent_pt": "20250101", "agent_bad_case_tier": "watchlist"}
    if priority is not None:
        meta["agent_insight_llm"] = {"human_review_priority": priority}
    return meta


class TestCohortPriority(unittest.TestCase):
    def cohort_csv(self, cases, *options, sidecar=False):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "input.jsonl"
            output = Path(tmp) / "cohorts.csv"
            metadata = source
            if sidecar:
                source.write_text("{}\n" * len(cases), encoding="utf-8")
                metadata = Path(tmp) / "input_stats.jsonl"
            metadata.write_text("".join(json.dumps({"__dj__meta__": m}) + "\n" for m in cases), encoding="utf-8")
            original = (source.read_bytes(), metadata.read_bytes())
            result = subprocess.run(
                [sys.executable, _SCRIPT, "--input", source, "--out-csv", output, *options],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual((source.read_bytes(), metadata.read_bytes()), original)
            with output.open(encoding="utf-8", newline="") as handle:
                return list(csv.reader(handle))

    def priority_rows(self, cases, **kwargs):
        header, *rows = self.cohort_csv(cases, "--pandas-priority", **kwargs)
        self.assertEqual(header, ["model", "pt", "tier", "priority", "count"])
        self.assertEqual(len({tuple(r[:-1]) for r in rows}), len(rows))
        self.assertEqual(sum(int(r[-1]) for r in rows), len(cases))
        return rows

    def test_priority_counts_include_unscored_rows(self):
        cases = [case("P0"), case("P3"), case("P0"), case(None), case("P0", "b")]
        self.assertEqual(
            self.priority_rows(cases),
            [
                ["a", "20250101", "watchlist", "P0", "2"],
                ["a", "20250101", "watchlist", "P3", "1"],
                ["a", "20250101", "watchlist", "", "1"],
                ["b", "20250101", "watchlist", "P0", "1"],
            ],
        )

    def test_blank_and_missing_priorities_share_one_group(self):
        cases = [case(p) for p in ("P3", None, "", " p0 ", "  ", "p0", "P0", "P2", "P1")]
        cases.append({**case(None), "agent_insight_llm": {"human_review_priority": None}})
        rows = self.priority_rows(cases)
        self.assertEqual([r[3:] for r in rows], [["P0", "3"], ["P1", "1"], ["P2", "1"], ["P3", "1"], ["", "4"]])

    def check_serialized_insights(self, sidecar):
        cases = [case(p) for p in ("P3", "P0", None, "P0")]
        for meta in cases:
            if "agent_insight_llm" in meta:
                meta["agent_insight_llm"] = json.dumps(meta["agent_insight_llm"])
        rows = self.priority_rows(cases, sidecar=sidecar)
        self.assertEqual([r[3:] for r in rows], [["P0", "2"], ["P3", "1"], ["", "1"]])

    def test_serialized_insights_in_main(self):
        self.check_serialized_insights(sidecar=False)

    def test_serialized_insights_in_stats(self):
        self.check_serialized_insights(sidecar=True)

    def test_non_object_insights_and_non_string_priorities_are_unscored(self):
        cases = [case(p) for p in ([], {}, False, 1)]
        cases.extend({**case(None), "agent_insight_llm": value} for value in ("bad json", "[]", None))
        self.assertEqual(self.priority_rows(cases), [["a", "20250101", "watchlist", "", "7"]])

    def test_group_keys_match_csv_spelling(self):
        cases = [{**case("P1"), "agent_request_model": m, "agent_pt": pt} for m, pt in (("", 0), (None, "0"))]
        self.assertEqual(self.priority_rows(cases), [["", "0", "watchlist", "P1", "2"]])

    def test_priority_empty_selection_keeps_header(self):
        self.assertEqual(
            self.cohort_csv([case("P0")], "--pandas-priority", "--limit", "0"),
            [["model", "pt", "tier", "priority", "count"]],
        )

    def test_default_csv_still_groups_by_tier(self):
        header, *rows = self.cohort_csv([case("P0"), case("P3"), case("P0"), case(None), case("P0", "b")])
        self.assertEqual(header, ["agent_request_model", "agent_pt", "tier", "count", "top_signal_codes"])
        self.assertIn(["a", "20250101", "watchlist", "4", ""], rows)
        self.assertIn(["b", "20250101", "watchlist", "1", ""], rows)
