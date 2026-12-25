"""Tests for the calibration script used by agent_bad_case_signal_mapper."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_SCRIPT = Path(__file__).resolve().parents[3] / "demos" / "agent" / "scripts" / "compute_percentile_thresholds.py"


def _row(value, model="m"):
    return {
        "__dj__meta__": {"agent_request_model": model, "total_tokens": value, "agent_total_cost_time_ms": value},
        "__dj__stats__": {"perplexity": value},
    }


class ComputePercentileThresholdsTest(DataJuicerTestCaseBase):
    def run_script(self, rows, *args):
        with tempfile.TemporaryDirectory() as tmp:
            source, output = Path(tmp) / "processed.jsonl", Path(tmp) / "calibration.json"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            args = args or ("--write-calibration", str(output), "--calibration-percentile", "50")
            proc = subprocess.run(
                [sys.executable, str(_SCRIPT), "--input", str(source), *args],
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return json.loads(output.read_text(encoding="utf-8")) if output.exists() else proc.stdout

    def test_invalid_values_do_not_change_thresholds(self):
        rows = [_row(value) for value in (30, "10", 20)]
        expected = self.run_script(rows)
        self.assertEqual(
            expected["default"], {"max_total_tokens": 20, "max_latency_ms": 20, "perplexity_high_threshold": 20.0}
        )
        for value in (None, "", "N/A", "nan", float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(self.run_script([rows[0], _row(value), *rows[1:]]), expected)

    def test_model_without_valid_values_has_no_thresholds(self):
        calibration = self.run_script([_row(10), _row(float("nan"), model="broken")])
        self.assertEqual(list(calibration["by_request_model"]), ["m"])

    def test_report_ignores_invalid_values(self):
        output = self.run_script([_row(10), _row(float("nan")), _row(30)], "--percentiles", "50")
        self.assertIn("total_tokens: n=2, p50=20.0", output)
        self.assertIn("latency_ms: n=2, p50=20.0", output)


if __name__ == "__main__":
    unittest.main()
