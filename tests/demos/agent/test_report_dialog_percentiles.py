"""Check dialogue quantiles in the generated HTML, without charts or an LLM."""

import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[3] / "demos" / "agent" / "scripts" / "generate_bad_case_report.py"


class TestReportDialogPercentiles(unittest.TestCase):
    def token_summary(self, tokens, *options):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "processed.jsonl"
            output = Path(tmp) / "report.html"
            source.write_text(
                "".join(json.dumps({"__dj__meta__": {"total_tokens": n}}) + "\n" for n in tokens),
                encoding="utf-8",
            )
            result = subprocess.run(
                [
                    sys.executable,
                    _SCRIPT,
                    "--input",
                    source,
                    "--output",
                    output,
                    "--report-lang",
                    "en",
                    "--report-pii-variants",
                    "safe",
                    "--no-charts",
                    "--drilldown-limit",
                    "0",
                    "--sample-headlines",
                    "0",
                    *options,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            html = output.read_text(encoding="utf-8")
        section = html.split("id='sec-dialog-metrics'>", 1)[1].split("</section>", 1)[0]
        cells = re.findall(r"<td>([^<]*)</td>", section)
        self.assertTrue(cells[0].startswith("total_tokens"))
        return [float(value) for value in cells[1:]]

    def test_streaming_two_rows(self):
        # n, min, max, mean, median, p90 using linear interpolation.
        self.assertEqual(self.token_summary([110, 10]), [2, 10, 110, 60, 60, 100])

    def test_eager_even_sample(self):
        summary = self.token_summary([40, 10, 30, 20], "--eager-load-all-rows")
        self.assertEqual(summary, [4, 10, 40, 25, 25, 37])

    def test_single_row(self):
        self.assertEqual(self.token_summary([42]), [1, 42, 42, 42, 42, 42])
