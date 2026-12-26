"""Run both HTML and JSONL exporters with a small, mixed report."""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[3]
    / "demos/agent/scripts/generate_bad_case_report.py"
)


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
        meta["pii_llm_suspect"] = {
            "suspected": [{"field": "query", "category": "email"}]
        }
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
    lines = (
        (tmp_path / f"{stem}_drilldown_full.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    return [json.loads(line)["request_id"] for line in lines]


@pytest.mark.parametrize("flagged_first", [True, False])
def test_safe_pool_keeps_eligible_rows_when_high_priority_cases_fill_the_audit_pool(
    tmp_path, flagged_first
):
    flagged = [_row("flagged", i, flagged=True) for i in range(3)]
    clean = [_row("clean", i) for i in range(3)]
    rows = flagged + clean if flagged_first else clean + flagged
    _report(
        tmp_path, rows, "--drill-retention-cap", "2", "--insight-retention-cap", "2"
    )
    assert _ids(tmp_path, "safe") == ["clean_0", "clean_1"]
    assert _ids(tmp_path, "safe_pii_audit") == ["flagged_0", "flagged_1"]
    page = (tmp_path / "safe.html").read_text(encoding="utf-8")
    assert "Headline clean_0" in page
    assert "Headline flagged_" not in page
    assert "<strong>3</strong> rows in this report" in page


@pytest.mark.parametrize("mode", [[], ["--eager-load-all-rows"]])
def test_model_tabs_use_their_own_samples_and_counts(tmp_path, mode):
    rows = [_row(model, i) for model in ("first", "second", "third") for i in range(4)]
    _report(
        tmp_path, rows, "--insight-retention-cap", "10", "--drilldown-limit", "2", *mode
    )
    assert len(_ids(tmp_path, "safe")) == 2
    page = (tmp_path / "safe.html").read_text(encoding="utf-8")
    labels = re.findall(r"id='sec-insights-hp-tab-m\d+'[^>]*>([^<]+)</button>", page)
    assert labels == ["first (2/4)", "second (2/4)", "third (2/4)"]
    assert "Headline third_0" in page
    assert "<strong>2</strong> rows written" in page


@pytest.mark.parametrize("cap, shown", [(2, 1), (100, 16)])
def test_model_tabs_report_coverage_and_prioritize_large_groups(tmp_path, cap, shown):
    rows = [_row(f"small{i:02}", 0) for i in range(24)]
    rows += [_row("large", i, flagged=True) for i in range(4)]
    _report(tmp_path, rows, "--insight-retention-cap", str(cap))
    page = (tmp_path / "safe_pii_audit.html").read_text(encoding="utf-8")
    assert f"Showing {shown} of 25 model groups" in page
    labels = re.findall(r"id='sec-insights-hp-tab-m\d+'[^>]*>([^<]+)</button>", page)
    assert len(labels) == shown
    assert labels[0] == "large (2/4)"
    assert ("Increase --insight-retention-cap" in page) == (cap == 2)
