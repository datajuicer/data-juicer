import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

_REPO = Path(__file__).resolve().parents[3]
_VERIFY = _REPO / "demos" / "agent" / "scripts" / "verify_bad_case_export.py"
_OFFLINE = {"PYTHONDONTWRITEBYTECODE": "1", "HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1", "OMP_NUM_THREADS": "1"}


def _run(*args):
    cmd = [sys.executable, "-B", str(_VERIFY), *args]
    return subprocess.run(cmd, cwd=_REPO, env={**os.environ, **_OFFLINE}, capture_output=True, text=True, timeout=60)


def _w(path, rows, bom=False):
    txt = "\n".join(r if isinstance(r, str) else json.dumps(r) for r in rows) + ("\n" if rows else "")
    path.write_text(("\ufeff" if bom else "") + txt, encoding="utf-8")
    return path


def _row(tier="none", ins=None, rid=None, main=True):
    meta = {"agent_bad_case_tier": tier, "agent_bad_case_signals": []}
    meta.update({k: v for k, v in (("agent_request_id", rid), ("agent_insight_llm", ins)) if v is not None})
    return {"id": rid or "r1", "__dj__meta__": meta} if main else {"__dj__meta__": meta}


def test_valid_inline_bom_sidecar_null_and_dup_empty_ids(tmp_path):
    p1 = _run("--input", str(_w(tmp_path / "in.jsonl", [_row("none", {"h": "ok"})], True)), "--require-insight")
    assert p1.returncode == 0 and p1.stderr == "" and "OK:" in p1.stdout and "checked 1 row(s)" in p1.stdout
    mp = _w(tmp_path / "p.json", [{"id": "r1", "__dj__meta__": None, "__dj__stats__": None}], True)
    _w(tmp_path / "p_stats.jsonl", [_row("high_precision", '{"h":"ok"}', "r1", False)], True)
    p2 = _run("--input", str(mp), "--require-insight")
    assert p2.returncode == 0 and "OK:" in p2.stdout and "p_stats.jsonl" in p2.stdout
    dup = _w(tmp_path / "dup.jsonl", [{"id": "d1"}, {"id": "d1"}, {"id": ""}])
    _w(tmp_path / "dup_stats.jsonl", [_row(rid=r, main=False) for r in ("d1", "d1", "")])
    assert _run("--input", str(dup)).stdout.count("checked 3 row(s)") == 1


@pytest.mark.parametrize(
    "name,rows,extra,want_rc,err",
    [
        ("missing_file", None, [], 2, "not found"),
        ("neg_min_rows", [_row()], ["--min-rows", "-1"], 2, "--min-rows"),
        ("min_rows_short", [_row()], ["--min-rows", "3"], 3, "expected at least 3"),
        ("empty_file", ["", ""], [], 3, "expected at least 1"),
        ("missing_fields", [{"id": "r1", "__dj__meta__": {"agent_request_model": "m"}}], [], 4, "agent_bad_case_tier"),
        ("null_tier", [_row(None)], [], 4, "agent_bad_case_tier"),
        ("blank_tier_empty_str_ins", [_row("  ", "{}")], ["--require-insight"], 4, "agent_insight_llm"),
        ("empty_dict_ins", [_row("none", {})], ["--require-insight"], 4, "agent_insight_llm"),
        ("corrupt_mixed", ["{bad1", "{bad2", _row("none", {})], ["--require-insight"], 4, "line 1: invalid JSON"),
        ("corrupt_no_insight", ["{bad1", _row()], [], 4, "line 1: invalid JSON"),
        ("all_corrupt", ["{bad1", "{bad2"], [], 4, "line 2: invalid JSON"),
        ("null_meta_no_sidecar", [{"id": "r1", "__dj__meta__": None}], [], 4, "missing __dj__meta__"),
    ],
)
def test_cli_single_file_failures(tmp_path, name, rows, extra, want_rc, err):
    p = tmp_path / f"{name}.jsonl"
    if rows is not None:
        _w(p, rows)
    proc = _run("--input", str(p), *extra)
    assert proc.returncode == want_rc and proc.stdout == "" and err in proc.stderr


@pytest.mark.parametrize(
    "main_rows,stats_rows,err",
    [
        ([{"id": "r1"}, {"id": "r2"}], ["{bad_stats", _row(main=False)], "shifted_stats.jsonl"),
        ([{"id": "r1"}, {"id": "r2"}], [_row(main=False)], "line 2"),
        ([{"id": "r1"}], ["", _row(main=False)], "blank line"),
        ([{"id": "r1"}], [_row(main=False), _row(main=False)], "extra row"),
        ([{"id": "r1"}], [_row(rid="r9", main=False)], "agent_request_id mismatch"),
        ([{"id": "d1"}, {"id": "d1"}], [_row(rid="d1", main=False), _row(rid="d9", main=False)], "id mismatch"),
    ],
)
def test_cli_sidecar_failures(tmp_path, main_rows, stats_rows, err):
    mp = _w(tmp_path / "shifted.jsonl", main_rows)
    _w(tmp_path / "shifted_stats.jsonl", stats_rows)
    proc = _run("--input", str(mp))
    assert proc.returncode == 4 and proc.stdout == "" and err in proc.stderr


def test_cli_multi_input_partial_failure_and_all_ok(tmp_path):
    good, bad = _w(tmp_path / "good.jsonl", [_row()]), _w(tmp_path / "bad.jsonl", [{"id": "r2"}])
    p = _run("--input", str(good), "--input", str(bad))
    assert p.returncode == 4 and p.stdout == "" and "bad.jsonl" in p.stderr
    assert _run("--input", str(good), "--input", str(good)).stdout.count("OK:") == 2
