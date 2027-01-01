import json
import os
import subprocess
import sys
import tempfile
import unittest
from functools import partialmethod
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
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


class TestVerifyBadCaseExport(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)

    def test_valid_inline_bom_sidecar_null_and_dup_empty_ids(self):
        p1 = _run(
            "--input", str(_w(self.tmp_path / "in.jsonl", [_row("none", {"h": "ok"})], True)), "--require-insight"
        )
        self.assertEqual(p1.returncode, 0)
        self.assertEqual(p1.stderr, "")
        self.assertIn("OK:", p1.stdout)
        self.assertIn("checked 1 row(s)", p1.stdout)
        mp = _w(self.tmp_path / "p.json", [{"id": "r1", "__dj__meta__": None, "__dj__stats__": None}], True)
        _w(self.tmp_path / "p_stats.jsonl", [_row("high_precision", '{"h":"ok"}', "r1", False)], True)
        p2 = _run("--input", str(mp), "--require-insight")
        self.assertEqual(p2.returncode, 0)
        self.assertIn("OK:", p2.stdout)
        self.assertIn("p_stats.jsonl", p2.stdout)
        dup = _w(self.tmp_path / "dup.jsonl", [{"id": "d1"}, {"id": "d1"}, {"id": ""}])
        _w(self.tmp_path / "dup_stats.jsonl", [_row(rid=r, main=False) for r in ("d1", "d1", "")])
        self.assertEqual(_run("--input", str(dup)).stdout.count("checked 3 row(s)"), 1)

    def _check_cli_failure(self, name, rows, extra, want_rc, err):
        p = self.tmp_path / f"{name}.jsonl"
        if rows is not None:
            _w(p, rows)
        proc = _run("--input", str(p), *extra)
        self.assertEqual(proc.returncode, want_rc)
        self.assertEqual(proc.stdout, "")
        self.assertIn(err, proc.stderr)

    test_cli_missing_file = partialmethod(_check_cli_failure, "missing_file", None, [], 2, "not found")
    test_cli_neg_min_rows = partialmethod(
        _check_cli_failure, "neg_min_rows", [_row()], ["--min-rows", "-1"], 2, "--min-rows"
    )
    test_cli_min_rows_short = partialmethod(
        _check_cli_failure, "min_rows_short", [_row()], ["--min-rows", "3"], 3, "expected at least 3"
    )
    test_cli_empty_file = partialmethod(_check_cli_failure, "empty_file", ["", ""], [], 3, "expected at least 1")
    test_cli_missing_fields = partialmethod(
        _check_cli_failure,
        "missing_fields",
        [{"id": "r1", "__dj__meta__": {"agent_request_model": "m"}}],
        [],
        4,
        "agent_bad_case_tier",
    )
    test_cli_null_tier = partialmethod(_check_cli_failure, "null_tier", [_row(None)], [], 4, "agent_bad_case_tier")
    test_cli_blank_tier_empty_str_ins = partialmethod(
        _check_cli_failure,
        "blank_tier_empty_str_ins",
        [_row("  ", "{}")],
        ["--require-insight"],
        4,
        "agent_insight_llm",
    )
    test_cli_empty_dict_ins = partialmethod(
        _check_cli_failure, "empty_dict_ins", [_row("none", {})], ["--require-insight"], 4, "agent_insight_llm"
    )
    test_cli_corrupt_mixed = partialmethod(
        _check_cli_failure,
        "corrupt_mixed",
        ["{bad1", "{bad2", _row("none", {})],
        ["--require-insight"],
        4,
        "line 1: invalid JSON",
    )
    test_cli_corrupt_no_insight = partialmethod(
        _check_cli_failure, "corrupt_no_insight", ["{bad1", _row()], [], 4, "line 1: invalid JSON"
    )
    test_cli_all_corrupt = partialmethod(
        _check_cli_failure, "all_corrupt", ["{bad1", "{bad2"], [], 4, "line 2: invalid JSON"
    )
    test_cli_null_meta_no_sidecar = partialmethod(
        _check_cli_failure, "null_meta_no_sidecar", [{"id": "r1", "__dj__meta__": None}], [], 4, "missing __dj__meta__"
    )

    def _check_sidecar_failure(self, main_rows, stats_rows, err):
        mp = _w(self.tmp_path / "shifted.jsonl", main_rows)
        _w(self.tmp_path / "shifted_stats.jsonl", stats_rows)
        proc = _run("--input", str(mp))
        self.assertEqual(proc.returncode, 4)
        self.assertEqual(proc.stdout, "")
        self.assertIn(err, proc.stderr)

    test_malformed_stats = partialmethod(
        _check_sidecar_failure, [{"id": "r1"}, {"id": "r2"}], ["{bad_stats", _row(main=False)], "shifted_stats.jsonl"
    )
    test_short_stats = partialmethod(_check_sidecar_failure, [{"id": "r1"}, {"id": "r2"}], [_row(main=False)], "line 2")
    test_blank_stats = partialmethod(_check_sidecar_failure, [{"id": "r1"}], ["", _row(main=False)], "blank line")
    test_extra_stats = partialmethod(
        _check_sidecar_failure, [{"id": "r1"}], [_row(main=False), _row(main=False)], "extra row"
    )
    test_mismatched_stats_id = partialmethod(
        _check_sidecar_failure, [{"id": "r1"}], [_row(rid="r9", main=False)], "agent_request_id mismatch"
    )
    test_duplicate_id_mismatch = partialmethod(
        _check_sidecar_failure,
        [{"id": "d1"}, {"id": "d1"}],
        [_row(rid="d1", main=False), _row(rid="d9", main=False)],
        "id mismatch",
    )

    def test_cli_multi_input_partial_failure_and_all_ok(self):
        good, bad = _w(self.tmp_path / "good.jsonl", [_row()]), _w(self.tmp_path / "bad.jsonl", [{"id": "r2"}])
        p = _run("--input", str(good), "--input", str(bad))
        self.assertEqual(p.returncode, 4)
        self.assertEqual(p.stdout, "")
        self.assertIn("bad.jsonl", p.stderr)
        self.assertEqual(_run("--input", str(good), "--input", str(good)).stdout.count("OK:"), 2)


if __name__ == "__main__":
    unittest.main()
