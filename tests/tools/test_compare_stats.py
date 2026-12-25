import gzip
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from datasets import Dataset

from data_juicer.core.exporter import Exporter
from data_juicer.utils.constant import Fields, StatsKeys

SCRIPT = Path(__file__).resolve().parents[2] / "tools/postprocess/compare_stats.py"


def _loads_strict(text: str):
    return json.loads(text, parse_constant=lambda tok: (_ for _ in ()).throw(ValueError(tok)))


def _load_mod():
    spec = importlib.util.spec_from_file_location("dj_postprocess_compare_stats", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _w(root: Path, name: str, rows, *, gz: bool = False, bom: bool = False) -> Path:
    path = root / name
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    with gzip.open(path, "wb") if gz else path.open("wb") as fh:
        fh.write((b"\xef\xbb\xbf" + payload) if bom else payload)
    return path


def _s(vals: dict) -> dict:
    return {"__dj__stats__": vals}


def _cli(b_paths, c_paths, metrics, *extra: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    b = [str(p) for p in (b_paths if isinstance(b_paths, list) else [b_paths])]
    c = [str(p) for p in (c_paths if isinstance(c_paths, list) else [c_paths])]
    m = metrics if isinstance(metrics, list) else [metrics]
    args = ["--baseline", *b, "--candidate", *c, "--metrics", *m, *extra]
    return subprocess.run([sys.executable, "-B", str(SCRIPT), *args], capture_output=True, text=True, cwd=cwd)


class CompareStatsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = _load_mod()

    def test_real_exporter_stats_jsonl_and_no_sample_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            canaries = ("RAW_SECRET_V1_ALPHA", "RAW_SECRET_V2_BETA", "private-meta-shard")

            def mk(txt, tl, ls, tok, src=None):
                return {
                    "text": txt,
                    Fields.stats: {
                        StatsKeys.text_len: tl,
                        StatsKeys.lang_score: ls,
                        "llm_semantic_usage": {"total_tokens": tok},
                    },
                    **({Fields.meta: {"source": src}} if src else {}),
                }

            exports = {
                "v1": [mk(canaries[0], 100.0, 0.90, 40, canaries[2]), mk("raw sample two", 200.0, 0.80, 60)],
                "v2": [mk(canaries[1], 110.0, 0.88, 45, canaries[2]), mk("raw sample four", 210.0, 0.86, 65)],
            }
            for ver, rows in exports.items():
                exp = Exporter(str(root / ver / "res.jsonl"), num_proc=1, keep_stats_in_res_ds=False, export_stats=True)
                exp.export(Dataset.from_list(rows))
            b_stats, c_stats = root / "v1/res_stats.jsonl", root / "v2/res_stats.jsonl"
            proc = _cli(
                b_stats,
                c_stats,
                [f"__dj__stats__.{StatsKeys.text_len}", StatsKeys.lang_score, "llm_semantic_usage.total_tokens"],
                "--max_abs_diff",
                f"__dj__stats__.{StatsKeys.text_len}=20",
                "llm_semantic_usage.total_tokens=10",
                "--max_coverage_drop",
                f"{StatsKeys.lang_score}=0.05",
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            rep = _loads_strict(proc.stdout)
            self.assertTrue(rep["passed"])
            self.assertAlmostEqual(rep["metrics"][StatsKeys.text_len]["diff"]["mean_diff"], 10.0)
            self.assertAlmostEqual(rep["metrics"]["llm_semantic_usage.total_tokens"]["diff"]["mean_diff"], 5.0)
            for secret in (*canaries, "raw sample two"):
                self.assertNotIn(secret, proc.stdout + proc.stderr)

            p_dir = _cli(root / "v1", c_stats, "text_len")
            self.assertEqual((p_dir.returncode, p_dir.stdout), (2, ""))

    def test_classification_missing_and_field_lookup(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            canary = "SECRET_BAD_VAL_999"
            base = _w(
                r,
                "b_stats.jsonl.gz",
                [_s({"score": 10.0, "a": {"b.c": 5.0}}), _s({"score": 20.0, "a": {"b.c": 7.0}})],
                gz=True,
                bom=True,
            )
            cand = r / "c_stats.jsonl"
            cand.write_text(
                "\n".join(
                    [
                        json.dumps({"text": canary, "__dj__stats__": {"score": 12.0, "a": {"b.c": 9.0}}}),
                        json.dumps({"score": 990.0}),  # absent __dj__stats__ must NOT mix top-level score
                        json.dumps({"__dj__stats__": None}),
                        json.dumps({"__dj__stats__": "CORRUPT"}),
                        json.dumps({"__dj__stats__": [1, 2]}),
                        json.dumps(_s({"score": True})),
                        json.dumps(_s({"score": "42"})),
                        '{"__dj__stats__": {"score": NaN}}',
                        '{"__dj__stats__": {"score": Infinity}}',
                        f'{{"__dj__stats__": {{"score": {10**400}}}}}',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            proc = _cli(base, cand, ["score", "a.b.c"], "--max_coverage_drop", "score=0.5")
            self.assertEqual(proc.returncode, 1, msg=proc.stderr)
            rep = _loads_strict(proc.stdout)
            sc = rep["metrics"]["score"]["candidate"]
            self.assertEqual(
                (sc["total_rows"], sc["valid_count"], sc["missing_count"], sc["invalid_count"], sc["non_finite_count"]),
                (10, 1, 2, 4, 3),
            )
            self.assertAlmostEqual(sc["coverage"], 0.1)
            self.assertAlmostEqual(sc["mean"], 12.0)
            self.assertEqual(rep["metrics"]["a.b.c"]["baseline"]["mean"], 6.0)
            self.assertNotIn(canary, proc.stdout + proc.stderr)

            top1, top2 = _w(r, "t1.jsonl", [{"usage": {"total_tokens": 50}}]), _w(
                r, "t2.jsonl", [{"usage": {"total_tokens": 150}}]
            )
            p_top = _cli(
                [top1, top2], [base, top1, top2], ["__dj__stats__.score", "usage.total_tokens"], "--stats_field", ""
            )
            self.assertEqual(p_top.returncode, 0, msg=p_top.stderr)
            rep_top = _loads_strict(p_top.stdout)
            self.assertEqual(rep_top["candidate"]["total_rows"], 4)
            self.assertAlmostEqual(rep_top["metrics"]["__dj__stats__.score"]["candidate"]["mean"], 15.0)
            self.assertAlmostEqual(rep_top["metrics"]["usage.total_tokens"]["candidate"]["mean"], 100.0)

    def test_thresholds_and_empty_file_behavior(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            b_f = _w(r, "b.jsonl", [_s({"x": 100.0, "y": 1.0}), _s({"x": 200.0, "y": 1.0})])
            c_drop = _w(r, "c_drop.jsonl", [_s({"x": 100.0}), _s({})])
            empty_raw, empty_gz = r / "empty.jsonl", r / "empty_valid.jsonl.gz"
            empty_raw.write_bytes(b"")
            empty_gz.write_bytes(gzip.compress(b""))
            z_f, eps_f, eps2_f = (
                _w(r, "z.jsonl", [_s({"x": 0.0})]),
                _w(r, "e1.jsonl", [_s({"x": 9e-13})]),
                _w(r, "e2.jsonl", [_s({"x": 2e-12})]),
            )
            d85, d90 = _w(r, "d85.jsonl", [_s({"x": 0.85})]), _w(r, "d90.jsonl", [_s({"x": 0.90})])

            for name, bf, cf, metrics, extra, exp_rc in (
                ("report_only", b_f, c_drop, ["x"], [], 0),
                ("empty_report_only", empty_raw, empty_gz, ["x"], [], 0),
                ("empty_fail_abs", b_f, empty_raw, ["x"], ["--max_abs_diff", "x=1"], 1),
                ("empty_fail_cov", b_f, empty_raw, ["x"], ["--max_coverage_drop", "x=0.1"], 1),
                ("all_missing_fail_abs", b_f, c_drop, ["x", "y"], ["--max_abs_diff", "y=0"], 1),
                ("cov_drop_pass", b_f, c_drop, ["x"], ["--max_coverage_drop", "x=0.5"], 0),
                ("cov_drop_fail", b_f, c_drop, ["x"], ["--max_coverage_drop", "x=0.49"], 1),
                ("cov_improve_pass", c_drop, b_f, ["x"], ["--max_coverage_drop", "x=0"], 0),
                ("abs_zero_pass", z_f, z_f, ["x"], ["--max_abs_diff", "x=0"], 0),
                ("abs_zero_fail_tiny", z_f, eps_f, ["x"], ["--max_abs_diff", "x=0"], 1),
                ("abs_1e12_fail_2e12", z_f, eps2_f, ["x"], ["--max_abs_diff", "x=1e-12"], 1),
                ("abs_ulp_pass", d85, d90, ["x"], ["--max_abs_diff", "x=0.05"], 0),
            ):
                with self.subTest(case=name):
                    proc = _cli(bf, cf, metrics, *extra)
                    self.assertEqual(proc.returncode, exp_rc, msg=f"{name}: {proc.stderr} {proc.stdout}")
                    rep = _loads_strict(proc.stdout)
                    self.assertEqual(rep["passed"], exp_rc == 0)
                    if name == "empty_report_only":
                        self.assertEqual(rep["candidate"]["total_rows"], 0)
                        self.assertIsNone(rep["metrics"]["x"]["candidate"]["coverage"])
                        self.assertIsNone(rep["metrics"]["x"]["candidate"]["mean"])

    def test_extreme_values_and_numerical_accuracy(self):
        m_next = math.nextafter(sys.float_info.max, 0.0)
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            for name, vals in (
                ("neumaier_ovf", [-m_next, -9.9e291, m_next, -2.05e292, -m_next]),
                ("ovf_cancel", [1e308, 1e308, 4e292, -1e308, -1e308]),
                ("comp_precision", [1e15, 1.0]),
                ("subnormals", [5e-324, 5e-324, 5e-324]),
            ):
                with self.subTest(case=name):
                    f = _w(r, f"{name}.jsonl", [_s({"x": v}) for v in vals])
                    proc = _cli(f, f, "x")
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr)
                    got = _loads_strict(proc.stdout)["metrics"]["x"]["baseline"]["mean"]
                    exact = float(sum((Fraction(v) for v in vals), Fraction(0)) / len(vals))
                    self.assertTrue(math.isclose(got, exact, rel_tol=1e-12, abs_tol=0.0), f"{got} vs {exact}")

            neg_m, pos_m = _w(r, "neg_m.jsonl", [_s({"x": -1e308})]), _w(r, "pos_m.jsonl", [_s({"x": 1e308})])
            p_rel = _cli(neg_m, pos_m, "x", "--max_abs_diff", "x=1")
            self.assertEqual(p_rel.returncode, 1, msg=p_rel.stderr)
            rep_rel = _loads_strict(p_rel.stdout)
            self.assertIsNone(rep_rel["metrics"]["x"]["diff"]["mean_diff"])
            self.assertEqual(rep_rel["metrics"]["x"]["diff"]["relative_mean_diff"], 2.0)
            self.assertTrue(any("overflowed" in msg for msg in rep_rel["failures"]))

            tiny, huge = _w(r, "tiny.jsonl", [_s({"x": 1e-300})]), _w(r, "huge.jsonl", [_s({"x": 1e20})])
            p_ovf = _cli(tiny, huge, "x")
            self.assertEqual(p_ovf.returncode, 0, msg=p_ovf.stderr)
            self.assertIsNone(_loads_strict(p_ovf.stdout)["metrics"]["x"]["diff"]["relative_mean_diff"])

    def test_cli_and_api_errors_exit_code_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            r = Path(tmp)
            valid = _w(r, "ok.jsonl", [_s({"x": 1.0})])
            cwd_dir = r / "cwd"
            cwd_dir.mkdir()
            _w(cwd_dir, "unrelated.jsonl", [_s({"x": 123.0})])

            bad_targets = []
            for fname, data in (
                ("unrelated.txt", b"{}"),
                # A gzip header followed by a reserved DEFLATE block type.
                ("corrupt_deflate.jsonl.gz", b"\x1f\x8b\x08" + b"\x00" * 7 + b"\x07"),
                ("z.jsonl.gz", b""),
                ("h.jsonl.gz", b"bad"),
                ("s.jsonl.zst", b"\x28\xb5\x2f\xfd"),
                ("b.jsonl", b'{"text":"SECRET_MALFORMED_888"\n'),
                ("l.jsonl", b"[1]\n"),
                ("u.jsonl", b"\xff\xfe\n"),
            ):
                (r / fname).write_bytes(data)
                bad_targets.append(str(r / fname))
            broken_sym = r / "broken.jsonl"
            broken_sym.symlink_to(r / "missing.jsonl")
            bad_targets += [str(broken_sym), str(cwd_dir), str(r / "nope.jsonl")]

            err_cases = [
                ("empty_path", "", valid, "x", (), cwd_dir),
                ("blank_path", "   ", valid, "x", (), cwd_dir),
                *((f"bad_{i}", t, valid, "x", (), None) for i, t in enumerate(bad_targets)),
                ("dup", valid, valid, "x", ("--max_abs_diff", "x=0", "x=1"), None),
                ("dup_pref", valid, valid, "x", ("--max_abs_diff", "x=0", "__dj__stats__.x=1"), None),
                ("unk_m", valid, valid, "x", ("--max_abs_diff", "typo=1"), None),
                ("bad_syn", valid, valid, "x", ("--max_abs_diff", "x"), None),
                ("neg", valid, valid, "x", ("--max_abs_diff", "x=-1"), None),
                ("nan", valid, valid, "x", ("--max_abs_diff", "x=nan"), None),
                ("inf", valid, valid, "x", ("--max_coverage_drop", "x=1e400"), None),
                ("bad_seg", valid, valid, "a..b", (), None),
                ("blank_sf", valid, valid, "x", ("--stats_field", "   "), None),
                *(
                    (f"rm_{f}", valid, valid, "x", (f"--{f}", "x"), None)
                    for f in ("output", "rule", "denominator", "format")
                ),
            ]
            for name, bf, cf, m, extra, cwd in err_cases:
                with self.subTest(case=name):
                    proc = _cli(bf, cf, m, *extra, cwd=cwd)
                    self.assertEqual((proc.returncode, proc.stdout), (2, ""), msg=f"{name}: {proc.stderr}")
                    self.assertNotIn("SECRET_MALFORMED_888", proc.stderr)

            for bad_kw in ({"max_abs_diff": {"x": 10**400}}, {"max_coverage_drop": {"x": True}}):
                with self.assertRaises(self.mod.StatsInputError):
                    self.mod.compare_stats_files([valid], [valid], ["x"], **bad_kw)


if __name__ == "__main__":
    unittest.main()
