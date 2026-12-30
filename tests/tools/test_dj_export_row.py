import importlib.util
import json
import tempfile
import unittest
from functools import partialmethod
from pathlib import Path

from datasets import Dataset

from data_juicer.core.exporter import Exporter

_SCRIPT = Path(__file__).resolve().parents[2] / "demos/agent/scripts/dj_export_row.py"
_SPEC = importlib.util.spec_from_file_location("dj_export_row", _SCRIPT)
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)


def _s(rid=None, tier="none"):
    return json.dumps({"__dj__meta__": {"agent_bad_case_tier": tier, **({"agent_request_id": rid} if rid else {})}})


def _pair(tmp_path, main_lines, stats_lines, name="e.jsonl"):
    mp, sp = tmp_path / name, tmp_path / f"{Path(name).stem}_stats.jsonl"
    for p, ls in ((mp, main_lines), (sp, stats_lines)):
        p.write_text("\n".join(ls) + ("\n" if ls else ""), encoding="utf-8")
    return mp


M1, M2, M3 = '{"id":"r1"}', '{"id":"r2"}', '{"id":"r3"}'


class TestDjExportRow(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)

    def test_infer_stats_path_and_exporter_roundtrip(self):
        for p, w in (
            ("/a/x.jsonl", "/a/x_stats.jsonl"),
            ("/a/x.json", "/a/x_stats.jsonl"),
            ("/d/p", "/d/p_stats.jsonl"),
        ):
            self.assertEqual(MOD.infer_stats_jsonl_path(p), w)
        ds = Dataset.from_list(
            [{"id": "r1", "__dj__meta__": {"agent_bad_case_tier": "none"}, "__dj__stats__": {"n": 2}}]
        )
        for name in ("out.jsonl", "out.json"):
            out = str(self.tmp_path / name)
            Exporter(out, keep_stats_in_res_ds=False, export_stats=True, num_proc=1, export_in_parallel=False).export(
                ds
            )
            self.assertTrue(Path(MOD.infer_stats_jsonl_path(out)).is_file())
        self.assertEqual(
            [(i, MOD.get_dj_stats(r)["n"]) for i, r in MOD.iter_merged_export_rows(f"{self.tmp_path}/out.jsonl")],
            [(1, 2)],
        )
        mp = _pair(self.tmp_path, [M1], [_s("r1", "watchlist")], name="ld.json")
        self.assertEqual(
            MOD.get_dj_meta(next(MOD.iter_merged_export_rows(str(mp)))[1])["agent_bad_case_tier"], "watchlist"
        )

    def _check_id_precedence(self, key):
        rows = [json.dumps({key: rid, "agent_request_id": "run"}) for rid in ("r1", "r2")]
        path = str(_pair(self.tmp_path, rows, [_s("r1"), _s("r2")]))
        self.assertEqual(len(list(MOD.iter_merged_export_rows(path))), 2)

        _pair(self.tmp_path, rows, [_s("r2"), _s("r1")])
        with self.assertRaisesRegex(ValueError, "line 1: agent_request_id mismatch"):
            list(MOD.iter_merged_export_rows(path))

    test_request_id_precedence = partialmethod(_check_id_precedence, "request_id")
    test_trace_id_precedence = partialmethod(_check_id_precedence, "trace_id")
    test_id_precedence = partialmethod(_check_id_precedence, "id")

    def _check_stringified_insight(self, sidecar):
        insight = {"headline": "Review this case", "human_review_priority": "P0"}
        meta = {"agent_request_id": "r1", "agent_insight_llm": json.dumps(insight)}
        record = json.dumps({"__dj__meta__": meta})
        if sidecar:
            path = _pair(self.tmp_path, [M1], [record])
        else:
            path = self.tmp_path / "inline.jsonl"
            path.write_text(record + "\n", encoding="utf-8")
        _, row = next(MOD.iter_merged_export_rows(str(path)))
        self.assertEqual(MOD.get_dj_meta(row)["agent_insight_llm"], insight)
        self.assertEqual(row["__dj__meta__"], meta)

    test_inline_stringified_insight = partialmethod(_check_stringified_insight, False)
    test_sidecar_stringified_insight = partialmethod(_check_stringified_insight, True)

    def test_utf8_bom_solo_and_both_sides(self):
        b, nl = "\ufeff", "\n"
        r1, r2 = {"id": "r1", "__dj__meta__": {"agent_bad_case_tier": "high_precision"}}, {"id": "r2"}
        solo = self.tmp_path / "bom_solo.jsonl"
        solo.write_text(f"{b}{json.dumps(r1)}{nl}{json.dumps(r2)}{nl}", encoding="utf-8")
        inline = list(MOD.iter_jsonl_lines(str(solo)))
        self.assertEqual(inline, list(MOD.iter_merged_export_rows(str(solo))))
        self.assertEqual(inline, [(1, r1), (2, r2)])
        self.assertEqual(list(MOD.iter_merged_export_rows_strict(str(solo))), [(1, r1, None), (2, r2, None)])
        for i, (mb, sb, blk) in enumerate([(b, "", ""), ("", b, ""), (b, b, ""), (b, b, nl)]):
            mp = _pair(self.tmp_path, [mb + blk + M1, M2], [sb + blk + _s("r1", "high_precision"), _s("r2")], f"b{i}")
            got, off = list(MOD.iter_merged_export_rows(str(mp))), (2 if blk else 1)
            self.assertEqual(
                [(ln, MOD.get_dj_meta(r)["agent_request_id"]) for ln, r in got], [(off, "r1"), (off + 1, "r2")]
            )

    def test_merge_backfills_null_and_preserves_existing(self):
        hp, ppl = {"agent_bad_case_tier": "high_precision"}, {"perplexity": 9.0}
        stats = {"__dj__meta__": hp, "__dj__stats__": json.dumps(ppl)}
        for k in ("__dj__meta__", "__dj__stats__"):
            for val in (None, "", {}, "{}"):
                self.assertEqual(
                    MOD.merge_main_with_stats_line({k: val}, stats), {"__dj__meta__": hp, "__dj__stats__": ppl}
                )
        ex = {"id": "r2", "__dj__meta__": {"agent_bad_case_tier": "watchlist"}}
        self.assertEqual(MOD.merge_main_with_stats_line(ex, stats), {**ex, "__dj__stats__": ppl})
        self.assertEqual(MOD.merge_main_with_stats_line(ex, ["bad"]), ex)
        mp = _pair(self.tmp_path, ['{"id":"r1","__dj__meta__":null,"__dj__stats__":null}'], [json.dumps(stats)])
        r = next(MOD.iter_merged_export_rows(str(mp)))[1]
        self.assertEqual(MOD.get_dj_meta(r), hp)
        self.assertEqual(MOD.get_dj_stats(r), ppl)

    def test_aligned_blanks_and_empty_pair(self):
        rows = list(MOD.iter_merged_export_rows(str(_pair(self.tmp_path, [M1, "", M3, ""], [_s("r1"), "", _s("r3")]))))
        self.assertEqual([(i, MOD.get_dj_meta(r)["agent_request_id"]) for i, r in rows], [(1, "r1"), (3, "r3")])
        self.assertEqual(
            [i for i, _ in MOD.iter_merged_export_rows(str(_pair(self.tmp_path, [M1], [_s("r1"), ""])))], [1]
        )
        self.assertEqual(list(MOD.iter_merged_export_rows(str(_pair(self.tmp_path, [], [])))), [])

    def _check_alignment_error(self, main_lines, stats_lines, err):
        mp = _pair(self.tmp_path, main_lines, stats_lines)
        with self.assertRaisesRegex(ValueError, err):
            for _ in MOD.iter_merged_export_rows(str(mp)):
                pass
        if stats_lines and stats_lines[0].startswith("{bad"):
            s = list(MOD.iter_merged_export_rows_strict(str(mp)))
            self.assertEqual(len(s), 1)
            self.assertIsNone(s[0][1])
            self.assertIn(err, s[0][2] or "")

    test_stats_blank_line = partialmethod(_check_alignment_error, [M1, M2], ["", _s("r1"), _s("r2")], "blank line")
    test_main_blank_line = partialmethod(
        _check_alignment_error, [M1, "", M3], [_s("r1"), _s("r2"), _s("r3")], "blank line"
    )
    test_stats_invalid_json = partialmethod(
        _check_alignment_error, [M1, M2], ["{bad", _s("r1"), _s("r2")], "invalid JSON"
    )
    test_main_invalid_json = partialmethod(
        _check_alignment_error, [M1, "{bad", M3], [_s("r1"), _s("r2"), _s("r3")], "invalid JSON"
    )
    test_stats_early_end = partialmethod(_check_alignment_error, [M1, M2], [_s("r1")], "ended early")
    test_stats_empty = partialmethod(_check_alignment_error, [M1], [], "ended early")
    test_stats_extra_row = partialmethod(_check_alignment_error, [M1], [_s("r1"), _s("r2")], "extra row")
    test_stats_extra_after_blank = partialmethod(_check_alignment_error, [M1], [_s("r1"), "", _s("r2")], "extra row")
    test_stats_extra_with_empty_main = partialmethod(_check_alignment_error, [], [_s("r1")], "extra row")
    test_stats_null_root = partialmethod(_check_alignment_error, [M1], ["null"], "root must be object")
    test_main_null_root = partialmethod(_check_alignment_error, ["null"], [_s("r1")], "root must be object")
    test_different_second_id = partialmethod(_check_alignment_error, [M1, M2], [_s("r1"), _s("r9")], "id mismatch")
    test_duplicate_id_mismatch = partialmethod(
        _check_alignment_error, ['{"id":"dup"}', '{"id":"dup"}'], [_s("dup"), _s("other")], "id mismatch"
    )
    test_numeric_id_mismatch = partialmethod(_check_alignment_error, ['{"id":0}'], [_s("1")], "id mismatch")
    test_trace_id_mismatch = partialmethod(
        _check_alignment_error,
        ['{"id":"x","request_id":"r1"}', '{"id":"y","trace_id":"t2"}'],
        [_s("r1"), _s("t9")],
        "id mismatch",
    )
    test_metadata_id_mismatch = partialmethod(
        _check_alignment_error, ['{"id":"r1","__dj__meta__":{"agent_request_id":"r1"}}'], [_s("r9")], "id mismatch"
    )

    def test_duplicate_empty_zero_bool_and_missing_ids(self):
        ids = ["dup", "dup", "", "  ", None, True, 0, None]
        tiers = ["high_precision", "none", "none", "none", "none", "none", "watchlist", "none"]
        mains = [json.dumps({"id": x} if i < 7 else {}) for i, x in enumerate(ids)]
        stats = [_s(r, t) for r, t in zip(["dup", "dup", "", "r4", None, "r6", "0", "r8"], tiers)]
        got = list(MOD.iter_merged_export_rows(str(_pair(self.tmp_path, mains, stats))))
        self.assertEqual([(ln, MOD.get_dj_meta(r)["agent_bad_case_tier"]) for ln, r in got], list(enumerate(tiers, 1)))

    def test_no_sidecar_legacy_lenient_vs_strict(self):
        p = self.tmp_path / "solo.jsonl"
        p.write_text(f"{M1}\n\n{{bad\nnull\n{M2}\n", encoding="utf-8")
        self.assertEqual(list(MOD.iter_merged_export_rows(str(p))), [(1, {"id": "r1"}), (4, None), (5, {"id": "r2"})])
        strict = list(MOD.iter_merged_export_rows_strict(str(p)))
        self.assertEqual([(i, r) for i, r, _ in strict], [(1, {"id": "r1"}), (3, None), (4, None), (5, {"id": "r2"})])
        self.assertIn("invalid JSON", strict[1][2] or "")
        self.assertIn("root must be object", strict[2][2] or "")


if __name__ == "__main__":
    unittest.main()
