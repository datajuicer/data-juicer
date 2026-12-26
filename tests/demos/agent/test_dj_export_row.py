import json
import sys
from pathlib import Path

import pytest
from datasets import Dataset

from data_juicer.core.exporter import Exporter

_SCRIPTS = str(Path(__file__).resolve().parents[3] / "demos" / "agent" / "scripts")
_SCRIPTS in sys.path or sys.path.insert(0, _SCRIPTS)
import dj_export_row as MOD  # noqa: E402


def _s(rid=None, tier="none"):
    return json.dumps({"__dj__meta__": {"agent_bad_case_tier": tier, **({"agent_request_id": rid} if rid else {})}})


def _pair(tmp_path, main_lines, stats_lines, name="e.jsonl"):
    mp, sp = tmp_path / name, tmp_path / f"{Path(name).stem}_stats.jsonl"
    for p, ls in ((mp, main_lines), (sp, stats_lines)):
        p.write_text("\n".join(ls) + ("\n" if ls else ""), encoding="utf-8")
    return mp


M1, M2, M3 = '{"id":"r1"}', '{"id":"r2"}', '{"id":"r3"}'


def test_infer_stats_path_and_exporter_roundtrip(tmp_path):
    for p, w in (("/a/x.jsonl", "/a/x_stats.jsonl"), ("/a/x.json", "/a/x_stats.jsonl"), ("/d/p", "/d/p_stats.jsonl")):
        assert MOD.infer_stats_jsonl_path(p) == w
    ds = Dataset.from_list([{"id": "r1", "__dj__meta__": {"agent_bad_case_tier": "none"}, "__dj__stats__": {"n": 2}}])
    for name in ("out.jsonl", "out.json"):
        out = str(tmp_path / name)
        Exporter(out, keep_stats_in_res_ds=False, export_stats=True, num_proc=1, export_in_parallel=False).export(ds)
        assert Path(MOD.infer_stats_jsonl_path(out)).is_file()
    assert [(i, MOD.get_dj_stats(r)["n"]) for i, r in MOD.iter_merged_export_rows(f"{tmp_path}/out.jsonl")] == [(1, 2)]
    mp = _pair(tmp_path, [M1], [_s("r1", "watchlist")], name="ld.json")
    assert MOD.get_dj_meta(next(MOD.iter_merged_export_rows(str(mp)))[1])["agent_bad_case_tier"] == "watchlist"


@pytest.mark.parametrize("key", ["request_id", "trace_id", "id"])
def test_request_id_precedence_matches_default_dialog_mapper(tmp_path, key):
    rows = [json.dumps({key: rid, "agent_request_id": "run"}) for rid in ("r1", "r2")]
    path = str(_pair(tmp_path, rows, [_s("r1"), _s("r2")]))
    assert len(list(MOD.iter_merged_export_rows(path))) == 2

    _pair(tmp_path, rows, [_s("r2"), _s("r1")])
    with pytest.raises(ValueError, match="line 1: agent_request_id mismatch"):
        list(MOD.iter_merged_export_rows(path))


@pytest.mark.parametrize("sidecar", [False, True])
def test_stringified_insight_preserves_headline_and_priority(tmp_path, sidecar):
    insight = {"headline": "Review this case", "human_review_priority": "P0"}
    meta = {"agent_request_id": "r1", "agent_insight_llm": json.dumps(insight)}
    record = json.dumps({"__dj__meta__": meta})
    if sidecar:
        path = _pair(tmp_path, [M1], [record])
    else:
        path = tmp_path / "inline.jsonl"
        path.write_text(record + "\n", encoding="utf-8")
    _, row = next(MOD.iter_merged_export_rows(str(path)))
    assert MOD.get_dj_meta(row)["agent_insight_llm"] == insight
    assert row["__dj__meta__"] == meta


def test_utf8_bom_solo_and_both_sides(tmp_path):
    b, nl = "\ufeff", "\n"
    r1, r2 = {"id": "r1", "__dj__meta__": {"agent_bad_case_tier": "high_precision"}}, {"id": "r2"}
    solo = tmp_path / "bom_solo.jsonl"
    solo.write_text(f"{b}{json.dumps(r1)}{nl}{json.dumps(r2)}{nl}", encoding="utf-8")
    assert list(MOD.iter_jsonl_lines(str(solo))) == list(MOD.iter_merged_export_rows(str(solo))) == [(1, r1), (2, r2)]
    assert list(MOD.iter_merged_export_rows_strict(str(solo))) == [(1, r1, None), (2, r2, None)]
    for i, (mb, sb, blk) in enumerate([(b, "", ""), ("", b, ""), (b, b, ""), (b, b, nl)]):
        mp = _pair(tmp_path, [mb + blk + M1, M2], [sb + blk + _s("r1", "high_precision"), _s("r2")], f"b{i}")
        got, off = list(MOD.iter_merged_export_rows(str(mp))), (2 if blk else 1)
        assert [(ln, MOD.get_dj_meta(r)["agent_request_id"]) for ln, r in got] == [(off, "r1"), (off + 1, "r2")]


def test_merge_backfills_null_and_preserves_existing(tmp_path):
    hp, ppl = {"agent_bad_case_tier": "high_precision"}, {"perplexity": 9.0}
    stats = {"__dj__meta__": hp, "__dj__stats__": json.dumps(ppl)}
    for k in ("__dj__meta__", "__dj__stats__"):
        for val in (None, "", {}, "{}"):
            assert MOD.merge_main_with_stats_line({k: val}, stats) == {"__dj__meta__": hp, "__dj__stats__": ppl}
    ex = {"id": "r2", "__dj__meta__": {"agent_bad_case_tier": "watchlist"}}
    assert MOD.merge_main_with_stats_line(ex, stats) == {**ex, "__dj__stats__": ppl}
    assert MOD.merge_main_with_stats_line(ex, ["bad"]) == ex
    mp = _pair(tmp_path, ['{"id":"r1","__dj__meta__":null,"__dj__stats__":null}'], [json.dumps(stats)])
    r = next(MOD.iter_merged_export_rows(str(mp)))[1]
    assert MOD.get_dj_meta(r) == hp and MOD.get_dj_stats(r) == ppl


def test_aligned_blanks_and_empty_pair(tmp_path):
    rows = list(MOD.iter_merged_export_rows(str(_pair(tmp_path, [M1, "", M3, ""], [_s("r1"), "", _s("r3")]))))
    assert [(i, MOD.get_dj_meta(r)["agent_request_id"]) for i, r in rows] == [(1, "r1"), (3, "r3")]
    assert [i for i, _ in MOD.iter_merged_export_rows(str(_pair(tmp_path, [M1], [_s("r1"), ""])))] == [1]
    assert list(MOD.iter_merged_export_rows(str(_pair(tmp_path, [], [])))) == []


@pytest.mark.parametrize(
    "main_lines,stats_lines,err",
    [
        ([M1, M2], ["", _s("r1"), _s("r2")], "blank line"),
        ([M1, "", M3], [_s("r1"), _s("r2"), _s("r3")], "blank line"),
        ([M1, M2], ["{bad", _s("r1"), _s("r2")], "invalid JSON"),
        ([M1, "{bad", M3], [_s("r1"), _s("r2"), _s("r3")], "invalid JSON"),
        ([M1, M2], [_s("r1")], "ended early"),
        ([M1], [], "ended early"),
        ([M1], [_s("r1"), _s("r2")], "extra row"),
        ([M1], [_s("r1"), "", _s("r2")], "extra row"),
        ([], [_s("r1")], "extra row"),
        ([M1], ["null"], "root must be object"),
        (["null"], [_s("r1")], "root must be object"),
        ([M1, M2], [_s("r1"), _s("r9")], "id mismatch"),
        (['{"id":"dup"}', '{"id":"dup"}'], [_s("dup"), _s("other")], "id mismatch"),
        (['{"id":0}'], [_s("1")], "id mismatch"),
        (['{"id":"x","request_id":"r1"}', '{"id":"y","trace_id":"t2"}'], [_s("r1"), _s("t9")], "id mismatch"),
        (['{"id":"r1","__dj__meta__":{"agent_request_id":"r1"}}'], [_s("r9")], "id mismatch"),
    ],
)
def test_paired_alignment_errors_raise(tmp_path, main_lines, stats_lines, err):
    mp = _pair(tmp_path, main_lines, stats_lines)
    with pytest.raises(ValueError, match=err):
        for _ in MOD.iter_merged_export_rows(str(mp)):
            pass
    if stats_lines and stats_lines[0].startswith("{bad"):
        s = list(MOD.iter_merged_export_rows_strict(str(mp)))
        assert len(s) == 1 and s[0][1] is None and err in (s[0][2] or "")


def test_duplicate_empty_zero_bool_and_missing_ids(tmp_path):
    ids = ["dup", "dup", "", "  ", None, True, 0, None]
    tiers = ["high_precision", "none", "none", "none", "none", "none", "watchlist", "none"]
    mains = [json.dumps({"id": x} if i < 7 else {}) for i, x in enumerate(ids)]
    stats = [_s(r, t) for r, t in zip(["dup", "dup", "", "r4", None, "r6", "0", "r8"], tiers)]
    got = list(MOD.iter_merged_export_rows(str(_pair(tmp_path, mains, stats))))
    assert [(ln, MOD.get_dj_meta(r)["agent_bad_case_tier"]) for ln, r in got] == list(enumerate(tiers, 1))


def test_no_sidecar_legacy_lenient_vs_strict(tmp_path):
    p = tmp_path / "solo.jsonl"
    p.write_text(f"{M1}\n\n{{bad\nnull\n{M2}\n", encoding="utf-8")
    assert list(MOD.iter_merged_export_rows(str(p))) == [(1, {"id": "r1"}), (4, None), (5, {"id": "r2"})]
    strict = list(MOD.iter_merged_export_rows_strict(str(p)))
    assert [(i, r) for i, r, _ in strict] == [(1, {"id": "r1"}), (3, None), (4, None), (5, {"id": "r2"})]
    assert "invalid JSON" in (strict[1][2] or "") and "root must be object" in (strict[2][2] or "")
