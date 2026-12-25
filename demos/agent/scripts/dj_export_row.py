"""Helpers for Data-Juicer jsonl exports.

Main ``processed.jsonl`` often omits ``__dj__meta__`` / ``__dj__stats__``
when ``keep_stats_in_res_ds: false``; they go to ``processed_stats.jsonl``.
Resolves meta/stats from either shape and can merge main + stats lines.
"""

from __future__ import annotations

import json
import os
from typing import Any, Dict, Iterator, Optional, Tuple

# Match data_juicer.utils.constant.Fields (no package import in demos scripts)
DJ_META = "__dj__meta__"
DJ_STATS = "__dj__stats__"
# Follow AgentDialogNormalizeMapper defaults before trying the extra top-level alias.
_REQUEST_ID_KEYS = ("request_id", "trace_id", "id", "agent_request_id")


def _parse_if_string(val: Any) -> Any:
    if isinstance(val, str):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def get_dj_meta(row: Dict[str, Any]) -> Dict[str, Any]:
    for key in (DJ_META, "meta"):
        m = row.get(key)
        m = _parse_if_string(m)
        if isinstance(m, dict):
            insight = m.get("agent_insight_llm")
            if isinstance(insight, str):
                parsed = _parse_if_string(insight)
                if isinstance(parsed, dict):
                    return {**m, "agent_insight_llm": parsed}
            return m
    return {}


def get_dj_stats(row: Dict[str, Any]) -> Dict[str, Any]:
    for key in (DJ_STATS, "stats"):
        s = row.get(key)
        s = _parse_if_string(s)
        if isinstance(s, dict):
            return s
    return {}


def infer_stats_jsonl_path(main_export_path: str) -> str:
    """``foo.jsonl`` -> ``foo_stats.jsonl`` (Data-Juicer exporter)."""
    return f"{os.path.splitext(main_export_path)[0]}_stats.jsonl"


def merge_main_with_stats_line(
    main_row: Dict[str, Any],
    stats_row: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Copy ``__dj__meta__`` / ``__dj__stats__`` from stats line if main lacks a populated dict."""
    if not isinstance(main_row, dict) or not isinstance(stats_row, dict) or not stats_row:
        return main_row
    out = dict(main_row)
    for key in (DJ_META, DJ_STATS):
        if key in stats_row and not (isinstance(ex := _parse_if_string(out.get(key)), dict) and ex):
            val = _parse_if_string(stats_row[key])
            out[key] = val if isinstance(val, dict) else {}
    return out


def _extract_request_id(row: Dict[str, Any], meta: Optional[Dict[str, Any]] = None) -> Optional[str]:
    meta = get_dj_meta(row) if meta is None else meta
    for val in (meta.get("agent_request_id"), *(row.get(k) for k in _REQUEST_ID_KEYS)):
        if not isinstance(val, bool) and isinstance(val, (str, int)) and str(val).strip():
            return str(val).strip()
    return None


def _parse_json_object(text: str, line_no: int, source: str = "") -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    where = f" in {source}" if source else ""
    try:
        obj = json.loads(text)
    except json.JSONDecodeError as exc:
        return None, f"line {line_no}: invalid JSON{where}: {exc}"
    if not isinstance(obj, dict):
        return None, f"line {line_no}: root must be object{where}"
    return obj, None


def iter_jsonl_lines(path: str) -> Iterator[Tuple[int, Dict[str, Any]]]:
    with open(path, encoding="utf-8-sig") as f:
        for i, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield i, json.loads(line)
            except json.JSONDecodeError:
                continue


def _iter_merged_pairs(
    main_path: str, stats_path: str
) -> Iterator[Tuple[int, Optional[Dict[str, Any]], Optional[str], bool]]:
    """Pair main and sibling stats JSONL strictly by 1-based physical line number."""
    main_name, stats_name = os.path.basename(main_path), os.path.basename(stats_path)
    with open(main_path, encoding="utf-8-sig") as fm, open(stats_path, encoding="utf-8-sig") as fs:
        line_no = 0
        while True:
            raw_main, raw_stats = fm.readline(), fs.readline()
            if not raw_main and not raw_stats:
                return
            line_no += 1

            if not raw_main or not raw_stats:
                f, cur = (fs, raw_stats) if not raw_main else (fm, raw_main)
                bad = line_no if cur.strip() else next((line_no + n for n, s in enumerate(f, 1) if s.strip()), None)
                if bad is not None:
                    why = "extra row" if not raw_main else "stats ended early"
                    yield bad, None, f"line {bad}: {why} ({stats_name!r})", True
                return

            l1, l2 = raw_main.strip(), raw_stats.strip()
            if not l1 and not l2:
                continue
            if not l1 or not l2:
                blank_side, other_side = (main_name, stats_name) if not l1 else (stats_name, main_name)
                msg = f"line {line_no}: blank line mismatch ({blank_side!r} blank, {other_side!r} non-empty)"
                yield line_no, None, msg, True
                return

            main, main_err = _parse_json_object(l1, line_no)
            stats_row, stats_err = _parse_json_object(l2, line_no, stats_name)
            if stats_err or stats_row is None:
                yield line_no, None, main_err or stats_err, True
                return
            if main_err or main is None:
                yield line_no, None, main_err, False
                continue

            main_rid = _extract_request_id(main, get_dj_meta(main))
            stats_rid = _extract_request_id(stats_row, get_dj_meta(stats_row))
            if main_rid and stats_rid and main_rid != stats_rid:
                msg = f"line {line_no}: agent_request_id mismatch ({main_rid!r} != {stats_rid!r} in {stats_name!r})"
                yield line_no, None, msg, True
                return

            yield line_no, merge_main_with_stats_line(main, stats_row), None, False


def iter_merged_export_rows(main_path: str) -> Iterator[Tuple[int, Dict[str, Any]]]:
    """Yield ``(line_no, row)``; merge sibling ``*_stats.jsonl`` strictly when present."""
    stats_path = infer_stats_jsonl_path(main_path)
    if not os.path.isfile(stats_path):
        yield from iter_jsonl_lines(main_path)
        return

    for line_no, merged, err, _fatal in _iter_merged_pairs(main_path, stats_path):
        if err is not None:
            raise ValueError(f"{main_path}: {err}")
        yield line_no, merged


def iter_merged_export_rows_strict(main_path: str) -> Iterator[Tuple[int, Optional[Dict[str, Any]], Optional[str]]]:
    """Yield ``(line_no, row, error)``; report malformed/misaligned lines for validation."""
    stats_path = infer_stats_jsonl_path(main_path)
    if not os.path.isfile(stats_path):
        with open(main_path, encoding="utf-8-sig") as f:
            for line_no, line in enumerate(f, start=1):
                if line.strip():
                    yield line_no, *_parse_json_object(line.strip(), line_no)
        return

    for line_no, merged, err, fatal in _iter_merged_pairs(main_path, stats_path):
        yield line_no, merged, err
        if err is not None and fatal:
            return
