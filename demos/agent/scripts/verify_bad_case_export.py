#!/usr/bin/env python3
"""Sanity-check a dj-process jsonl export for bad-case workflow fields.

Reads ``processed.jsonl`` and, if ``meta`` is absent (default export), merges
``processed_stats.jsonl`` line-by-line (Data-Juicer ``keep_stats_in_res_ds: false``).

Exit 0 if checks pass; non-zero if file missing or required keys absent.

Example:
  python demos/agent/scripts/verify_bad_case_export.py \\
    --input ./outputs/agent_bad_case_smoke/processed.jsonl

  python demos/agent/scripts/verify_bad_case_export.py \\
    --input ./batch1/processed.jsonl --input ./batch2/processed.jsonl
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import List, Optional

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dj_export_row import _parse_if_string  # noqa: E402
from dj_export_row import (  # noqa: E402
    get_dj_meta,
    infer_stats_jsonl_path,
    iter_merged_export_rows_strict,
)


def _check_row(row: dict, line_no: int, meta: Optional[dict] = None) -> List[str]:
    errs: List[str] = []
    if meta is None:
        meta = get_dj_meta(row)
    if not meta:
        errs.append(
            f"line {line_no}: missing __dj__meta__/meta "
            "(use sibling *_stats.jsonl next to processed.jsonl, or set keep_stats_in_res_ds: true)"
        )
        return errs
    tier = meta.get("agent_bad_case_tier")
    if not isinstance(tier, str) or not tier.strip():
        errs.append(f"line {line_no}: meta.agent_bad_case_tier missing")
    sigs = meta.get("agent_bad_case_signals")
    if not isinstance(sigs, list):
        errs.append(f"line {line_no}: meta.agent_bad_case_signals should be a list")
    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--input",
        action="append",
        dest="inputs",
        required=True,
        metavar="PATH",
        help="processed.jsonl from dj-process (repeatable; checked in order)",
    )
    ap.add_argument(
        "--min-rows",
        type=int,
        default=1,
        help="Minimum non-empty JSON lines to require (default 1)",
    )
    ap.add_argument(
        "--require-insight",
        action="store_true",
        help="Require non-empty meta.agent_insight_llm (full recipe with step 10)",
    )
    args = ap.parse_args()

    if args.min_rows < 0:
        print("ERROR: --min-rows must be >= 0", file=sys.stderr)
        return 2

    for inp in args.inputs:
        if not os.path.isfile(inp):
            print(f"ERROR: not found: {inp}", file=sys.stderr)
            return 2

    all_errs: List[str] = []
    per_file_ok: List[str] = []
    n_json_total = 0
    for inp in args.inputs:
        n_json = 0
        for line_no, row, parse_err in iter_merged_export_rows_strict(inp):
            if parse_err is not None:
                all_errs.append(f"{inp}: {parse_err}")
                continue
            if row is None:
                continue
            n_json += 1
            meta = get_dj_meta(row)
            for msg in _check_row(row, line_no, meta):
                all_errs.append(f"{inp}: {msg}")
            if args.require_insight:
                insight = _parse_if_string(meta.get("agent_insight_llm"))
                if not isinstance(insight, dict) or not insight:
                    all_errs.append(f"{inp}: line {line_no}: agent_insight_llm missing or empty (need full pipeline)")
        n_json_total += n_json
        stats_side = infer_stats_jsonl_path(inp)
        merged_note = ""
        if os.path.isfile(stats_side):
            merged_note = f" (merged with {os.path.basename(stats_side)} where needed)"
        per_file_ok.append(f"OK: {inp} — checked {n_json} row(s), bad-case fields present.{merged_note}")

    if all_errs:
        for e in all_errs[:50]:
            print(e, file=sys.stderr)
        if len(all_errs) > 50:
            print(f"... and {len(all_errs) - 50} more errors", file=sys.stderr)
        return 4

    if n_json_total < args.min_rows:
        print(
            f"ERROR: expected at least {args.min_rows} JSON rows in total, got {n_json_total}",
            file=sys.stderr,
        )
        return 3

    for line in per_file_ok:
        print(line)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
