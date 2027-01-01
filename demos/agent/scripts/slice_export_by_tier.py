#!/usr/bin/env python3
"""Filter processed jsonl by meta.agent_bad_case_tier (and optional model).

Example:
  python demos/agent/scripts/slice_export_by_tier.py \\
    --input ./outputs/agent_quality/processed.jsonl \\
    --tier high_precision \\
    --output ./outputs/agent_quality/hp.jsonl
"""

from __future__ import annotations

import argparse
import errno
import json
import os
import re
import stat
import sys
from contextlib import ExitStack, suppress
from pathlib import Path
from typing import Iterator

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from dj_export_row import get_dj_meta, iter_merged_export_rows


def _short_path(path: Path) -> Path:
    # An absolute link target can exceed PATH_MAX in a deep working directory.
    cwd = Path.cwd()
    return path.relative_to(cwd) if path.is_relative_to(cwd) else path


def _identify(path: Path) -> tuple[Path, os.stat_result]:
    info = path.stat()
    while path.is_symlink():
        path = _short_path(path.parent / path.readlink())
    # On macOS stat("/dev/fd/N") reports the device filesystem. Query the
    # inherited descriptor itself, without opening another reader on a pipe.
    if os.name == "posix" and path.name.isdecimal() and Path("/dev/fd").is_dir() and path.parent.samefile("/dev/fd"):
        info = os.fstat(int(path.name))
    return path, info


def _sidecar_stat(path: Path) -> os.stat_result | None:
    try:
        return _identify(path)[1]
    except OSError as exc:
        if exc.errno != errno.ENAMETOOLONG or os.stat not in os.supports_dir_fd or os.path.lexists(path):
            raise

    # Appending "_stats" can exceed PATH_MAX or NAME_MAX. Only skip an
    # impossible filename, never an accessible sibling or a link target.
    parent = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            entry = os.lstat(path.name, dir_fd=parent)
        except OSError as exc:
            if exc.errno == errno.ENAMETOOLONG:
                return None
            raise
        if stat.S_ISLNK(entry.st_mode):
            target = path.parent / os.readlink(path.name, dir_fd=parent)
            return _identify(_short_path(target))[1]
        return entry
    finally:
        os.close(parent)


def _stats_paths(path: Path, existing_output: bool) -> Iterator[Path]:
    stem, ext = os.path.splitext(path.name)
    yield path.with_name(stem + "_stats.jsonl")
    if ext.lower() != ".jsonl":
        yield path.with_name(path.name + "_stats")  # Legacy reader

    # Exporter pads both shard numbers to len(str(count)) + 1 digits.
    shard = re.fullmatch(r"(.*)-([0-9]+)-of-(0[1-9][0-9]*)\.jsonl", path.name, re.IGNORECASE | re.DOTALL)
    if not shard:
        return
    base, index, count = shard.groups()
    if len(index) != len(count) or index >= count:
        return
    canonical = path.with_name(f"{base}-{index}-of-{count}.jsonl")
    if canonical != path and not (canonical.exists() and canonical.samefile(path)):
        return
    yield path.with_name(base + "_stats.jsonl")

    # With export_path="parts/", -NN-of-MM.jsonl sits one level above
    # parts/_stats.jsonl and the shard name no longer identifies "parts".
    if not base and existing_output:
        with os.scandir(path.parent) as children:
            yield from (Path(child.path) / "_stats.jsonl" for child in children if child.is_dir())


def _conflicts(source: Path, output: Path, existing: bool) -> bool:
    target, original = _identify(source)
    _, destination = _identify(output)
    if os.path.samestat(original, destination):
        return True
    for path in {source, target}:
        for sidecar in _stats_paths(path, existing):
            with suppress(FileNotFoundError):
                info = _sidecar_stat(sidecar)
                if info is not None and os.path.samestat(info, destination):
                    return True
    return False


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True, help="Keep separate from the input and its stats (shared across shards)")
    ap.add_argument(
        "--tier",
        required=True,
        help="high_precision | watchlist | none (exact match)",
    )
    ap.add_argument("--model", default="", help="Optional filter agent_request_model")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    if os.path.basename(args.output) in ("", ".", ".."):
        ap.error("--output must be a file path")

    # Reserve a new name exclusively so a missing stats file is protected even
    # through a case alias. Remove the reservation if validation fails.
    output = Path(args.output)
    existing = output.exists()
    with ExitStack() as cleanup:
        if not existing:
            target = _short_path(output.resolve()) if output.is_symlink() else output
            target.touch(exist_ok=False)
            cleanup.callback(target.unlink)
            if not output.exists():  # Dangling link to a path with a trailing slash
                ap.error("--output must be a file path")
        if _conflicts(Path(args.input), output, existing):
            ap.error("--output must be separate from the input and its stats sidecar")
        cleanup.pop_all()

    n_in = n_out = 0
    with open(args.output, "w", encoding="utf-8") as fout:
        for _, row in iter_merged_export_rows(args.input):
            if args.limit is not None and n_out >= args.limit:
                break
            n_in += 1
            meta = get_dj_meta(row)
            if str(meta.get("agent_bad_case_tier", "")) != args.tier:
                continue
            if args.model and str(meta.get("agent_request_model", "")) != args.model:
                continue
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            n_out += 1
    print(f"Read ~{n_in} lines, wrote {n_out} to {args.output}")


if __name__ == "__main__":
    main()
