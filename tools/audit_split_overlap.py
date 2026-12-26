"""Report exact cross-split overlap in JSONL shards with a temporary disk-backed index."""

import argparse
import gzip
import json
import sqlite3
import zlib
from contextlib import closing
from itertools import combinations
from pathlib import Path


def _rows(path, key, normalize_whitespace):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except (ValueError, RecursionError) as exc:
                raise ValueError(f"{path}:{number}: invalid JSON") from exc
            value = row.get(key) if isinstance(row, dict) else None
            if type(value) not in (str, int) or not str(value).strip():
                raise ValueError(f"{path}:{number}: expected non-blank string or integer in {key!r}")
            value = str(value)
            yield number, " ".join(value.split()) if normalize_whitespace else value


def _compare(db, left, right, files, limit):
    join = """
        FROM records a JOIN records b ON a.value = b.value
        WHERE a.split = ? AND b.split = ?
    """
    shared, a_count, b_count = db.execute(
        "SELECT count(*), coalesce(sum(a.n), 0), coalesce(sum(b.n), 0)" + join, (left, right)
    ).fetchone()
    locations = db.execute(
        "SELECT a.shard, a.line, b.shard, b.line" + join + " ORDER BY a.shard, a.line LIMIT ?",
        (left, right, limit),
    )
    return {
        "shared": shared,
        "affected_rows": {left: a_count, right: b_count},
        "examples": [
            {left: {"file": files[i], "line": x}, right: {"file": files[j], "line": y}} for i, x, j, y in locations
        ],
    }


def audit(splits, key, max_examples=5, normalize_whitespace=False):
    """Compare each pair of named splits. Repeated names contribute additional shards."""
    splits = list(splits)
    names = dict.fromkeys(name for name, _ in splits)
    if len(names) < 2 or any(not name.strip() for name in names):
        raise ValueError("Supply at least two distinct non-empty split names")
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Supply a non-empty key")
    if max_examples < 0:
        raise ValueError("max_examples must be non-negative")

    files = [str(path) for _, path in splits]
    # An empty filename creates a private, automatically deleted temporary database.
    with closing(sqlite3.connect("")) as db:
        db.execute(
            """CREATE TABLE records (
                split TEXT, value TEXT, shard INTEGER, line INTEGER, n INTEGER,
                PRIMARY KEY (split, value)
            ) WITHOUT ROWID"""
        )
        for index, (name, path) in enumerate(splits):
            with db:
                db.executemany(
                    """INSERT INTO records VALUES (?, ?, ?, ?, 1)
                    ON CONFLICT (split, value) DO UPDATE SET n = n + 1""",
                    ((name, value, index, line) for line, value in _rows(Path(path), key, normalize_whitespace)),
                )
        summary = {}
        for name in names:
            rows, unique = db.execute(
                "SELECT coalesce(sum(n), 0), count(*) FROM records WHERE split = ?", (name,)
            ).fetchone()
            summary[name] = {"rows": rows, "unique": unique}
        return {
            "key": key,
            "normalize_whitespace": normalize_whitespace,
            "splits": summary,
            "pairs": [_compare(db, a, b, files, max_examples) for a, b in combinations(names, 2)],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", action="append", nargs=2, metavar=("NAME", "PATH"), required=True)
    parser.add_argument("--key", required=True, help="Top-level ID or text column")
    parser.add_argument("--normalize-whitespace", action="store_true", help="Strip and collapse runs of whitespace")
    parser.add_argument("--max-examples", type=int, default=5, help="Maximum matched locations per pair")
    parser.add_argument("--fail-on-overlap", action="store_true", help="Exit 1 if any pair overlaps")
    args = parser.parse_args()
    try:
        report = audit(args.split, args.key, args.max_examples, args.normalize_whitespace)
    except (OSError, EOFError, ValueError, OverflowError, sqlite3.Error, zlib.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(args.fail_on_overlap and any(pair["shared"] for pair in report["pairs"]))


if __name__ == "__main__":
    raise SystemExit(main())
