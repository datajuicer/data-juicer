"""Helpers for token-budget data mixing.

These helpers are intentionally dependency-light so they can be unit-tested
without loading a full Data-Juicer pipeline. The CLI in
``tools/postprocess/data_mixture.py`` wires them to a loaded dataset.
"""

import hashlib
import json
import math
import os
import random
import re
import shutil
import stat
import tempfile
from dataclasses import asdict, dataclass
from itertools import groupby
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, List, Sequence
from uuid import uuid4

_URI_SCHEME_RE = re.compile(r"^[a-zA-Z][a-zA-Z0-9+.-]*://")
_WINDOWS_DRIVE_RE = re.compile(r"^[a-zA-Z]:")
_WINDOWS_DRIVE_PATH_RE = re.compile(r"^[a-zA-Z]:(?:$|/)")
_SHA256_HEX_RE = re.compile(r"[0-9a-fA-F]{64}")
_VERIFY_CHUNK_BYTES = 1024 * 1024


def whitespace_token_count(text: str) -> int:
    """Cheap, dependency-free token proxy (whitespace words)."""
    chunk_size = 64 * 1024
    if type(text) is not str or len(text) <= chunk_size:
        return len(text.split())

    count = 0
    for start in range(0, len(text), chunk_size):
        count += len(text[start : start + chunk_size].split())
        # A word crossing a chunk boundary was counted on both sides.
        if start and not text[start - 1].isspace() and not text[start].isspace():
            count -= 1
    return count


def build_token_counter(tokenizer: str = "whitespace") -> Callable[[str], int]:
    """Build a token counter.

    ``whitespace`` is the default and needs no model. ``tiktoken`` uses the
    ``cl100k_base`` encoding when the optional package is installed. Any other
    value is treated as a Hugging Face tokenizer name.
    """
    if tokenizer in ("whitespace", "space", "words", ""):
        return whitespace_token_count
    if tokenizer == "tiktoken":
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("--tokenizer tiktoken requires `pip install tiktoken`") from exc
        encoding = tiktoken.get_encoding("cl100k_base")

        def count_tiktoken(text: str) -> int:
            return len(encoding.encode(text))

        return count_tiktoken
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("a Hugging Face --tokenizer requires `pip install transformers`") from exc
    tokenizer_obj = AutoTokenizer.from_pretrained(tokenizer)

    def count_hf(text: str) -> int:
        return len(tokenizer_obj.encode(text, add_special_tokens=False))

    return count_hf


def shuffle_rows(rows: Sequence[dict], seed: int = 42) -> List[dict]:
    """Return a deterministically shuffled copy of ``rows``."""
    shuffled = list(rows)
    random.Random(seed).shuffle(shuffled)
    return shuffled


def quality_weighted_rows(
    rows: Sequence[dict],
    quality_field: str,
    alpha: float = 1.0,
    seed: int = 42,
) -> List[dict]:
    """Weighted sampling without replacement by ``(1 + quality) ** alpha``.

    Uses the Efraimidis-Spirakis key (``u ** (1 / w)``) and sorts descending:
    every row is kept exactly once, but high-quality rows tend to appear first.
    ``alpha == 0`` degrades to a uniform shuffle.
    """
    order = quality_weighted_indices((row.get(quality_field) for row in rows), alpha, seed)
    return [rows[index] for index in order]


def quality_weighted_indices(values, alpha: float, seed: int) -> List[int]:
    """Rank row indices using only the quality values."""
    if not math.isfinite(alpha) or alpha < 0:
        raise ValueError("quality_weight must be finite and >= 0")
    rng = random.Random(seed)
    scale = max(1.0, alpha)
    log_weight_scale = alpha / scale
    keyed = []
    for index, value in enumerate(values):
        try:
            quality = float(value)
        except (TypeError, ValueError):
            quality = 0.0
        if not math.isfinite(quality) or quality <= 0:
            quality = 0.0
        sample = rng.random()
        # Sort by the negative log of the exponential race time, scaled to
        # keep both the weight and the sampling term within float range.
        key = log_weight_scale * math.log1p(quality) - math.log(-math.log(sample)) / scale if sample else -math.inf
        # Large weights can round equal-quality keys together. Retain the
        # original random draws as the tie-breaker for those rows.
        keyed.append((key, sample, -index))
    keyed.sort(reverse=True)
    return [-index for _, _, index in keyed]


def _token_shard_rows(counted_rows, budget):
    """Assign consecutive shard IDs without buffering rows."""
    if budget <= 0:
        raise ValueError("token_budget must be positive")
    shard = 0
    tokens = 0
    has_rows = False
    for row, count in counted_rows:
        if count < 0:
            raise ValueError("token counts must be non-negative")
        if has_rows and tokens + count > budget:
            shard += 1
            tokens = 0
        has_rows = True
        tokens += count
        yield shard, row, count


def token_budget_shards(rows: Sequence[dict], counts: Sequence[int], budget: int) -> List[List[dict]]:
    """Greedily pack rows into shards, allowing an oversized row on its own."""
    if len(rows) != len(counts):
        raise ValueError("rows and counts must have the same length")
    assigned = _token_shard_rows(zip(rows, counts), budget)
    return [[row for _, row, _ in group] for _, group in groupby(assigned, key=lambda entry: entry[0])]


def _shard_path(export_path: str, index: int, total: int) -> Path:
    path = Path(export_path)
    if total == 1:
        return path
    return path.with_name(f"{path.stem}-{index:05d}{path.suffix}")


def write_jsonl_shards(
    shards: Sequence[Sequence[dict]],
    export_path: str,
    ensure_ascii: bool = False,
) -> List[str]:
    """Write each shard as JSONL and return the written paths."""
    written = []
    total = len(shards)
    for index, shard in enumerate(shards):
        path = _shard_path(export_path, index, total)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in shard:
                handle.write(json.dumps(row, ensure_ascii=ensure_ascii) + "\n")
        written.append(str(path))
    return written


def _count_row_tokens(row, counter, text_field):
    text = row.get(text_field)
    return counter("" if text is None else str(text))


def shard_manifest_path(destination: Path) -> Path:
    return destination.with_name(f"{destination.name}.manifest.json")


def _publish_shard_manifest(destination, directory, staged, budget):
    stage = directory / "shards"
    stage.mkdir()
    generation = destination.with_name(f"{destination.name}.shards-{uuid4().hex}")
    entries = []
    for index, (path, rows, tokens) in enumerate(staged):
        shard = path.replace(_shard_path(str(stage / destination.name), index, len(staged)))
        checksum = hashlib.sha256()
        with shard.open("rb") as data:
            for block in iter(lambda: data.read(1024 * 1024), b""):
                checksum.update(block)
        entries.append(
            {
                "path": (Path(generation.name) / shard.name).as_posix(),
                "rows": rows,
                "tokens": tokens,
                "bytes": shard.stat().st_size,
                "sha256": checksum.hexdigest(),
            }
        )

    manifest = {
        "version": 1,
        "format": "jsonl",
        "token_budget": budget,
        "rows": sum(entry["rows"] for entry in entries),
        "tokens": sum(entry["tokens"] for entry in entries),
        "shards": entries,
    }
    pending = directory / "manifest.json"
    pending.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    stage.replace(generation)
    try:
        pending.replace(shard_manifest_path(destination))
    except OSError:
        shutil.rmtree(generation, ignore_errors=True)
        raise
    return [str(destination.parent / entry["path"]) for entry in entries]


def write_streamed_jsonl_shards(
    rows: Iterable[dict],
    export_path: str,
    *,
    budget: int | None = None,
    token_counter: Callable[[str], int] = whitespace_token_count,
    text_field: str = "text",
    publish_manifest: bool = False,
) -> tuple[List[str], int, int]:
    """Write rows in one pass, returning paths, row count, and token count.

    Stage files beside the export destination. This keeps partially encoded rows
    out of the destination and lets the final shard count determine the names.
    Manifest mode publishes the complete shard set with a single pointer update.
    """
    destination = Path(export_path)
    if publish_manifest and (budget is None or destination.suffix.lower() != ".jsonl"):
        raise ValueError("publish_manifest requires a token budget and a .jsonl export path")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if budget is None:
        assigned = ((0, row, 0) for row in rows)
    else:
        counted_rows = ((row, _count_row_tokens(row, token_counter, text_field)) for row in rows)
        assigned = _token_shard_rows(counted_rows, budget)

    encode = json.JSONEncoder(ensure_ascii=False).encode
    row_count = token_count = 0
    with tempfile.TemporaryDirectory(prefix=".mixture-", dir=destination.parent) as directory:
        root = Path(directory)
        staged = []
        for index, group in groupby(assigned, key=lambda entry: entry[0]):
            path = root / str(index)
            first_row, first_token = row_count, token_count
            with path.open("w", encoding="utf-8") as handle:
                for _, row, count in group:
                    handle.write(encode(row) + "\n")
                    row_count += 1
                    token_count += count
            staged.append((path, row_count - first_row, token_count - first_token))
        if not staged and budget is None:
            empty = root / "0"
            empty.touch()
            staged.append((empty, 0, 0))
        if publish_manifest:
            written = _publish_shard_manifest(destination, root, staged, budget)
        else:
            written = [
                str(path.replace(_shard_path(export_path, index, len(staged))))
                for index, (path, _, _) in enumerate(staged)
            ]
    return written, row_count, token_count


@dataclass(frozen=True)
class ManifestVerificationIssue:
    """A single manifest-level or shard-level verification error."""

    code: str
    message: str
    shard_index: int | None = None
    path: str | None = None
    expected: Any = None
    actual: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class ShardVerificationResult:
    """Verification outcome for one shard entry in manifest order."""

    index: int
    path: str | None
    file_path: str | None = None
    ok: bool = False
    actual_bytes: int | None = None
    actual_sha256: str | None = None
    actual_rows: int | None = None
    issues: tuple[ManifestVerificationIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["issues"] = [issue.to_dict() for issue in self.issues]
        return data


@dataclass(frozen=True)
class ManifestVerificationReport:
    """Read-only verification report for a token-budget JSONL manifest v1."""

    manifest_path: str
    shards_dir: str | None
    ok: bool
    version: int | None = None
    format: str | None = None
    token_budget: int | None = None
    expected_rows: int | None = None
    actual_rows: int | None = None
    expected_tokens: int | None = None
    declared_tokens: int | None = None
    shard_count: int = 0
    verified_shards: int = 0
    failed_shards: int = 0
    shards: tuple[ShardVerificationResult, ...] = ()
    issues: tuple[ManifestVerificationIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["shards"] = [shard.to_dict() for shard in self.shards]
        data["issues"] = [issue.to_dict() for issue in self.issues]
        return data


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_local_path(value: str | Path, label: str) -> Path:
    raw = os.fspath(value)
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{label} must be a non-empty local path")
    if "\x00" in raw:
        raise ValueError(f"{label} must not contain NUL bytes")
    stripped = raw.strip()
    if (
        _URI_SCHEME_RE.match(stripped)
        or stripped.startswith("\\\\")
        or (stripped.startswith("//") and not stripped.startswith("///"))
    ):
        raise ValueError(f"{label} requires a local path, got remote path: {raw}")
    return Path(raw)


def _normalize_manifest_shard_path(raw_path: Any) -> tuple[str | None, str | None]:
    if not isinstance(raw_path, str) or not raw_path:
        return None, "shard path must be a non-empty relative path string"
    if "\x00" in raw_path:
        return None, "shard path must not contain NUL bytes"
    if _URI_SCHEME_RE.match(raw_path):
        return None, f"remote shard path is not supported: {raw_path}"
    if raw_path.startswith(("/", "\\")) or "\\" in raw_path:
        return None, f"shard path must be a relative POSIX path: {raw_path}"
    parts = raw_path.split("/")
    if ".." in parts or raw_path.endswith("/"):
        return None, f"shard path must stay within the shard directory and reference a file: {raw_path}"
    if (_WINDOWS_DRIVE_RE if os.name == "nt" else _WINDOWS_DRIVE_PATH_RE).match(parts[0]):
        return None, f"shard path must be a relative POSIX path: {raw_path}"
    pure = PurePosixPath(raw_path)
    if not pure.parts or pure.parts[-1] in ("", ".", ".."):
        return None, f"shard path must reference a file: {raw_path}"
    return pure.as_posix(), None


def _reject_json_constant(constant: str) -> Any:
    raise ValueError(f"invalid JSON constant: {constant}")


def _open_regular_file(path: Path):
    """Open a local regular file without blocking on FIFOs."""
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise IsADirectoryError(f"path is not a regular file: {path}")
        return os.fdopen(fd, "rb"), st
    except BaseException:
        os.close(fd)
        raise


def _scan_jsonl_shard(handle, chunk_size: int) -> tuple[int, str, int]:
    """Stream an open binary shard once to compute (bytes, sha256, rows)."""
    digest = hashlib.sha256()
    total_bytes = newline_count = 0
    last_byte = None
    while chunk := handle.read(chunk_size):
        digest.update(chunk)
        total_bytes += len(chunk)
        newline_count += chunk.count(b"\n")
        last_byte = chunk[-1]
    rows = 0 if total_bytes == 0 else (newline_count if last_byte == 10 else newline_count + 1)
    return total_bytes, digest.hexdigest(), rows


def _non_negative_int(mapping: dict[str, Any], field: str, code: str, prefix: str, index=None, path=None):
    raw = mapping.get(field)
    if _is_int(raw) and raw >= 0:
        return raw, None
    return None, _err(code, f"{prefix}'{field}' must be a non-negative integer, got {raw!r}", index, path)


def _err(code: str, msg: str, idx: int | None = None, path: str | None = None, exp: Any = None, act: Any = None):
    return ManifestVerificationIssue(code, msg, idx, path, exp, act)


def _load_manifest_document(manifest_file: Path) -> tuple[dict[str, Any] | None, ManifestVerificationIssue | None]:
    try:
        handle, _ = _open_regular_file(manifest_file)
        with handle:
            raw_text = handle.read().decode("utf-8")
        manifest = json.loads(raw_text, parse_constant=_reject_json_constant)
    except FileNotFoundError:
        return None, _err("missing_manifest", f"manifest file does not exist: {manifest_file}")
    except IsADirectoryError:
        return None, _err("invalid_manifest", f"manifest path is not a regular file: {manifest_file}")
    except OSError as exc:
        return None, _err("read_error", f"manifest file could not be read: {exc}")
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        return None, _err("invalid_manifest", f"failed to parse manifest JSON: {exc}")
    if not isinstance(manifest, dict):
        return None, _err("invalid_manifest", f"manifest root must be a JSON object, got {type(manifest).__name__}")
    return manifest, None


def _verify_shard_entry(
    index: int,
    entry: Any,
    base_dir: Path,
    base_root: Path,
    seen_paths: dict[str, int],
    seen_files: dict[tuple[int, int], int],
    chunk_size: int,
) -> tuple[ShardVerificationResult, bool, int | None, int | None]:
    if not isinstance(entry, dict):
        issue = _err(
            "invalid_shard_entry", f"shard {index} entry must be a JSON object, got {type(entry).__name__}", index
        )
        return ShardVerificationResult(index=index, path=None, issues=(issue,)), False, None, None

    raw_path = entry.get("path")
    path_str = raw_path if isinstance(raw_path, str) else None
    prefix = f"shard {index} "
    issues: list[ManifestVerificationIssue] = []

    def add(code: str, msg: str, exp: Any = None, act: Any = None) -> None:
        issues.append(_err(code, msg, index, path_str, exp, act))

    def check_int(field: str) -> int | None:
        val, err = _non_negative_int(entry, field, "invalid_shard_entry", prefix, index, path_str)
        if err is not None:
            issues.append(err)
        return val

    expected_rows = check_int("rows")
    expected_tokens = check_int("tokens")
    expected_bytes = check_int("bytes")
    if expected_rows == 0 and expected_tokens is not None and expected_tokens > 0:
        add(
            "invalid_shard_entry",
            f"shard {index} cannot declare positive 'tokens' when 'rows' is 0",
            0,
            expected_tokens,
        )
    raw_sha256 = entry.get("sha256")
    expected_sha256 = raw_sha256 if isinstance(raw_sha256, str) and _SHA256_HEX_RE.fullmatch(raw_sha256) else None
    if expected_sha256 is None:
        add("invalid_shard_entry", f"shard {index} 'sha256' must be a 64-character hex digest, got {raw_sha256!r}")

    def finish(
        *,
        file_path: str | None = None,
        actual_bytes: int | None = None,
        actual_sha256: str | None = None,
        actual_rows: int | None = None,
        duplicate: bool = False,
    ) -> tuple[ShardVerificationResult, bool, int | None, int | None]:
        return (
            ShardVerificationResult(
                index, path_str, file_path, not issues, actual_bytes, actual_sha256, actual_rows, tuple(issues)
            ),
            duplicate,
            expected_rows,
            expected_tokens,
        )

    canonical_path, path_error = _normalize_manifest_shard_path(raw_path)
    if path_error is not None or canonical_path is None:
        add("invalid_path", f"shard {index} invalid path: {path_error}")
        return finish()

    shard_file = base_dir.joinpath(*PurePosixPath(canonical_path).parts)
    if canonical_path in seen_paths:
        add("duplicate_path", f"shard {index} ({path_str}) duplicates shard {seen_paths[canonical_path]}")
        return finish(file_path=str(shard_file), duplicate=True)
    seen_paths[canonical_path] = index

    try:
        resolved_shard = shard_file.resolve(strict=False)
    except RuntimeError as exc:
        add("invalid_path", f"shard {index} ({path_str}) symlink loop: {exc}")
        return finish(file_path=str(shard_file))
    except OSError as exc:
        add("read_error", f"shard {index} ({path_str}) could not be resolved: {exc}")
        return finish(file_path=str(shard_file))

    resolved_str = str(resolved_shard)
    if not resolved_shard.is_relative_to(base_root):
        add("invalid_path", f"shard {index} ({path_str}) resolves outside the shard directory")
        return finish(file_path=resolved_str)

    try:
        handle, st = _open_regular_file(resolved_shard)
        with handle:
            file_id = (st.st_dev, st.st_ino)
            if file_id in seen_files:
                add(
                    "duplicate_path",
                    f"shard {index} ({path_str}) references the same file as shard {seen_files[file_id]}",
                )
                return finish(file_path=resolved_str, duplicate=True)
            seen_files[file_id] = index
            actual_bytes, actual_sha256, actual_rows = _scan_jsonl_shard(handle, chunk_size)
    except FileNotFoundError:
        add("missing_file", f"shard {index} ({path_str}) does not exist")
        return finish(file_path=resolved_str)
    except (IsADirectoryError, NotADirectoryError):
        add("not_a_file", f"shard {index} ({path_str}) is not a regular file")
        return finish(file_path=resolved_str)
    except OSError as exc:
        add("read_error", f"shard {index} ({path_str}) could not be read: {exc}")
        return finish(file_path=resolved_str)

    for expected, actual, label in (
        (expected_bytes, actual_bytes, "bytes"),
        (expected_sha256.lower() if expected_sha256 else None, actual_sha256, "sha256"),
        (expected_rows, actual_rows, "row_count"),
    ):
        if expected is not None and actual != expected:
            add(
                f"{label}_mismatch",
                f"shard {index} ({path_str}) {label} mismatch: expected {expected}, got {actual}",
                expected,
                actual,
            )
    return finish(
        file_path=resolved_str,
        actual_bytes=actual_bytes,
        actual_sha256=actual_sha256,
        actual_rows=actual_rows,
    )


def verify_jsonl_manifest(
    manifest_path: str | Path,
    *,
    shards_dir: str | Path | None = None,
    chunk_size: int = _VERIFY_CHUNK_BYTES,
) -> ManifestVerificationReport:
    """Verify a local token-budget JSONL manifest v1 read-only.

    Checks each shard entry in manifest order for relative path safety and
    directory containment, uniqueness, existence as a regular file, byte size,
    SHA-256 digest, and ``b"\\n"`` line count, then validates top-level
    ``rows`` and ``tokens`` summaries. Streams shards in fixed-size chunks
    without writing files, parsing per-line JSON/UTF-8 syntax, or recomputing
    token counts.
    """
    manifest_file = _validate_local_path(manifest_path, "manifest_path")
    resolved_shards_dir = _validate_local_path(shards_dir, "shards_dir") if shards_dir is not None else None
    if not _is_int(chunk_size) or chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    manifest_path_str = str(manifest_file)
    shards_dir_str = str(resolved_shards_dir) if resolved_shards_dir is not None else None
    base_kw: dict[str, Any] = {"manifest_path": manifest_path_str, "shards_dir": shards_dir_str}

    manifest, load_issue = _load_manifest_document(manifest_file)
    if load_issue is not None or manifest is None:
        return ManifestVerificationReport(**base_kw, ok=False, issues=(load_issue,))

    raw_version, raw_format, raw_budget, raw_shards = (
        manifest.get("version"),
        manifest.get("format"),
        manifest.get("token_budget"),
        manifest.get("shards"),
    )
    version = raw_version if _is_int(raw_version) else None
    fmt = raw_format if isinstance(raw_format, str) else None
    token_budget = raw_budget if _is_int(raw_budget) and raw_budget > 0 else None
    expected_rows, rows_err = _non_negative_int(manifest, "rows", "invalid_manifest", "manifest ")
    expected_tokens, tokens_err = _non_negative_int(manifest, "tokens", "invalid_manifest", "manifest ")

    manifest_issues: list[ManifestVerificationIssue] = []
    if version != 1:
        manifest_issues.append(
            _err(
                "unsupported_version",
                f"unsupported manifest version: {raw_version!r} (expected 1)",
                exp=1,
                act=raw_version,
            )
        )
    if fmt != "jsonl":
        manifest_issues.append(
            _err(
                "unsupported_format",
                f"unsupported manifest format: {raw_format!r} (expected 'jsonl')",
                exp="jsonl",
                act=raw_format,
            )
        )
    if token_budget is None:
        manifest_issues.append(
            _err("invalid_manifest", f"manifest 'token_budget' must be a positive integer, got {raw_budget!r}")
        )
    manifest_issues.extend(err for err in (rows_err, tokens_err) if err is not None)
    if expected_rows == 0 and expected_tokens is not None and expected_tokens > 0:
        manifest_issues.append(
            _err(
                "invalid_manifest",
                "manifest cannot declare positive 'tokens' when 'rows' is 0",
                exp=0,
                act=expected_tokens,
            )
        )
    if not isinstance(raw_shards, list):
        manifest_issues.append(
            _err("invalid_manifest", f"manifest 'shards' must be a list, got {type(raw_shards).__name__}")
        )
    header_kw = {
        **base_kw,
        "version": version,
        "format": fmt,
        "token_budget": token_budget,
        "expected_rows": expected_rows,
        "expected_tokens": expected_tokens,
    }
    if version != 1 or fmt != "jsonl" or not isinstance(raw_shards, list):
        return ManifestVerificationReport(**header_kw, ok=False, issues=tuple(manifest_issues))

    base_dir = resolved_shards_dir if resolved_shards_dir is not None else manifest_file.parent
    dir_issue: ManifestVerificationIssue | None = None
    base_root: Path | None = None
    try:
        if resolved_shards_dir is not None and not stat.S_ISDIR(resolved_shards_dir.stat().st_mode):
            dir_issue = _err("invalid_shards_dir", f"shards_dir is not a directory: {base_dir}")
        else:
            base_root = base_dir.resolve(strict=True)
    except FileNotFoundError:
        dir_issue = _err("missing_shards_dir", f"shards directory does not exist: {base_dir}")
    except NotADirectoryError:
        dir_issue = _err("invalid_shards_dir", f"shards_dir is not a directory: {base_dir}")
    except (OSError, RuntimeError) as exc:
        dir_issue = _err("read_error", f"shards directory could not be accessed: {exc}")
    if dir_issue is not None or base_root is None:
        return ManifestVerificationReport(
            **header_kw, ok=False, shard_count=len(raw_shards), issues=(*manifest_issues, dir_issue)
        )

    seen_paths: dict[str, int] = {}
    seen_files: dict[tuple[int, int], int] = {}
    shard_results: list[ShardVerificationResult] = []
    declared_rows = declared_tokens = actual_total_rows = 0
    declared_rows_valid = declared_tokens_valid = all_shards_readable = True
    has_duplicate = False

    for index, entry in enumerate(raw_shards):
        result, is_duplicate, entry_rows, entry_tokens = _verify_shard_entry(
            index, entry, base_dir, base_root, seen_paths, seen_files, chunk_size
        )
        shard_results.append(result)
        if entry_rows is None:
            declared_rows_valid = False
        else:
            declared_rows += entry_rows
        if entry_tokens is None:
            declared_tokens_valid = False
        else:
            declared_tokens += entry_tokens
        if is_duplicate:
            has_duplicate = True
        elif result.actual_rows is not None:
            actual_total_rows += result.actual_rows
        else:
            all_shards_readable = False

    final_declared_rows = declared_rows if declared_rows_valid else None
    final_declared_tokens = declared_tokens if declared_tokens_valid else None
    final_actual_rows = actual_total_rows if (all_shards_readable and not has_duplicate) else None
    summary_issues: list[ManifestVerificationIssue] = []
    if expected_rows is not None and final_declared_rows is not None:
        if expected_rows != final_declared_rows:
            summary_issues.append(
                _err(
                    "summary_rows_mismatch",
                    f"manifest rows ({expected_rows}) does not match sum of shard rows ({final_declared_rows})",
                    exp=expected_rows,
                    act=final_declared_rows,
                )
            )
        elif not has_duplicate and final_actual_rows is not None and final_actual_rows != expected_rows:
            summary_issues.append(
                _err(
                    "summary_rows_mismatch",
                    f"manifest rows ({expected_rows}) does not match actual total rows ({final_actual_rows})",
                    exp=expected_rows,
                    act=final_actual_rows,
                )
            )
    if expected_tokens is not None and final_declared_tokens is not None and expected_tokens != final_declared_tokens:
        summary_issues.append(
            _err(
                "summary_tokens_mismatch",
                f"manifest tokens ({expected_tokens}) does not match sum of shard tokens ({final_declared_tokens})",
                exp=expected_tokens,
                act=final_declared_tokens,
            )
        )

    all_issues = (*manifest_issues, *(issue for shard in shard_results for issue in shard.issues), *summary_issues)
    verified_shards = sum(1 for shard in shard_results if shard.ok)
    return ManifestVerificationReport(
        **header_kw,
        ok=not all_issues,
        actual_rows=final_actual_rows,
        declared_tokens=final_declared_tokens,
        shard_count=len(shard_results),
        verified_shards=verified_shards,
        failed_shards=len(shard_results) - verified_shards,
        shards=tuple(shard_results),
        issues=all_issues,
    )
