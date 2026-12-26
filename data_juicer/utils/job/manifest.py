"""Build a redacted, JSON-serializable execution manifest from a DJ job directory."""

import hashlib
import json
import math
import os
import re
from collections import Counter
from collections.abc import Iterator, Mapping
from datetime import date, datetime
from decimal import Decimal
from enum import Enum
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import url2pathname

from data_juicer.utils.job.common import _find_latest_events_file_in_dir, _records
from data_juicer.utils.job.snapshot import ProcessingSnapshotAnalyzer, ProcessingStatus

REDACTED_VALUE = "[REDACTED]"
DEFAULT_MEDIA_KEYS: tuple[str, ...] = ("images", "videos", "audios", "__dj__source_file__")

__all__ = ["REDACTED_VALUE", "DEFAULT_MEDIA_KEYS", "redact_config", "strip_work_dir", "manifest"]

_ALWAYS_SENSITIVE_KEYS = frozenset(
    {
        "token",
        "auth",
        "authorization",
        "x-api-key",
        "proxy-authorization",
        "cookie",
        "set-cookie",
        "pwd",
        "passphrase",
        "encryption_key_path",
        "export_aws_credentials",
    }
)
_ALWAYS_SENSITIVE_SUBSTRINGS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "passwd",
    "credential",
    "authorization",
    "private_key",
    "access_key",
    "encryption_key",
    "signing_key",
    "auth_header",
    "cookie",
    "bearer",
    "wandb_key",
)
_NON_SECRET_TOKEN_WORDS = frozenset(
    {
        "bos",
        "eos",
        "pad",
        "sep",
        "unk",
        "cls",
        "mask",
        "stop",
        "special",
        "start",
        "end",
        "split",
        "sub",
        "word",
        "char",
        "line",
        "text",
        "image",
        "video",
        "audio",
        "media",
        "vision",
        "patch",
        "frame",
        "max",
        "min",
        "num",
        "per",
        "count",
        "len",
        "length",
        "limit",
        "budget",
        "window",
        "chunk",
        "overlap",
        "target",
        "input",
        "output",
        "prompt",
        "completion",
        "context",
        "new",
        "total",
        "avg",
        "mean",
        "ratio",
        "key",
        "keys",
        "delimiter",
        "newline",
    }
)
_URL_CREDENTIALS_RE = re.compile(r"^([a-zA-Z][a-zA-Z0-9+.-]*://)([^/\s@:]+):([^/\s@]+)@")
_DAG_ONLY_KEYS = frozenset({"dag_node_id", "operation_idx", "operation_class", "start_time"})
_SUPPORTED_OUTPUT_SUFFIXES = frozenset({".jsonl", ".json", ".parquet"})
_HASH_CHUNK_SIZE = 65536


def _is_sensitive_key(key: str) -> bool:
    lower = key.lower().strip()
    if lower in _ALWAYS_SENSITIVE_KEYS:
        return True
    if any(sub in lower for sub in _ALWAYS_SENSITIVE_SUBSTRINGS):
        return True
    parts = [part for part in re.split(r"[^a-z0-9]+", lower) if part]
    if "auth" in parts:
        return True
    if "token" in parts:
        other_parts = [part for part in parts if part != "token"]
        return not any(part in _NON_SECRET_TOKEN_WORDS for part in other_parts)
    return False


def _redact_string_value(value: str) -> str:
    return _URL_CREDENTIALS_RE.sub(r"\1[REDACTED]@", value)


def redact_config(obj: object) -> object:
    """Recursively mask sensitive keys/URL credentials and return JSON-safe values."""
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, float):
        return str(obj) if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, str):
        return _redact_string_value(obj)
    if isinstance(obj, (bytes, bytearray)):
        return f"<bytes len={len(obj)}>"
    if isinstance(obj, os.PathLike):
        return _redact_string_value(os.fspath(obj))
    if isinstance(obj, Enum):
        return redact_config(obj.value)
    if isinstance(obj, Mapping):
        result = {}
        for key, value in obj.items():
            key_str = str(key)
            if _is_sensitive_key(key_str):
                if value is None:
                    result[key_str] = None
                elif isinstance(value, Mapping) and not value:
                    result[key_str] = {}
                else:
                    result[key_str] = REDACTED_VALUE
            else:
                result[key_str] = redact_config(value)
        return result
    as_dict = getattr(obj, "as_dict", None)
    if callable(as_dict):
        return redact_config(as_dict())
    if isinstance(obj, (list, tuple)):
        return [redact_config(item) for item in obj]
    if isinstance(obj, (set, frozenset)):
        return [redact_config(item) for item in sorted(obj, key=repr)]
    return _redact_string_value(repr(obj))


def _redact_cli_arguments(args: list[object]) -> list[str]:
    redacted: list[str] = []
    idx = 0
    while idx < len(args):
        item = str(args[idx])
        if item.startswith("-"):
            if "=" in item:
                flag, _, _ = item.partition("=")
                if _is_sensitive_key(flag.lstrip("-")):
                    redacted.append(f"{flag}={REDACTED_VALUE}")
                else:
                    redacted.append(_redact_string_value(item))
            elif _is_sensitive_key(item.lstrip("-")):
                redacted.append(item)
                if idx + 1 < len(args) and not str(args[idx + 1]).startswith("-"):
                    redacted.append(REDACTED_VALUE)
                    idx += 1
            else:
                redacted.append(_redact_string_value(item))
        else:
            redacted.append(_redact_string_value(item))
        idx += 1
    return redacted


def strip_work_dir(obj: object) -> object:
    """Recursively drop ``work_dir`` keys so fingerprints stay independent of job paths."""
    if isinstance(obj, Mapping):
        return {k: strip_work_dir(v) for k, v in obj.items() if k != "work_dir"}
    if isinstance(obj, list):
        return [strip_work_dir(item) for item in obj]
    if isinstance(obj, tuple):
        return [strip_work_dir(item) for item in obj]
    return obj


def _canonical_json_bytes(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _sha256_json(obj: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(obj)).hexdigest()


def _fingerprint_op(operation_name: str, op_args: dict) -> str:
    return _sha256_json({"name": operation_name, "args": strip_work_dir(redact_config(op_args))})


def _is_remote_uri(path_str: str) -> bool:
    scheme = urlparse(path_str).scheme.lower()
    return len(scheme) > 1 and scheme != "file"


def _local_path_from_uri(path_str: str) -> Path:
    parsed = urlparse(path_str)
    if parsed.scheme.lower() == "file":
        return Path(url2pathname(parsed.path))
    return Path(path_str)


def _is_data_file(path: Path) -> bool:
    if path.is_symlink() or not path.is_file():
        return False
    name = path.name
    if name.startswith(".") or name.startswith("_") or name.endswith("_stats.jsonl"):
        return False
    return path.suffix.lower() in _SUPPORTED_OUTPUT_SUFFIXES


def _resolve_output_files(
    work_dir: Path, output_path: str | None, artifacts: list[dict]
) -> tuple[str, list[Path], str | None]:
    """Resolve output artifacts to local files, returning ``(status, files, reason)``."""
    candidates = [str(item["path"]) for item in artifacts if item.get("kind") == "output" and item.get("path")]
    if not candidates and output_path:
        candidates = [str(output_path)]
    if not candidates:
        return "missing", [], "local_output_missing"
    if any(_is_remote_uri(candidate) for candidate in candidates):
        return "remote", [], "remote_output_unreadable"

    resolved_files: list[Path] = []
    seen: set[Path] = set()

    def _add(file_path: Path) -> None:
        key = file_path.resolve()
        if key not in seen:
            seen.add(key)
            resolved_files.append(file_path)

    for candidate in candidates:
        raw_path = _local_path_from_uri(candidate)
        probe_paths = [raw_path] if raw_path.is_absolute() else [work_dir / raw_path, raw_path]
        matched = False
        for probe in probe_paths:
            if probe.is_file() and not probe.is_symlink():
                _add(probe)
                matched = True
                break
            if probe.is_dir() and not probe.is_symlink():
                for child in sorted(probe.iterdir(), key=lambda p: p.name):
                    if _is_data_file(child):
                        _add(child)
                        matched = True
                if matched:
                    break
        if not matched:
            for probe in probe_paths:
                parent = probe.parent
                if parent.is_dir() and not parent.is_symlink():
                    pattern = f"{probe.stem}-*-of-*{probe.suffix}"
                    for shard in sorted(parent.glob(pattern), key=lambda p: p.name):
                        if not shard.is_symlink() and shard.is_file():
                            _add(shard)
                            matched = True
                    if matched:
                        break

    if not resolved_files:
        return "missing", [], "local_output_missing"
    for file_path in resolved_files:
        suffix = file_path.suffix.lower()
        if suffix not in _SUPPORTED_OUTPUT_SUFFIXES:
            return "unsupported", resolved_files, f"unsupported_output_format:{suffix or '<none>'}"
    return "ok", resolved_files, None


def _iter_jsonl_rows(path: Path) -> Iterator[tuple[Path, object]]:
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            stripped = line.strip()
            if stripped:
                yield path, json.loads(stripped)


def _iter_json_rows(path: Path) -> Iterator[tuple[Path, object]]:
    with path.open("r", encoding="utf-8") as stream:
        first_char = ""
        while True:
            chunk = stream.read(1)
            if not chunk:
                return
            if not chunk.isspace():
                first_char = chunk
                break
        stream.seek(0)
        if first_char == "[":
            data = json.load(stream)
            if not isinstance(data, list):
                raise ValueError(f"Expected JSON array in {path}")
            for row in data:
                yield path, row
            return
        try:
            data = json.load(stream)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(data, list):
                for row in data:
                    yield path, row
            else:
                yield path, data
            return
    yield from _iter_jsonl_rows(path)


def _iter_parquet_rows(path: Path) -> Iterator[tuple[Path, object]]:
    import pyarrow.parquet as pq

    parquet_file = pq.ParquetFile(path)
    for batch in parquet_file.iter_batches(batch_size=1024):
        for row in batch.to_pylist():
            yield path, row


def _iter_output_rows(files: list[Path]) -> Iterator[tuple[Path, object]]:
    for path in files:
        suffix = path.suffix.lower()
        if suffix == ".jsonl":
            yield from _iter_jsonl_rows(path)
        elif suffix == ".json":
            yield from _iter_json_rows(path)
        elif suffix == ".parquet":
            yield from _iter_parquet_rows(path)
        else:
            raise ValueError(f"Unsupported output format: {suffix or '<none>'}")


def _normalize_row_for_hash(value: object) -> object:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return str(value) if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, (bytes, bytearray)):
        return {"__bytes_sha256__": hashlib.sha256(value).hexdigest(), "__len__": len(value)}
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, Mapping):
        return {str(k): _normalize_row_for_hash(v) for k, v in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (list, tuple)):
        return [_normalize_row_for_hash(item) for item in value]
    item_fn = getattr(value, "item", None)
    if callable(item_fn):
        try:
            return _normalize_row_for_hash(item_fn())
        except Exception:
            pass
    as_py = getattr(value, "as_py", None)
    if callable(as_py):
        try:
            return _normalize_row_for_hash(as_py())
        except Exception:
            pass
    return repr(value)


def _canonical_row_bytes(row: object) -> bytes:
    return _canonical_json_bytes(_normalize_row_for_hash(row))


def _extract_media_refs(row: object, media_keys: tuple[str, ...]) -> list[str]:
    if not isinstance(row, Mapping):
        return []
    refs: list[str] = []
    for key in media_keys:
        if key not in row:
            continue
        value = row[key]
        if isinstance(value, str):
            if value:
                refs.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if isinstance(item, str) and item:
                    refs.append(item)
                elif isinstance(item, Mapping):
                    for field in ("path", "file", "url"):
                        candidate = item.get(field)
                        if isinstance(candidate, str) and candidate:
                            refs.append(candidate)
                            break
        elif isinstance(value, Mapping):
            for field in ("path", "file", "url"):
                candidate = value.get(field)
                if isinstance(candidate, str) and candidate:
                    refs.append(candidate)
                    break
    return refs


def _resolve_media_path(ref: str, *, output_file: Path, work_dir: Path, input_dir: Path | None) -> Path | None:
    if _is_remote_uri(ref):
        return None
    path = _local_path_from_uri(ref)
    if path.is_absolute():
        return path if path.is_file() else None
    candidates = [output_file.parent / path, work_dir / path]
    if input_dir is not None:
        candidates.append(input_dir / path)
    candidates.append(path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def _hash_local_file(path: Path, cache: dict[Path, str]) -> str:
    resolved = path.resolve()
    cached = cache.get(resolved)
    if cached is not None:
        return cached
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_HASH_CHUNK_SIZE):
            hasher.update(chunk)
    digest = hasher.hexdigest()
    cache[resolved] = digest
    return digest


def _input_dir_from_dataset_path(dataset_path: object) -> Path | None:
    if not isinstance(dataset_path, str) or not dataset_path or _is_remote_uri(dataset_path):
        return None
    path = _local_path_from_uri(dataset_path)
    if path.is_dir():
        return path
    return path.parent if path.parent != Path("") else None


def _digest_outputs(
    work_dir: Path,
    output_path: str | None,
    artifacts: list[dict],
    *,
    compute_content: bool,
    compute_media: bool,
    media_keys: tuple[str, ...],
    input_dataset_path: str | None,
) -> tuple[dict | None, dict | None]:
    status, files, reason = _resolve_output_files(work_dir, output_path, artifacts)
    file_list = [str(f) for f in files]
    if status != "ok":
        content_res = {"status": status, "reason": reason, "files": file_list} if compute_content else None
        media_res = {"status": status, "reason": reason, "media_keys": list(media_keys)} if compute_media else None
        return content_res, media_res

    order_hasher = hashlib.sha256(b"dj-order-v1\n")
    row_counts: Counter[str] = Counter()
    row_count = 0
    unique_refs: set[str] = set()
    total_refs = 0
    file_digests: dict[str, str] = {}
    unreadable: set[str] = set()
    remote: set[str] = set()
    hash_cache: dict[Path, str] = {}
    input_dir = _input_dir_from_dataset_path(input_dataset_path)

    try:
        for file_path, row in _iter_output_rows(files):
            row_count += 1
            if compute_content:
                raw_bytes = _canonical_row_bytes(row)
                order_hasher.update(f"{len(raw_bytes)}:".encode("ascii") + raw_bytes + b"\n")
                row_counts[hashlib.sha256(raw_bytes).hexdigest()] += 1
            if compute_media:
                for ref in _extract_media_refs(row, media_keys):
                    total_refs += 1
                    unique_refs.add(ref)
                    if ref in file_digests or ref in unreadable or ref in remote:
                        continue
                    if _is_remote_uri(ref):
                        remote.add(ref)
                        continue
                    media_path = _resolve_media_path(ref, output_file=file_path, work_dir=work_dir, input_dir=input_dir)
                    if media_path is None:
                        unreadable.add(ref)
                        continue
                    try:
                        file_digests[ref] = _hash_local_file(media_path, hash_cache)
                    except OSError:
                        unreadable.add(ref)
    except (OSError, ValueError, UnicodeDecodeError):
        content_res = (
            {"status": "unreadable", "reason": "output_unreadable", "files": file_list} if compute_content else None
        )
        media_res = (
            {"status": "unreadable", "reason": "output_unreadable", "media_keys": list(media_keys)}
            if compute_media
            else None
        )
        return content_res, media_res

    content_res = None
    if compute_content:
        multiset_hasher = hashlib.sha256(b"dj-multiset-v1\n")
        for digest, count in sorted(row_counts.items()):
            multiset_hasher.update(f"{digest}:{count}\n".encode("ascii"))
        content_res = {
            "status": "ok",
            "row_count": row_count,
            "order_sensitive_sha256": order_hasher.hexdigest(),
            "multiset_sha256": multiset_hasher.hexdigest(),
            "files": file_list,
        }

    media_res = None
    if compute_media:
        combined_sha256 = None
        if not unreadable and not remote:
            combined_hasher = hashlib.sha256(b"dj-media-v1\n")
            for ref, digest in sorted(file_digests.items()):
                combined_hasher.update(f"{ref}:{digest}\n".encode("ascii"))
            combined_sha256 = combined_hasher.hexdigest()
        media_res = {
            "status": "ok" if (not unreadable and not remote) else "partial",
            "media_keys": list(media_keys),
            "has_external_media": bool(unique_refs),
            "unique_ref_count": len(unique_refs),
            "total_ref_count": total_refs,
            "hashed_count": len(file_digests),
            "file_digests": file_digests,
            "unreadable": sorted(unreadable),
            "remote": sorted(remote),
            "combined_sha256": combined_sha256,
        }
    return content_res, media_res


def _load_json_file(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, UnicodeDecodeError):
        return None


def _load_yaml_file(path: Path) -> object | None:
    import yaml

    try:
        with path.open("r", encoding="utf-8") as stream:
            return yaml.safe_load(stream)
    except (OSError, ValueError, UnicodeDecodeError, yaml.YAMLError):
        return None


def _slice_attempt_events(events: list[dict]) -> list[dict]:
    attempt: list[dict] = []
    status = ProcessingStatus.NOT_STARTED
    for event in events:
        kind = event.get("event_type", "")
        if kind in ("processing_start", "job_restart") or (
            kind == "job_start" and status in (ProcessingStatus.COMPLETED, ProcessingStatus.FAILED)
        ):
            attempt = []
            status = ProcessingStatus.NOT_STARTED
        attempt.append(event)
        if kind in ("processing_start", "job_start", "job_restart"):
            status = ProcessingStatus.IN_PROGRESS
        elif kind == "job_complete":
            status = ProcessingStatus.COMPLETED
        elif kind == "job_failed":
            status = ProcessingStatus.FAILED
    return attempt


def _latest_regular_file(directory: Path, pattern: str, *, exclude_names: set[str] | None = None) -> Path | None:
    excluded = exclude_names or set()
    candidates = [p for p in directory.glob(pattern) if not p.is_symlink() and p.is_file() and p.name not in excluded]
    return max(candidates, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)


def _load_recipe_source(root: Path, attempt_events: list[dict]) -> tuple[str | None, dict, list[str] | None]:
    source: str | None = None
    raw_config: dict = {}

    snapshot_json = root / "metadata" / "recipe.json"
    if not snapshot_json.is_symlink() and snapshot_json.is_file():
        loaded = _load_json_file(snapshot_json)
        if isinstance(loaded, dict):
            source = "metadata/recipe.json"
            raw_config = loaded

    if source is None:
        legacy_json = _latest_regular_file(root, "job_dj_config_*.json")
        if legacy_json is not None:
            loaded = _load_json_file(legacy_json)
            if isinstance(loaded, dict):
                source = legacy_json.name
                raw_config = loaded

    if source is None:
        yaml_candidates = [
            p
            for pattern in ("*.yaml", "*.yml")
            for p in root.glob(pattern)
            if not p.is_symlink() and p.is_file() and p.name != "cli.yaml"
        ]
        latest_yaml = max(yaml_candidates, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)
        if latest_yaml is not None:
            loaded = _load_yaml_file(latest_yaml)
            if isinstance(loaded, dict):
                source = latest_yaml.name
                raw_config = loaded

    if source is None:
        for event in reversed(attempt_events):
            if event.get("event_type") == "job_start" and isinstance(event.get("config"), dict):
                source = "events:job_start"
                raw_config = event["config"]
                break

    cli_args: list[str] | None = None
    cli_path = root / "cli.yaml"
    if not cli_path.is_symlink() and cli_path.is_file():
        loaded_cli = _load_yaml_file(cli_path)
        if isinstance(loaded_cli, dict) and isinstance(loaded_cli.get("arguments"), list):
            cli_args = _redact_cli_arguments(loaded_cli["arguments"])

    return source, raw_config, cli_args


def _parse_recipe_process(raw_process: object) -> list[dict]:
    if not isinstance(raw_process, list):
        return []
    items: list[dict] = []
    for idx, entry in enumerate(raw_process):
        op_name = ""
        op_args: dict = {}
        if isinstance(entry, Mapping) and entry:
            name, value = next(iter(entry.items()))
            op_name = str(name)
            if isinstance(value, Mapping):
                op_args = dict(value)
            elif isinstance(value, list):
                op_args = {"fused_ops": list(value)}
            elif value is not None:
                op_args = {"value": value}
        elif isinstance(entry, str) and entry:
            op_name = entry
        else:
            continue
        items.append(
            {
                "operation_idx": idx,
                "operation_name": op_name,
                "op_args": op_args,
                "op_fingerprint": _fingerprint_op(op_name, op_args),
            }
        )
    return items


def _is_usable_event_op_args(raw_args: object) -> bool:
    if not isinstance(raw_args, Mapping) or not raw_args:
        return False
    return not set(str(k) for k in raw_args).issubset(_DAG_ONLY_KEYS)


def _split_fused_op_name(op_name: str) -> list[str] | None:
    if op_name.startswith("OpFusion:(") and op_name.endswith(")"):
        inner = op_name[len("OpFusion:(") : -1]
        return [part.strip() for part in inner.split(",") if part.strip()]
    if op_name.startswith("fused:"):
        inner = op_name[len("fused:") :]
        return [part.strip() for part in inner.split(",") if part.strip()]
    return None


def _match_recipe_args(op_idx: int, op_name: str, recipe_process: list[dict]) -> dict | None:
    for item in recipe_process:
        if item["operation_idx"] == op_idx and item["operation_name"] == op_name:
            return item["op_args"]
    name_matches = [item for item in recipe_process if item["operation_name"] == op_name]
    if len(name_matches) == 1:
        return name_matches[0]["op_args"]
    fused_parts = _split_fused_op_name(op_name)
    if fused_parts:
        used_indices: set[int] = set()
        fused_entries: list[dict] = []
        for part in fused_parts:
            match = next(
                (
                    item
                    for item in recipe_process
                    if item["operation_name"] == part and item["operation_idx"] not in used_indices
                ),
                None,
            )
            if match is None:
                return None
            used_indices.add(match["operation_idx"])
            fused_entries.append({part: match["op_args"]})
        return {"fused_ops": fused_entries}
    return None


def _extract_operators(attempt_events: list[dict], recipe_process: list[dict]) -> list[dict]:
    tracked: dict[tuple[int, str], dict[int, dict]] = {}
    for event in attempt_events:
        kind = event.get("event_type", "")
        if kind not in ("op_start", "op_complete", "op_failed", "checkpoint_save"):
            continue
        op_idx = event.get("operation_idx")
        op_name = event.get("operation_name")
        if op_idx is None or not op_name:
            continue
        key = (int(op_idx), str(op_name))
        pid_raw = event.get("partition_id")
        pid = 0 if pid_raw is None else int(pid_raw)
        meta = event.get("metadata") or {}
        timestamp = event.get("timestamp")
        slot = tracked.setdefault(key, {})
        if kind == "op_start":
            raw_args = event.get("op_args")
            if not _is_usable_event_op_args(raw_args):
                raw_args = meta.get("operation_args")
            slot[pid] = {
                "status": "in_progress",
                "start_time": timestamp,
                "end_time": None,
                "duration_seconds": None,
                "input_rows": meta.get("input_rows", event.get("input_rows")),
                "output_rows": None,
                "raw_args": raw_args if _is_usable_event_op_args(raw_args) else None,
                "error_message": None,
            }
        else:
            entry = slot.setdefault(
                pid,
                {
                    "status": "in_progress",
                    "start_time": None,
                    "end_time": None,
                    "duration_seconds": None,
                    "input_rows": None,
                    "output_rows": None,
                    "raw_args": None,
                    "error_message": None,
                },
            )
            if kind == "op_complete":
                entry["status"] = "completed"
                entry["end_time"] = timestamp
                duration = meta.get("duration_seconds", event.get("duration"))
                if duration is None and timestamp is not None and entry["start_time"] is not None:
                    duration = timestamp - entry["start_time"]
                entry["duration_seconds"] = duration
                in_rows = meta.get("input_rows", event.get("input_rows"))
                if in_rows is not None:
                    entry["input_rows"] = in_rows
                out_rows = meta.get("output_rows", event.get("output_rows"))
                if out_rows is not None:
                    entry["output_rows"] = out_rows
            elif kind == "op_failed":
                entry["status"] = "failed"
                entry["end_time"] = timestamp
                entry["error_message"] = event.get("error_message")
            elif kind == "checkpoint_save" and entry["status"] != "failed":
                entry["status"] = "checkpointed"

    operators: list[dict] = []
    for (op_idx, op_name), part_map in sorted(tracked.items(), key=lambda item: (item[0][0], item[0][1])):
        entries = list(part_map.values())
        if len(entries) == 1:
            single = entries[0]
            input_rows = single["input_rows"]
            output_rows = single["output_rows"]
            duration_seconds = single["duration_seconds"]
            op_status = single["status"]
        else:
            input_values = [e["input_rows"] for e in entries]
            output_values = [e["output_rows"] for e in entries]
            duration_values = [e["duration_seconds"] for e in entries]
            input_rows = sum(input_values) if all(v is not None for v in input_values) else None
            output_rows = sum(output_values) if all(v is not None for v in output_values) else None
            duration_seconds = sum(duration_values) if all(v is not None for v in duration_values) else None
            statuses = {e["status"] for e in entries}
            if "failed" in statuses:
                op_status = "failed"
            elif "in_progress" in statuses:
                op_status = "in_progress"
            elif statuses == {"completed"}:
                op_status = "completed"
            elif "checkpointed" in statuses:
                op_status = "checkpointed"
            else:
                op_status = "unknown"

        raw_args = next((e["raw_args"] for e in entries if e["raw_args"] is not None), None)
        if raw_args is not None:
            sanitized = redact_config(raw_args)
            op_args = sanitized if isinstance(sanitized, dict) else {"value": sanitized}
            args_source = "event"
        else:
            matched = _match_recipe_args(op_idx, op_name, recipe_process)
            if matched is not None:
                op_args = matched
                args_source = "recipe_backup"
            else:
                op_args = {}
                args_source = "unavailable"

        operators.append(
            {
                "operation_idx": op_idx,
                "operation_name": op_name,
                "op_args": op_args,
                "args_source": args_source,
                "op_fingerprint": _fingerprint_op(op_name, op_args),
                "input_rows": input_rows,
                "output_rows": output_rows,
                "duration_seconds": duration_seconds,
                "status": op_status,
            }
        )
    return operators


def _load_dag_summary(root: Path, job_start_config: dict) -> dict | None:
    dag_file = root / "dag_execution_plan.json"
    if not dag_file.is_symlink() and dag_file.is_file():
        loaded = _load_json_file(dag_file)
        if isinstance(loaded, dict):
            return {
                "total_nodes": len(loaded.get("nodes") or []),
                "total_edges": len(loaded.get("edges") or []),
                "parallel_groups": len(loaded.get("parallel_groups") or []),
            }
    if any(k in job_start_config for k in ("dag_node_count", "dag_edge_count", "parallel_groups_count")):
        return {
            "total_nodes": job_start_config.get("dag_node_count"),
            "total_edges": job_start_config.get("dag_edge_count"),
            "parallel_groups": job_start_config.get("parallel_groups_count"),
        }
    return None


def _has_trace_files(root: Path) -> bool:
    trace_dir = root / "trace"
    if not trace_dir.is_dir() or trace_dir.is_symlink():
        return False
    return any(p.is_file() and not p.is_symlink() for p in trace_dir.glob("*.jsonl"))


def _has_monitor_files(root: Path) -> bool:
    monitor_dir = root / "monitor"
    if not monitor_dir.is_dir() or monitor_dir.is_symlink():
        return False
    for name in ("metrics.jsonl", "monitor.json"):
        path = monitor_dir / name
        if path.is_file() and not path.is_symlink():
            return True
    return False


def manifest(
    work_dir: str | Path,
    *,
    hash_outputs: bool = False,
    hash_media: bool = False,
    media_keys: list[str] | tuple[str, ...] | None = None,
) -> dict[str, object]:
    """Build a redacted schema v1 execution manifest from a job directory.

    Reads event streams, recipe backups, and optional local output/media digests
    without assuming legacy ``job_summary.json`` exists or importing operators.
    """
    root = Path(work_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"No such directory: {root}")
    resolved_media_keys = DEFAULT_MEDIA_KEYS if media_keys is None else tuple(str(k) for k in media_keys)

    events_file = _find_latest_events_file_in_dir(root)
    all_events = [event for _, event in _records(events_file)] if events_file else []
    snapshot = ProcessingSnapshotAnalyzer(str(root))._snapshot_from_events(all_events)
    attempt_events = _slice_attempt_events(all_events)

    processing_start_meta: dict = {}
    job_start_config: dict = {}
    saw_processing_start = False
    for event in attempt_events:
        kind = event.get("event_type")
        if kind == "processing_start":
            saw_processing_start = True
            if isinstance(event.get("metadata"), dict):
                processing_start_meta = event["metadata"]
        elif kind == "job_start" and isinstance(event.get("config"), dict):
            job_start_config = event["config"]

    recipe_source, raw_recipe_config, cli_args = _load_recipe_source(root, attempt_events)
    redacted_raw = redact_config(raw_recipe_config)
    redacted_config = redacted_raw if isinstance(redacted_raw, dict) else {}
    recipe_process = _parse_recipe_process(redacted_config.get("process"))
    recipe_fingerprint = _sha256_json(strip_work_dir(redacted_config)) if redacted_config else None
    process_fingerprint = _sha256_json([item["op_fingerprint"] for item in recipe_process]) if recipe_process else None

    redacted_job_start = redact_config(job_start_config)
    redacted_job_start_cfg = redacted_job_start if isinstance(redacted_job_start, dict) else {}

    operators = _extract_operators(attempt_events, recipe_process)

    dataset_path = redacted_config.get("dataset_path")
    if dataset_path is None:
        dataset_path = redacted_job_start_cfg.get("dataset_path")
    dataset_cfg = redacted_config.get("dataset")
    if dataset_cfg is None:
        dataset_cfg = redacted_job_start_cfg.get("dataset")

    result_dict = snapshot.result if isinstance(snapshot.result, dict) else None
    input_rows = result_dict.get("input_rows") if result_dict else None
    if input_rows is None and operators and operators[0]["input_rows"] is not None:
        input_rows = operators[0]["input_rows"]
    if input_rows is None and snapshot.partition_statuses:
        counts = [part.sample_count for part in snapshot.partition_statuses.values()]
        if counts and all(count is not None for count in counts):
            input_rows = sum(counts)

    output_artifacts = list((result_dict or {}).get("artifacts", []))
    output_art_paths = [
        str(item["path"]) for item in output_artifacts if item.get("kind") == "output" and item.get("path")
    ]
    output_path = snapshot.output_path
    if output_path is None and len(output_art_paths) == 1:
        output_path = output_art_paths[0]
    if output_path is None and not output_art_paths:
        cfg_export_path = redacted_config.get("export_path")
        if isinstance(cfg_export_path, str) and cfg_export_path:
            allow_cfg_fallback = events_file is None or (not saw_processing_start and result_dict is None)
            if allow_cfg_fallback:
                if _is_remote_uri(cfg_export_path):
                    output_path = cfg_export_path
                else:
                    status_probe, _, _ = _resolve_output_files(root, cfg_export_path, [])
                    if status_probe == "ok":
                        output_path = cfg_export_path
    if output_path is not None and not output_art_paths:
        output_artifacts.append({"kind": "output", "path": str(output_path)})

    content_digest = None
    media_digest = None
    if hash_outputs or hash_media:
        content_digest, media_digest = _digest_outputs(
            root,
            output_path,
            output_artifacts,
            compute_content=hash_outputs,
            compute_media=hash_media,
            media_keys=resolved_media_keys,
            input_dataset_path=dataset_path if isinstance(dataset_path, str) else None,
        )

    output_rows = result_dict.get("output_rows") if result_dict else None
    if output_rows is None and operators and operators[-1]["output_rows"] is not None:
        output_rows = operators[-1]["output_rows"]
    if output_rows is None and content_digest and content_digest.get("status") == "ok":
        output_rows = content_digest.get("row_count")

    executor_type = redacted_job_start_cfg.get("executor_type") or redacted_config.get("executor_type")
    if executor_type is None and saw_processing_start:
        executor_type = "default"

    open_tracer = processing_start_meta.get("open_tracer")
    if open_tracer is None:
        open_tracer = redacted_config.get("open_tracer")
    if open_tracer is None and _has_trace_files(root):
        open_tracer = True

    open_monitor = processing_start_meta.get("open_monitor")
    if open_monitor is None:
        open_monitor = redacted_config.get("open_monitor")
    if open_monitor is None and _has_monitor_files(root):
        open_monitor = True

    partitions = None
    if snapshot.planned_partitions is not None or snapshot.total_partitions > 0:
        partitions = {
            "total": snapshot.total_partitions,
            "completed": snapshot.completed_partitions,
            "failed": snapshot.failed_partitions,
        }

    status_name = {
        ProcessingStatus.NOT_STARTED: "unknown",
        ProcessingStatus.IN_PROGRESS: "started",
    }.get(snapshot.overall_status, snapshot.overall_status.value)

    return {
        "schema_version": 1,
        "work_dir": str(root),
        "job_id": snapshot.job_id if events_file else root.name,
        "status": status_name,
        "phase": snapshot.phase,
        "timing": {
            "start_time": snapshot.job_start_time,
            "end_time": snapshot.job_end_time,
            "duration_seconds": snapshot.total_duration,
            "updated_at": snapshot.updated_at,
        },
        "error_message": snapshot.error_message,
        "recipe": {
            "source": recipe_source,
            "fingerprint": recipe_fingerprint,
            "process_fingerprint": process_fingerprint,
            "config": redacted_config,
            "process": recipe_process,
            "cli_arguments": cli_args,
        },
        "operators": operators,
        "input": {
            "dataset_path": dataset_path,
            "dataset": dataset_cfg,
            "input_rows": input_rows,
        },
        "output": {
            "output_path": output_path,
            "output_rows": output_rows,
            "artifacts": output_artifacts,
            "content_digest": content_digest,
            "media_digest": media_digest,
        },
        "environment": {
            "executor_type": executor_type,
            "task": snapshot.task,
            "open_tracer": open_tracer,
            "open_monitor": open_monitor,
            "dag_summary": _load_dag_summary(root, redacted_job_start_cfg),
            "partitions": partitions,
        },
    }
