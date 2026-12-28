"""Helpers for token-budget data mixing.

These helpers are intentionally dependency-light so they can be unit-tested
without loading a full Data-Juicer pipeline. The CLI in
``tools/postprocess/data_mixture.py`` wires them to a loaded dataset.
"""

import hashlib
import json
import math
import random
import shutil
import tempfile
from itertools import groupby
from pathlib import Path
from typing import Callable, Iterable, List, Sequence
from uuid import uuid4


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
