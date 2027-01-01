"""
Stream local JSONL with stdlib :func:`json.loads`, skipping bad lines.

Used when HuggingFace's JSON builder (ujson) fails on some rows or when you
need per-line fault tolerance. Output is a normal :class:`datasets.Dataset`,
so downstream operators behave the same as with the default JSONL loader.
"""

from __future__ import annotations

import codecs
import gzip
import json
import os
import traceback
from itertools import islice
from typing import Any, BinaryIO, Dict, Generator, Iterator, List, Tuple

import pyarrow as pa
import zstandard as zstd
from datasets import Dataset, Features
from datasets.exceptions import DatasetGenerationError
from datasets.features import Json
from datasets.fingerprint import Hasher

from data_juicer.utils.constant import Fields

# Keys produced by :func:`data_juicer.utils.file_utils.find_files_with_suffix`
JSONL_LENIENT_EXTENSIONS = frozenset({".jsonl", ".jsonl.gz", ".jsonl.zst"})


_READ_SIZE = 64 * 1024


def _decode_block(block: bytearray, *, first: bool) -> Iterator[str | None]:
    """Decode complete lines together. Retry per line only if the block contains invalid UTF-8."""
    if first and block.startswith(codecs.BOM_UTF8):
        del block[: len(codecs.BOM_UTF8)]
    try:
        text = block.decode("utf-8")
    except UnicodeDecodeError:
        # Split on CR, LF or CRLF before decoding so one bad line cannot hide its neighbors.
        for raw in block.splitlines():
            try:
                line = raw.decode("utf-8")
            except UnicodeDecodeError:
                line = None
            yield line
        return

    # str.splitlines() would also split valid JSON strings containing e.g. U+2028.
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    if not lines[-1]:
        lines.pop()
    yield from lines


def _decode_lines(stream: BinaryIO) -> Iterator[str | None]:
    """Buffer a partial line without rescanning it. Yield None for each invalid line."""
    pending = bytearray()
    first = True
    after_cr = False
    while block := stream.read(_READ_SIZE):
        if after_cr and block.startswith(b"\n"):
            block = block[1:]
        after_cr = block.endswith(b"\r")
        end = max(block.rfind(b"\n"), block.rfind(b"\r")) + 1
        if not end:
            pending.extend(block)
            continue
        pending.extend(block[:end])
        yield from _decode_block(pending, first=first)
        first = False
        pending = bytearray(block[end:])
    if pending:
        yield from _decode_block(pending, first=first)


def _iter_text_lines(path: str) -> Iterator[str | None]:
    lower_path = path.lower()
    if lower_path.endswith(".jsonl.gz"):
        with gzip.open(path, "rb") as handle:
            yield from _decode_lines(handle)
    elif lower_path.endswith(".jsonl.zst"):
        with open(path, "rb") as compressed:
            dctx = zstd.ZstdDecompressor()
            with dctx.stream_reader(compressed) as reader:
                yield from _decode_lines(reader)
    else:
        with open(path, "rb") as handle:
            yield from _decode_lines(handle)


def iter_lenient_jsonl_records(
    file_ext_pairs: List[Tuple[str, str]],
    *,
    add_suffix_column: bool,
    log_after: int | None = 0,
) -> Generator[Dict[str, Any], None, None]:
    """
    Yield one dict per valid JSON object line.

    :param file_ext_pairs: ``(file_path, ext_key)`` where ``ext_key`` is the
        suffix key from ``find_files_with_suffix`` (e.g. ``\".jsonl\"``).
    :param add_suffix_column: if True, set ``Fields.suffix`` to match the
        default HF loader (``\".\" + ext_key.strip(\".\")``).
    :param log_after: omit duplicate warnings when replaying this many valid
        records, or use None for a silent schema scan.
    """
    # Use stdlib logging inside generator for pickle compatibility with dill.
    # loguru Logger contains multiprocessing.Condition which cannot be pickled.
    import logging

    _logger = logging.getLogger(__name__)

    skipped = 0
    for path, ext_key in file_ext_pairs:
        if not os.path.isfile(path):
            if log_after == 0:
                _logger.warning(f"[lenient jsonl] missing file, skip: {path}")
            continue
        suffix_val = ("." + ext_key.strip(".")) if add_suffix_column else None
        try:
            line_iter = _iter_text_lines(path)
        except OSError as exc:
            _logger.error(f"[lenient jsonl] cannot open {path}: {exc}")
            continue
        for lineno, line in enumerate(line_iter, 1):
            if line is None:
                skipped += 1
                if log_after == 0:
                    _logger.warning(f"[lenient jsonl] skip {path}:{lineno}: invalid UTF-8")
                continue
            chunk = line.strip()
            if not chunk:
                continue
            try:
                obj = json.loads(chunk)
            except (json.JSONDecodeError, ValueError) as exc:
                skipped += 1
                if log_after == 0:
                    _logger.warning(f"[lenient jsonl] skip {path}:{lineno}: {exc}")
                continue
            if not isinstance(obj, dict):
                skipped += 1
                typ = type(obj).__name__
                if log_after == 0:
                    _logger.warning(f"[lenient jsonl] skip {path}:{lineno}: " f"expected JSON object, got {typ}")
                continue
            if log_after:
                log_after -= 1
            if suffix_val is not None:
                row = dict(obj)
                row[Fields.suffix] = suffix_val
                yield row
            else:
                yield obj

    if skipped and log_after == 0:
        _logger.info(f"[lenient jsonl] finished with {skipped} skipped line(s) " "(see warnings above)")


class _VaryingColumns(Exception):
    pass


def _infer_features(pairs, add_suffix) -> Features | None:
    """Infer every shard's optional columns in bounded blocks."""
    records = iter_lenient_jsonl_records(pairs, add_suffix_column=add_suffix, log_after=None)
    fields = {}
    mixed = set()
    while block := list(islice(records, 1000)):
        # Arrow and datasets both use the first mapping to choose columns.
        columns = {}
        for row in block:
            for key, value in row.items():
                columns.setdefault(key, []).append(value)
        for key, values in columns.items():
            if key in mixed:
                continue
            previous = fields.setdefault(key, pa.field(key, pa.null()))
            try:
                current = pa.field(key, pa.array(values).type)
                fields[key] = pa.unify_schemas(
                    [pa.schema([previous]), pa.schema([current])], promote_options="permissive"
                ).field(key)
            except (pa.ArrowInvalid, pa.ArrowTypeError, pa.ArrowNotImplementedError, OverflowError):
                # A heterogeneous column must not hide unrelated optional fields.
                mixed.add(key)
    features = Features.from_arrow_schema(pa.schema(fields.values()))
    for key in mixed:
        features[key] = Json()
    return features or None


def _gen(pairs, add_suffix, replay=0):
    records = iter_lenient_jsonl_records(pairs, add_suffix_column=add_suffix, log_after=replay)
    if replay:
        yield from records
        return

    # Fast path for fixed-column files. Datasets silently drops any key
    # missing from the first record, so restart with an explicit schema
    # before accepting a differing row.
    first = next(records, None)
    if first is None:
        return
    columns = first.keys()
    yield first
    for count, row in enumerate(records, 2):
        if row.keys() != columns:
            # The retry traceback can keep the first reader open on Windows.
            records.close()
            raise _VaryingColumns(count)
        yield row


def dataset_from_lenient_jsonl_files(
    file_ext_pairs: List[Tuple[str, str]],
    *,
    add_suffix_column: bool,
) -> Dataset:
    """Build a :class:`datasets.Dataset` by streaming all given JSONL files."""

    def _file_stat(path):
        try:
            st = os.stat(path)
        except OSError:
            return None
        return (st.st_mtime_ns, st.st_size)

    # Tuples keep datasets from splitting the inputs into independent shards.
    # Share one cache key across both attempts so later processes can use the
    # finished dataset without rescanning the input to discover its schema.
    pairs = tuple(file_ext_pairs)
    stats = tuple((os.path.abspath(path), _file_stat(path)) for path, _ in pairs)
    kwargs = {"pairs": pairs, "add_suffix": add_suffix_column}
    # As before, same-size rewrites preserving mtime are not detected.
    fingerprint = Hasher.hash(("data-juicer-lenient-jsonl-v1", kwargs, stats))
    try:
        return Dataset.from_generator(_gen, gen_kwargs=kwargs, fingerprint=fingerprint)
    except (DatasetGenerationError, PermissionError) as exc:
        # Windows can report a sharing violation while removing the unfinished Arrow file.
        error = exc
        if isinstance(exc, PermissionError):
            error = exc.__context__
            if (
                getattr(exc, "winerror", None) != 32
                or not isinstance(error, DatasetGenerationError)
                or not isinstance(error.__cause__, pa.ArrowInvalid)
            ):
                raise
        cause = error.__cause__
        # Finalizing the partial Arrow writer can mask the generator exception.
        if isinstance(cause, pa.ArrowInvalid):
            cause = cause.__context__
        if not isinstance(cause, _VaryingColumns):
            raise
        if isinstance(exc, PermissionError):
            # Release the writer retained by the traceback before reusing the cache path.
            traceback.clear_frames(error.__cause__.__traceback__)
        kwargs["replay"] = cause.args[0]

    features = _infer_features(pairs, add_suffix_column)
    return Dataset.from_generator(_gen, features=features, gen_kwargs=kwargs, fingerprint=fingerprint)
