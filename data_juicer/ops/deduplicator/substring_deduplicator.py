import os
import sys
from collections import OrderedDict
from contextlib import closing
from typing import Optional

import pyarrow as pa

from ..base_op import OPERATORS, Deduplicator
from ._substring_span_index import (
    ExternalSpanIndex,
    build_audit_record,
    merge_intervals,
    rewrite_text_from_spans,
)

OP_NAME = "substring_deduplicator"
_TEMP_DOC_LEN_COL = "__dj__substring_doc_len__"


def _audit_type(id_type):
    integer = pa.int64()
    reference = pa.struct([("source_doc_idx", integer), ("start", integer), ("end", integer)])
    fields = [
        ("duplicate_spans", pa.list_(pa.list_(integer))),
        ("duplicate_char_count", integer),
        ("duplicate_ratio", pa.float64()),
        ("source_doc_indices", pa.list_(integer)),
        ("source_references", pa.list_(reference)),
    ]
    if id_type is not None:
        fields.append(("source_doc_ids", pa.list_(id_type)))
    return pa.struct(fields)


class _Column:
    """Read a projected Arrow column in logical dataset order, including shuffled views."""

    def __init__(self, dataset, name):
        projected = dataset.select_columns([name])
        self.data = projected.data.column(name)
        indices = getattr(projected, "_indices", None)
        self.indices = indices.column(0) if indices is not None else None

    def __call__(self, index):
        if self.indices is not None:
            index = self.indices[index].as_py()
        return self.data[index].as_py()


class _TextReader:
    """Keep a byte-bounded LRU of decoded strings for random window verification."""

    def __init__(self, dataset, key, max_memory_bytes):
        self.column = _Column(dataset, key)
        self.limit = min(max(4 << 20, max_memory_bytes // 4), 32 << 20)
        self.cache = OrderedDict()
        self.size = 0

    def get_text(self, index):
        text = self.cache.get(index)
        if text is not None:
            self.cache.move_to_end(index)
            return text
        text = self.column(index)
        if not isinstance(text, str):
            raise ValueError(f"Expected string text at row {index}")
        size = sys.getsizeof(text)
        if size <= self.limit:
            while self.size + size > self.limit:
                _, old = self.cache.popitem(last=False)
                self.size -= sys.getsizeof(old)
            self.cache[index] = text
            self.size += size
        return text


def _check_dataset(dataset):
    if (
        type(dataset).__name__ == "RayDataset"
        or not hasattr(dataset, "select_columns")
        or not hasattr(dataset, "__len__")
    ):
        raise NotImplementedError(
            "SubstringDeduplicator supports standalone ('default') execution only; "
            "use RaySubstringDeduplicator for Ray datasets."
        )


def _source_ids(dataset, key):
    if key is None:
        return None, None
    if key not in dataset.column_names:
        raise ValueError(f"Missing source ID column {key!r}")
    ids = _Column(dataset, key)
    dtype = ids.data.type
    if pa.types.is_null(dtype) and not len(dataset):
        dtype = pa.string()
    if not (pa.types.is_integer(dtype) or pa.types.is_string(dtype) or pa.types.is_large_string(dtype)):
        raise ValueError("Source IDs must be uniformly integers or strings")
    if ids.data.null_count and any(ids(i) is None for i in range(len(dataset))):
        raise ValueError("Source IDs must be non-null")
    return ids, dtype


@OPERATORS.register_module(OP_NAME)
class SubstringDeduplicator(Deduplicator):
    """Finds exact repeated text spans across documents.

    Each Unicode window belongs to its earliest document in input order.
    Later occurrences are verified against the original text, even across
    line breaks. Audit mode preserves every row and records half-open offsets.
    Rewrite mode replaces each merged span once.
    """

    _supported_exec_modes = ("default",)
    _inline_single_cpu_hash = True

    def __init__(
        self,
        min_length: int = 50,
        action: str = "audit",
        replacement_separator: str = "",
        audit_field: Optional[str] = "substring_dedup_audit",
        source_id_key: Optional[str] = None,
        max_memory_bytes: int = 64 * 1024 * 1024,
        num_spill_partitions: int = 64,
        temp_dir: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """Initialize the standalone exact substring deduplicator.

        :param min_length: Minimum number of contiguous Unicode code points to match.
        :param action: Keep text and audit matches ("audit") or replace matches ("rewrite").
        :param replacement_separator: Insert this string once per merged duplicate span.
        :param audit_field: Audit column name. Set to None to disable it in rewrite mode.
        :param source_id_key: Optional column of non-null string or integer identifiers.
        :param max_memory_bytes: Posting buffer budget in bytes, at least 1024.
        :param num_spill_partitions: Number of external partitions, from 1 to 256.
        :param temp_dir: Parent directory for temporary spill files.
        """
        super().__init__(*args, **kwargs)
        if type(min_length) is not int or min_length < 1:
            raise ValueError("min_length must be a positive integer")
        if not isinstance(action, str) or action not in ("audit", "rewrite"):
            raise ValueError("action must be 'audit' or 'rewrite'")
        if not isinstance(replacement_separator, str):
            raise ValueError("replacement_separator must be a string")
        if source_id_key is not None and (not isinstance(source_id_key, str) or not source_id_key):
            raise ValueError("source_id_key must be a non-empty string or None")
        if action == "audit" or audit_field is not None:
            if not isinstance(audit_field, str) or not audit_field or audit_field in (self.text_key, source_id_key):
                raise ValueError("audit_field must be a non-empty column name distinct from text and source IDs")
        if _TEMP_DOC_LEN_COL in (self.text_key, source_id_key, audit_field):
            raise ValueError(f"{_TEMP_DOC_LEN_COL} is reserved for internal use")
        if type(max_memory_bytes) is not int or max_memory_bytes < 1024:
            raise ValueError("max_memory_bytes must be an integer of at least 1024")
        if type(num_spill_partitions) is not int or not 1 <= num_spill_partitions <= 256:
            raise ValueError("num_spill_partitions must be an integer in [1, 256]")
        if temp_dir is not None:
            try:
                temp_dir = os.fspath(temp_dir)
            except TypeError as exc:
                raise ValueError("temp_dir must be a non-empty string or path") from exc
            if not isinstance(temp_dir, str) or not temp_dir:
                raise ValueError("temp_dir must be a non-empty string or path")
        self.min_length = min_length
        self.action = action
        self.replacement_separator = replacement_separator
        self.audit_field = audit_field
        self.source_id_key = source_id_key
        self.max_memory_bytes = max_memory_bytes
        self.num_spill_partitions = num_spill_partitions
        self.temp_dir = temp_dir
        self._last_index_stats = {}

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        _check_dataset(dataset)
        return super().run(dataset, exporter=exporter, tracer=tracer, reduce=reduce)

    def compute_hash(self, sample):
        """Validate each row and store only its length until the global scan."""
        if self.text_key not in sample or not isinstance(sample[self.text_key], str):
            raise ValueError(f"Expected a string in column {self.text_key!r}")
        sample[_TEMP_DOC_LEN_COL] = len(sample[self.text_key])
        return sample

    def process(self, dataset, show_num=0):
        """Audit or replace verified matches and optionally sample original text pairs."""
        _check_dataset(dataset)
        if self.text_key not in dataset.column_names:
            raise ValueError(f"Missing text column {self.text_key!r}")
        if _TEMP_DOC_LEN_COL in dataset.column_names:
            dataset = dataset.remove_columns([_TEMP_DOC_LEN_COL])
        reader = _TextReader(dataset, self.text_key, self.max_memory_bytes)
        ids, id_type = _source_ids(dataset, self.source_id_key)
        index = ExternalSpanIndex(
            reader, len(dataset), self.min_length, self.max_memory_bytes, self.num_spill_partitions, self.temp_dir
        )
        try:
            with closing(index.iter_doc_spans(len(dataset))) as rows:
                return self._output(dataset, rows, reader, ids, id_type, show_num)
        finally:
            self._last_index_stats = {
                "spilled": index.spilled,
                "peak_scratch_bytes": index.peak_scratch_bytes,
                "total_postings": index.total_postings,
                "collision_spills": index.collision_spills,
                "oversized_partitions": index.oversized_partitions,
            }

    def _output(self, dataset, rows, reader, ids, id_type, show_num):
        # Convert bounded batches to typed Arrow chunks instead of retaining
        # the whole corpus as Python strings and nested dictionaries.
        audit_type = _audit_type(id_type)
        text_type = reader.column.data.type
        pairs = {}
        audits, texts = [], []
        audit_chunks, text_chunks = [], []
        for doc, refs in rows:
            text = reader.get_text(doc)
            if refs and len(pairs) < show_num:
                owner = min(o for o, _, _ in refs)
                pairs[f"{owner}->{doc}"] = [reader.get_text(owner), text]
            if self.audit_field is not None:
                audits.append(build_audit_record(len(text), refs, ids))
            if self.action == "rewrite":
                spans = audits[-1]["duplicate_spans"] if audits else merge_intervals([(s, e) for _, s, e in refs])
                texts.append(rewrite_text_from_spans(text, spans, self.replacement_separator))
            if (doc + 1) % 256 == 0 or doc + 1 == len(dataset):
                if audits:
                    audit_chunks.append(pa.array(audits, type=audit_type))
                    audits.clear()
                if texts:
                    text_chunks.append(pa.array(texts, type=text_type))
                    texts.clear()
        if self.audit_field is not None:
            if self.audit_field in dataset.column_names:
                dataset = dataset.remove_columns([self.audit_field])
            dataset = dataset.add_column(self.audit_field, pa.chunked_array(audit_chunks, type=audit_type))
        if self.action == "rewrite" and len(dataset):
            names = dataset.column_names
            # Removing the only column first would also discard the row count.
            dataset = dataset.add_column(_TEMP_DOC_LEN_COL, pa.chunked_array(text_chunks, type=text_type))
            dataset = dataset.remove_columns([self.text_key]).rename_column(_TEMP_DOC_LEN_COL, self.text_key)
            dataset = dataset.select_columns(names)
        return dataset, pairs
