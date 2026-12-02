"""Verify pooled contamination scores and identify the best matching reference line."""

import argparse
import hashlib
import heapq
import json
import math
import unicodedata
from collections import Counter
from itertools import groupby, islice, pairwise
from operator import itemgetter
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from tools.postprocess.contamination_review import (
    _atomic_output,
    _file_version,
    _is_json_score_type,
    _project_json_scores,
    build_review_queue,
)

EVIDENCE_COLUMN = "reference_evidence"
EVIDENCE_TYPE = pa.struct(
    [
        pa.field("reference_line", pa.int64()),
        pa.field("matching_ngram_count", pa.int64()),
        pa.field("overlap_ratio", pa.float64()),
    ]
)


def _normalize_text(text, lowercase, normalize_whitespace):
    if not isinstance(text, str):
        raise ValueError("expected string text in candidates and references")
    text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if normalize_whitespace:
        text = " ".join(text.split())
    return text


def _grams(text, size):
    return {text[i : i + size] for i in range(len(text) - size + 1)}


_REFERENCE_BATCH_CHARS = 128 * 1024
_NGRAM_BITMAP_SIZE = 1 << 22


def _codepoints(text):
    return np.frombuffer(text.encode("utf-32-le", "surrogatepass"), dtype="<u4")


def _ngram_bucket_ids(columns, length):
    hashes = np.zeros(length, dtype=np.uint32)
    for column in columns:
        np.multiply(hashes, 16777619, out=hashes)
        np.bitwise_xor(hashes, column, out=hashes)
    return hashes & (_NGRAM_BITMAP_SIZE - 1)


def _ngram_bitmap(grams, size):
    bitmap = np.zeros(_NGRAM_BITMAP_SIZE, dtype=np.bool_)
    iterator = iter(grams)
    while chunk := list(islice(iterator, 8192)):
        columns = _codepoints("".join(chunk)).reshape(-1, size).T
        bitmap[_ngram_bucket_ids(columns, len(chunk))] = True
    return bitmap


def _screen_positions(text, size, bitmap):
    chars = _codepoints(text)
    count = len(chars) - size + 1
    columns = (chars[offset : offset + count] for offset in range(size))
    return np.flatnonzero(bitmap[_ngram_bucket_ids(columns, count)])


def _screen_reference_batch(batch, size, bitmap):
    lines, texts = zip(*batch, strict=True)
    ends = np.cumsum([len(text) for text in texts])
    starts = np.r_[0, ends[:-1]]
    positions = _screen_positions("".join(texts), size, bitmap)
    rows = np.searchsorted(ends, positions, side="right")
    valid = positions + size <= ends[rows]
    rows, positions = rows[valid], positions[valid]
    offsets = (positions - starts[rows]).tolist()
    for row, hits in groupby(zip(rows.tolist(), offsets, strict=True), key=itemgetter(0)):
        text = texts[row]
        yield lines[row], {text[offset : offset + size] for _, offset in hits}


def _long_reference_matches(text, size, postings, bitmap):
    windows = len(text) - size + 1
    if bitmap is None:
        return postings.keys() & (text[i : i + size] for i in range(windows))

    matches = set()
    # Partition window starts. The overlap supplies the final window of each tile.
    for start in range(0, windows, _REFERENCE_BATCH_CHARS):
        tile = text[start : start + _REFERENCE_BATCH_CHARS + size - 1]
        hits = _screen_positions(tile, size, bitmap)
        matches.update(postings.keys() & (tile[i : i + size] for i in hits.tolist()))
    return matches


def _reference_grams(reference, digest, size, field, postings, lowercase, normalize_whitespace):
    # Fingerprints screen only negatives. Every surviving window still uses
    # the exact character string when it is looked up in the postings.
    bitmap = None
    if 6 <= size <= 32 and 0 < len(postings) <= _NGRAM_BITMAP_SIZE // 4:
        if reference.stat().st_size >= _REFERENCE_BATCH_CHARS:
            bitmap = _ngram_bitmap(postings, size)
    batch = []
    chars = 0
    with reference.open("rb") as stream:
        for line, raw in enumerate(stream, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            record = json.loads(raw)
            if not isinstance(record, dict) or field not in record:
                raise ValueError(f"missing reference field {field!r} at line {line}")
            text = _normalize_text(record[field], lowercase, normalize_whitespace)
            if not postings or len(text) < size:
                continue
            if batch and chars + len(text) > _REFERENCE_BATCH_CHARS:
                yield from _screen_reference_batch(batch, size, bitmap)
                batch.clear()
                chars = 0
            if len(text) > _REFERENCE_BATCH_CHARS:
                yield line, _long_reference_matches(text, size, postings, bitmap)
            elif bitmap is None:
                yield line, _grams(text, size)
            else:
                batch.append((line, text))
                chars += len(text)
    if batch:
        yield from _screen_reference_batch(batch, size, bitmap)


def reference_evidence(texts, reference, size, reference_text_key, *, lowercase=True, normalize_whitespace=True):
    """Find exact per-reference matches with memory bounded by the candidate n-grams."""
    positions = []
    sizes = []
    postings = {}
    query_ids = {}
    for text in texts:
        normalized = _normalize_text(text, lowercase, normalize_whitespace)
        index = query_ids.get(normalized)
        if index is None:
            index = len(sizes)
            query_ids[normalized] = index
            query = _grams(normalized, size)
            sizes.append(len(query))
            for gram in query:
                posting = postings.get(gram)
                if posting is None:
                    postings[gram] = index
                elif isinstance(posting, int):
                    postings[gram] = [posting, index]
                else:
                    posting.append(index)
        positions.append(index)
    del query_ids

    matches = [0] * len(sizes)
    lines = [None] * len(sizes)
    seen = set()
    digest = hashlib.sha256()
    for line_number, grams in _reference_grams(
        reference, digest, size, reference_text_key, postings, lowercase, normalize_whitespace
    ):
        counts = Counter()
        for gram in grams:
            posting = postings.get(gram)
            if posting is None:
                continue
            seen.add(gram)
            if isinstance(posting, int):
                counts[posting] += 1
            else:
                counts.update(posting)
        for index, overlap in counts.items():
            if overlap > matches[index]:
                matches[index] = overlap
                lines[index] = line_number

    pooled = Counter()
    for gram in seen:
        posting = postings[gram]
        if isinstance(posting, int):
            pooled[posting] += 1
        else:
            pooled.update(posting)
    evidence = [
        {
            "reference_line": lines[index],
            "matching_ngram_count": matches[index],
            "overlap_ratio": matches[index] / sizes[index] if sizes[index] else 0.0,
        }
        for index in positions
    ]
    return evidence, [pooled[index] for index in positions], [sizes[index] for index in positions], digest.hexdigest()


def _first_certified_prefix(evidence, ratios, counts, budget):
    # Each next pooled score upper-bounds all later single-reference scores.
    top = []
    for index, (ratio, count) in enumerate(zip(ratios, counts, strict=True)):
        if len(top) == budget and top[0][:2] >= (ratio, count):
            return [-row for _, _, row in sorted(top, reverse=True)], index
        if index == len(evidence) - 1:
            break
        row = evidence[index]
        priority = (row["overlap_ratio"], row["matching_ngram_count"], -index)
        if len(top) < budget:
            heapq.heappush(top, priority)
        elif priority > top[0]:
            heapq.heapreplace(top, priority)
    raise ValueError("the pooled boundary can outrank the reranked queue; increase the shortlist")


def _reference_selection(
    table,
    reference,
    *,
    ngram_size=13,
    text_key="text",
    reference_text_key="text",
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    lowercase=True,
    normalize_whitespace=True,
    budget=None,
    certify_tail=False,
):
    if ngram_size <= 0 or (budget is not None and budget <= 0):
        raise ValueError("n-gram size and optional budget must be positive")
    if EVIDENCE_COLUMN in table.column_names:
        raise ValueError(f"candidate file already has a {EVIDENCE_COLUMN!r} column")
    if text_key not in table.column_names or Fields.stats not in table.column_names:
        raise ValueError("expected candidate text and score columns")
    stats = table[Fields.stats]
    if _is_json_score_type(stats.type):
        stats = _project_json_scores(stats, ratio_key, count_key, context="candidate scores")
    else:
        stats = stats.combine_chunks()
    if not pa.types.is_struct(stats.type) or stats.type.get_field_index(ratio_key) < 0:
        raise ValueError(f"expected a {ratio_key!r} field in {Fields.stats!r}")
    if not pa.types.is_floating(stats.type.field(ratio_key).type):
        raise ValueError(f"expected floating-point pooled overlap field {ratio_key!r}")
    if certify_tail and (budget is None or len(table) <= budget):
        raise ValueError("tail certification requires a budget and an extra pooled-score boundary row")
    if certify_tail and not pa.types.is_float64(stats.type.field(ratio_key).type):
        raise ValueError("tail certification requires double-precision pooled overlap scores")
    ratios = stats.field(ratio_key).to_pylist()
    counts = stats.field(count_key).to_pylist() if stats.type.get_field_index(count_key) >= 0 else [None] * len(table)
    evidence, pooled, sizes, digest = reference_evidence(
        table[text_key].to_pylist(),
        reference,
        ngram_size,
        reference_text_key,
        lowercase=lowercase,
        normalize_whitespace=normalize_whitespace,
    )
    for index, (ratio, count, pooled_count, size) in enumerate(zip(ratios, counts, pooled, sizes, strict=True)):
        expected = pooled_count / size if size else 0.0
        if ratio is None or not math.isclose(ratio, expected, rel_tol=1e-6, abs_tol=1e-8):
            raise ValueError(
                f"pooled overlap differs at candidate row {index + 1}; verify the reference and score settings"
            )
        if count is not None and count != pooled_count:
            raise ValueError(f"pooled matching n-gram count differs at candidate row {index + 1}")
        if certify_tail and (ratio != expected or count != pooled_count):
            raise ValueError("tail certification requires exact pooled overlap scores and counts")

    if certify_tail and any(left < right for left, right in pairwise(zip(ratios, counts, strict=True))):
        raise ValueError("tail certification requires a shortlist in pooled score order")

    certified_window = None
    ranked = None
    if certify_tail:
        ranked, certified_window = _first_certified_prefix(evidence, ratios, counts, budget)
    elif budget is not None:
        # Python's stable sort preserves the original shortlist order on ties.
        ranked = sorted(
            range(len(evidence)),
            key=lambda index: (evidence[index]["overlap_ratio"], evidence[index]["matching_ngram_count"]),
            reverse=True,
        )[:budget]
    if ranked is not None:
        evidence = [evidence[index] for index in ranked]
    metadata = dict(table.schema.metadata or {})
    metadata.pop(b"huggingface", None)
    metadata.pop(b"pandas", None)
    metadata[b"reference_evidence"] = json.dumps(
        {
            "sha256": digest,
            "char_ngram": ngram_size,
            "lowercase": lowercase,
            "normalize_whitespace": normalize_whitespace,
            "reference_text_key": reference_text_key,
            "certified_against_tail": certify_tail,
            "certified_candidate_window": certified_window,
        },
        sort_keys=True,
    ).encode("utf-8")
    return ranked, pa.array(evidence, type=EVIDENCE_TYPE), metadata


def _annotate_table(table, reference, **options):
    ranked, evidence, metadata = _reference_selection(table, reference, **options)
    if ranked is not None:
        table = table.take(pa.array(ranked, type=pa.int64()))
    return table.append_column(EVIDENCE_COLUMN, evidence).replace_schema_metadata(metadata)


def _contains_dictionary(data_type):
    if pa.types.is_dictionary(data_type):
        return True
    if isinstance(data_type, pa.ExtensionType):
        return _contains_dictionary(data_type.storage_type)
    return any(_contains_dictionary(data_type.field(index).type) for index in range(data_type.num_fields))


def enrich_reference_evidence(candidates, reference, output, **options):
    """Add evidence and optionally rerank the supplied shortlist by one-reference overlap."""
    candidates, reference, output = (Path(path).resolve() for path in (candidates, reference, output))
    if output in (candidates, reference):
        raise ValueError("output must be distinct from the candidate and reference files")
    candidate_version, reference_version = _file_version(candidates), _file_version(reference)
    table = _annotate_table(pq.read_table(candidates), reference, **options)
    with _atomic_output(output) as temporary:
        pq.write_table(table, temporary)
        if _file_version(candidates) != candidate_version or _file_version(reference) != reference_version:
            raise ValueError("candidate or reference file changed during evidence generation")
    return table.num_rows


def rerank_review_manifests(
    shard_manifest,
    reference,
    output,
    *,
    budget,
    candidate_window,
    threshold,
    unique_id_key=None,
    payload_columns=None,
    union_payload_columns=False,
    require_score_provenance=False,
    ratio_key=StatsKeys.contamination_ratio,
    count_key=StatsKeys.contamination_ngram_count,
    **options,
):
    """Build and rerank a single pooled shortlist, certifying before publishing."""
    reference, output = (Path(path).resolve() for path in (reference, output))
    if reference == output:
        raise ValueError("output must be distinct from the reference file")
    if budget is None or budget <= 0 or candidate_window is None or candidate_window < budget or threshold is None:
        raise ValueError(
            "manifest reranking requires a threshold and a candidate window at least as large as the budget"
        )
    reference_version = _file_version(reference)

    def materialize(schema, load_queue, can_project):
        evidence_fields = {Fields.stats, options.get("text_key", "text"), "id", unique_id_key}
        # Keep the same dictionary entries when taking the final rows.
        evidence_fields.update(field.name for field in schema if _contains_dictionary(field.type))
        early_columns = [name for name in schema.names if name in evidence_fields]
        late_columns = [name for name in schema.names if name not in evidence_fields]
        selection_options = {"budget": budget, "ratio_key": ratio_key, "count_key": count_key, **options}
        if can_project and late_columns and EVIDENCE_COLUMN not in schema.names:
            shortlist = load_queue(columns=early_columns)
            ranked, evidence, metadata = _reference_selection(
                shortlist, reference, certify_tail=len(shortlist) > candidate_window, **selection_options
            )
            selected = shortlist.take(pa.array(ranked, type=pa.int64()))
            payload = load_queue(columns=late_columns, positions=ranked)
            result = (
                pa.Table.from_arrays(
                    [selected[name] if name in evidence_fields else payload[name] for name in schema.names],
                    schema=schema,
                )
                .append_column(EVIDENCE_COLUMN, evidence)
                .replace_schema_metadata(metadata)
            )
        else:
            table = load_queue()
            result = _annotate_table(table, reference, certify_tail=len(table) > candidate_window, **selection_options)
        if _file_version(reference) != reference_version:
            raise ValueError("reference file changed during evidence generation")
        return result

    return build_review_queue(
        None,
        output,
        budget=candidate_window + 1,
        threshold=threshold,
        ratio_key=ratio_key,
        count_key=count_key,
        unique_id_key=unique_id_key,
        payload_columns=payload_columns,
        union_payload_columns=union_payload_columns,
        require_score_provenance=require_score_provenance,
        shard_manifest=shard_manifest,
        _materialize_queue=materialize,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--candidates", type=Path)
    inputs.add_argument("--shard-manifest", nargs="+", type=Path, help="Ordered score manifests for a certified review")
    for name in ("reference", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--ngram-size", default=13, type=int)
    parser.add_argument("--text-key", default="text")
    parser.add_argument("--reference-text-key", default="text")
    parser.add_argument("--ratio-key", default=StatsKeys.contamination_ratio)
    parser.add_argument("--count-key", default=StatsKeys.contamination_ngram_count)
    parser.add_argument("--lowercase", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--normalize-whitespace", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--budget", type=int, help="Rerank this many shortlist records by one-reference overlap")
    parser.add_argument(
        "--certify-tail",
        action="store_true",
        help="Use the last row as a withheld pooled boundary and verify the reranked queue against it",
    )
    parser.add_argument("--candidate-window", type=int, help="Maximum pooled window for manifest reranking")
    parser.add_argument("--threshold", type=float, help="Pooled rejection threshold for manifest reranking")
    parser.add_argument("--unique-id-key", help="Use at most one shortlist slot per stable record ID")
    parser.add_argument("--payload-column", dest="payload_columns", action="append", help="Include a source column")
    parser.add_argument("--union-payload-columns", action="store_true", help="Align compatible scored shard schemas")
    parser.add_argument("--require-score-provenance", action="store_true")
    args = parser.parse_args()
    try:
        options = vars(args)
        manifests = options.pop("shard_manifest")
        candidates = options.pop("candidates")
        certify_tail = options.pop("certify_tail")
        if manifests is not None:
            if certify_tail:
                raise ValueError("manifest reranking certifies the boundary automatically")
            count = rerank_review_manifests(manifests, **options)
        else:
            for key in (
                "candidate_window",
                "threshold",
                "unique_id_key",
                "payload_columns",
                "union_payload_columns",
                "require_score_provenance",
            ):
                value = options.pop(key)
                if value is not None and value is not False:
                    raise ValueError(f"{key.replace('_', '-')} requires --shard-manifest")
            count = enrich_reference_evidence(candidates, certify_tail=certify_tail, **options)
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} records with reference evidence to {args.output}")


if __name__ == "__main__":
    main()
