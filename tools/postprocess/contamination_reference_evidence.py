"""Verify pooled contamination scores and identify the best matching reference line."""

import argparse
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from tools.postprocess.contamination_review import _atomic_output, _file_version

EVIDENCE_COLUMN = "reference_evidence"
EVIDENCE_TYPE = pa.struct(
    [
        pa.field("reference_line", pa.int64()),
        pa.field("matching_ngram_count", pa.int64()),
        pa.field("overlap_ratio", pa.float64()),
    ]
)


def _grams(text, size, lowercase, normalize_whitespace):
    if not isinstance(text, str):
        raise ValueError("expected string text in candidates and references")
    text = unicodedata.normalize("NFKC", text)
    if lowercase:
        text = text.lower()
    if normalize_whitespace:
        text = re.sub(r"\s+", " ", text).strip()
    return {text[i : i + size] for i in range(len(text) - size + 1)}


def reference_evidence(texts, reference, size, reference_text_key, *, lowercase=True, normalize_whitespace=True):
    """Find exact per-reference matches with memory bounded by the candidate n-grams."""
    queries = [_grams(text, size, lowercase, normalize_whitespace) for text in texts]
    postings = defaultdict(list)
    for index, query in enumerate(queries):
        for gram in query:
            postings[gram].append(index)

    matches = [0] * len(queries)
    lines = [None] * len(queries)
    seen = set()
    digest = hashlib.sha256()
    with reference.open("rb") as stream:
        for line_number, raw in enumerate(stream, start=1):
            digest.update(raw)
            if not raw.strip():
                continue
            record = json.loads(raw)
            if not isinstance(record, dict) or reference_text_key not in record:
                raise ValueError(f"missing reference field {reference_text_key!r} at line {line_number}")
            matched = [
                gram
                for gram in _grams(record[reference_text_key], size, lowercase, normalize_whitespace)
                if gram in postings
            ]
            seen.update(matched)
            counts = Counter(index for gram in matched for index in postings[gram])
            for index, overlap in counts.items():
                if overlap > matches[index]:
                    matches[index] = overlap
                    lines[index] = line_number

    pooled = [len(query & seen) for query in queries]
    evidence = [
        {"reference_line": line, "matching_ngram_count": hit, "overlap_ratio": hit / len(query) if query else 0.0}
        for line, hit, query in zip(lines, matches, queries, strict=True)
    ]
    return evidence, pooled, [len(query) for query in queries], digest.hexdigest()


def enrich_reference_evidence(
    candidates,
    reference,
    output,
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
    """Add evidence and optionally rerank the supplied shortlist by one-reference overlap."""
    candidates, reference, output = (Path(path).resolve() for path in (candidates, reference, output))
    if output in (candidates, reference):
        raise ValueError("output must be distinct from the candidate and reference files")
    if ngram_size <= 0 or (budget is not None and budget <= 0):
        raise ValueError("n-gram size and optional budget must be positive")
    candidate_version, reference_version = _file_version(candidates), _file_version(reference)
    table = pq.read_table(candidates)
    if EVIDENCE_COLUMN in table.column_names:
        raise ValueError(f"candidate file already has a {EVIDENCE_COLUMN!r} column")
    if text_key not in table.column_names or Fields.stats not in table.column_names:
        raise ValueError("expected candidate text and score columns")
    stats = table[Fields.stats]
    if not pa.types.is_struct(stats.type) or stats.type.get_field_index(ratio_key) < 0:
        raise ValueError(f"expected a {ratio_key!r} field in {Fields.stats!r}")
    if not pa.types.is_floating(stats.type.field(ratio_key).type):
        raise ValueError(f"expected floating-point pooled overlap field {ratio_key!r}")
    if certify_tail and (budget is None or len(table) <= budget):
        raise ValueError("tail certification requires a budget and an extra pooled-score boundary row")
    if certify_tail and not pa.types.is_float64(stats.type.field(ratio_key).type):
        raise ValueError("tail certification requires double-precision pooled overlap scores")
    ratios = stats.combine_chunks().field(ratio_key).to_pylist()
    counts = (
        stats.combine_chunks().field(count_key).to_pylist()
        if stats.type.get_field_index(count_key) >= 0
        else [None] * len(table)
    )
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

    table = table.append_column(EVIDENCE_COLUMN, pa.array(evidence, type=EVIDENCE_TYPE))
    if budget is not None:
        # Python's stable sort preserves the original shortlist order on ties.
        ranked = sorted(
            range(len(evidence) - int(certify_tail)),
            key=lambda index: (evidence[index]["overlap_ratio"], evidence[index]["matching_ngram_count"]),
            reverse=True,
        )[:budget]
        if certify_tail:
            lowest = evidence[ranked[-1]]
            if (lowest["overlap_ratio"], lowest["matching_ngram_count"]) < (ratios[-1], counts[-1]):
                raise ValueError("the pooled boundary can outrank the reranked queue; increase the shortlist")
        table = table.take(pa.array(ranked, type=pa.int64()))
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
        },
        sort_keys=True,
    ).encode("utf-8")
    with _atomic_output(output) as temporary:
        pq.write_table(table.replace_schema_metadata(metadata), temporary)
        if _file_version(candidates) != candidate_version or _file_version(reference) != reference_version:
            raise ValueError("candidate or reference file changed during evidence generation")
    return table.num_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("candidates", "reference", "output"):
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
    args = parser.parse_args()
    try:
        count = enrich_reference_evidence(**vars(args))
    except (OSError, ValueError, pa.ArrowException) as exc:
        parser.error(str(exc))
    print(f"Wrote {count} records with reference evidence to {args.output}")


if __name__ == "__main__":
    main()
