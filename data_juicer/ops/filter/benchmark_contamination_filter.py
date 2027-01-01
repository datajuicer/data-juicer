import gzip
import hashlib
import json
import logging
import os
import re
import sys
import unicodedata
from itertools import islice

import numpy as np

from data_juicer.utils.constant import Fields, StatsKeys

from ..base_op import OPERATORS, Filter

logger = logging.getLogger(__name__)

OP_NAME = "benchmark_contamination_filter"
# Bound exact-text reuse when several suites share reference records.
INDEX_SEEN_TEXTS = 65536
INDEX_SEEN_TEXT_BYTES = 32 * 1024 * 1024
NGRAM_HASH_BLOCK_SIZE = 4096
WORD_CHUNK_SIZE = 256 * 1024


def _word_chunks(text):
    # Split only at whitespace so even a word longer than a chunk stays intact.
    whitespace = re.compile(r"\s")
    start = 0
    while start < len(text):
        boundary = whitespace.search(text, start + WORD_CHUNK_SIZE)
        end = boundary.end() if boundary else len(text)
        yield text[start:end].split()
        start = end


def _word_windows(text, size):
    tokens = []
    for chunk in _word_chunks(text):
        tokens.extend(chunk)
        if len(tokens) >= size:
            yield tokens
            # Retain only the words needed by n-grams crossing the boundary.
            tokens = tokens[len(tokens) - size + 1 :]


@OPERATORS.register_module(OP_NAME)
class BenchmarkContaminationFilter(Filter):
    """Filter out samples that are contaminated by a benchmark corpus.

    Train-test contamination happens when a training corpus accidentally
    contains text that also appears in an evaluation set. Models that
    memorize such samples report inflated benchmark scores. This operator
    detects the overlap by matching n-grams between every sample and a
    reference benchmark file, and drops the samples whose overlap ratio
    exceeds a configurable threshold.

    Unlike the deduplication operators, which compare a corpus against
    itself, this operator compares a corpus against an external reference
    file, so it can be used as the last step before fine-tuning or as an
    audit tool for an existing dataset.

    The reference benchmark is read once when the operator is created and
    is stored as a sorted array of 64-bit n-gram hashes, which keeps the
    memory footprint small enough to be shared by many worker processes.
    """

    def __init__(
        self,
        benchmark_path: str = None,
        benchmark_text_key: str = "text",
        ngram_size: int = 13,
        tokenization: str = "char",
        lowercase: bool = True,
        normalize_whitespace: bool = True,
        threshold: float = 0.0,
        contamination_ratio_key: str = StatsKeys.contamination_ratio,
        contamination_ngram_count_key: str = StatsKeys.contamination_ngram_count,
        *args,
        deduplicate_reference_texts: bool = False,
        **kwargs,
    ):
        """
        Initialization method.

        :param benchmark_path: path to the benchmark file used as the
            reference. Supported formats are ``.jsonl``, ``.json`` and
            ``.txt`` (optionally gzipped, e.g. ``.jsonl.gz``). A ``.txt``
            file is read as one document per line. For a Parquet file
            (``.parquet``), only the top-level column named by
            ``benchmark_text_key`` is read, in batches. This argument is
            required in practice; when it is left empty the operator logs
            a warning and keeps every sample, so that config validation
            and ``--help`` keep working.
        :param benchmark_text_key: the field of each benchmark record that
            holds the text to match against. Records of a ``.jsonl`` or
            ``.json`` file must be dicts that contain this field. For JSON
            objects wrapping lists of records, scalar siblings such as the
            dataset description are treated as metadata.
        :param ngram_size: the size of the n-grams used for matching. 13
            is the value commonly used for decontamination in the
            literature; smaller values increase recall but also flag
            samples that merely share common phrasing.
        :param tokenization: ``'char'`` to build n-grams over characters,
            which works for languages without word delimiters such as
            Chinese, or ``'word'`` to build them over whitespace
            separated tokens.
        :param lowercase: whether to lowercase the text before matching.
        :param normalize_whitespace: whether to collapse consecutive
            whitespace characters into a single space and strip the
            ends of the text.
        :param threshold: samples whose contamination ratio is greater
            than this value are filtered out. The ratio is the number of
            distinct n-grams of the sample that also occur in the
            benchmark divided by the number of distinct n-grams of the
            sample. The default of ``0.0`` drops any sample with a single
            matching n-gram, which is the right behaviour when the corpus
            and the benchmark come from different domains, e.g. a web
            crawl checked against a math benchmark. When both sides are
            from the same domain, template generated data shares short
            phrasing even without any real leak: on GSM8K, clean training
            items reach a median ratio of 0.09 with ``ngram_size=13``, so
            a threshold around 0.2~0.3 keeps the precision above 0.9
            while still catching near duplicates.
        :param contamination_ratio_key: the stats field that stores the
            overlap ratio and that this operator reads back. Give each
            benchmark its own field name when several contamination
            filters run in one recipe: the base filter reuses an
            existing stats field, so with the default name a second
            filter would silently skip its own computation and keep a
            sample contaminated against its benchmark.
        :param contamination_ngram_count_key: the stats field that
            stores the number of matching n-grams.
        :param deduplicate_reference_texts: skip repeated normalized reference
            texts before generating n-grams. Enable for references with substantial
            repetition. Uses a bounded set during index construction and preserves
            the resulting index and scores. Defaults to False.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        if tokenization not in ("char", "word"):
            raise ValueError(f'tokenization must be "char" or "word", got {tokenization!r}')
        if ngram_size < 1:
            raise ValueError(f"ngram_size must be a positive integer, got {ngram_size}")
        if threshold < 0:
            raise ValueError(f"threshold must be non-negative, got {threshold}")

        self.benchmark_path = benchmark_path
        self.benchmark_text_key = benchmark_text_key
        self.ngram_size = ngram_size
        self.tokenization = tokenization
        self.lowercase = lowercase
        self.normalize_whitespace = normalize_whitespace
        self.threshold = threshold
        self.deduplicate_reference_texts = deduplicate_reference_texts
        self.contamination_ratio_key = contamination_ratio_key
        self.contamination_ngram_count_key = contamination_ngram_count_key

        self._index = self._build_index(benchmark_path)

    # ---------------------------------------------------------------- #
    # index construction
    # ---------------------------------------------------------------- #
    def _build_index(self, benchmark_path):
        """Read the benchmark file and build the sorted n-gram hash index."""
        empty = np.empty(0, dtype=np.uint64)
        if not benchmark_path:
            logger.warning(
                "benchmark_path is empty, %s will keep every sample. "
                "Set benchmark_path to the evaluation set to enable "
                "contamination detection.",
                OP_NAME,
            )
            return empty
        if not os.path.exists(benchmark_path):
            raise ValueError(f"benchmark file {benchmark_path!r} does not exist")

        texts = self._iter_benchmark_texts(benchmark_path)
        if self.deduplicate_reference_texts:
            hashes = [self._ngram_hashes(text) for text in self._distinct_normalized_texts(texts)]
        else:
            hashes = [self._ngram_hashes(self._normalize(text)) for text in texts]

        if not hashes:
            logger.warning(
                "benchmark file %r contains no usable text, %s " "will keep every sample.",
                benchmark_path,
                OP_NAME,
            )
            return empty

        merged = np.concatenate(hashes)
        del hashes
        if merged.size == 0:
            # every benchmark document is shorter than ngram_size
            logger.warning(
                "no %d-gram could be built from the benchmark file %r, "
                "consider lowering ngram_size; %s will keep every sample.",
                self.ngram_size,
                benchmark_path,
                OP_NAME,
            )
            return empty

        # The concatenation owns its buffer, so it can be sorted in place.
        merged.sort()
        keep = np.empty(merged.size, dtype=np.bool_)
        keep[0] = True
        np.not_equal(merged[1:], merged[:-1], out=keep[1:])
        index = merged[keep]
        logger.info(
            "%s indexed %d distinct %d-grams from %r",
            OP_NAME,
            index.size,
            self.ngram_size,
            benchmark_path,
        )
        return index

    def _distinct_normalized_texts(self, texts):
        seen_texts = set()
        remaining_text_bytes = INDEX_SEEN_TEXT_BYTES
        for text in texts:
            normalized = self._normalize(text)
            if normalized in seen_texts:
                continue
            if len(seen_texts) < INDEX_SEEN_TEXTS:
                text_bytes = sys.getsizeof(normalized)
                if text_bytes <= remaining_text_bytes:
                    seen_texts.add(normalized)
                    remaining_text_bytes -= text_bytes
            yield normalized

    def _iter_benchmark_texts(self, path):
        """Yield the raw text of every benchmark record."""
        lower = path.lower()
        opener = gzip.open if lower.endswith(".gz") else open

        if lower.endswith(".parquet"):
            import pyarrow.parquet as pq

            key = self.benchmark_text_key
            with pq.ParquetFile(path) as parquet:
                if parquet.schema_arrow.names.count(key) != 1:
                    raise ValueError(f"expected one Parquet column named {key!r}; set benchmark_text_key accordingly")
                for batch in parquet.iter_batches(columns=[key], batch_size=1024):
                    for record in batch.to_pylist():
                        text = self._pick_text(record)
                        if text:
                            yield text
            return

        if lower.endswith(".txt") or lower.endswith(".txt.gz"):
            with opener(path, "rt", encoding="utf-8") as fin:
                for line in fin:
                    if not line.isspace():
                        yield line.strip() if self.normalize_whitespace else line.rstrip("\r\n")
            return

        if lower.endswith(".jsonl") or lower.endswith(".jsonl.gz"):
            with opener(path, "rt", encoding="utf-8") as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    record = json.loads(line)
                    text = self._pick_text(record)
                    if text:
                        yield text
            return

        if lower.endswith(".json") or lower.endswith(".json.gz"):
            with opener(path, "rt", encoding="utf-8") as fin:
                payload = json.load(fin)
            if isinstance(payload, dict):
                if self.benchmark_text_key in payload:
                    # a single record, e.g. {"text": "..."}
                    payload = [payload]
                else:
                    # a wrapper object, e.g. {"data": [{...}, {...}]}
                    has_lists = any(isinstance(value, list) for value in payload.values())
                    records = []
                    for value in payload.values():
                        if isinstance(value, list):
                            records.extend(value)
                        elif isinstance(value, dict) or not has_lists:
                            # Preserve individual records and ID-to-text mappings.
                            records.append(value)
                    payload = records
            for record in payload:
                text = self._pick_text(record)
                if text:
                    yield text
            return

        raise ValueError(
            f"unsupported benchmark file format: {path!r}. Supported "
            "formats are .parquet, or .jsonl, .json and .txt (optionally gzipped)."
        )

    def _pick_text(self, record):
        """Extract the text to match from one benchmark record."""
        if isinstance(record, str):
            return record
        if isinstance(record, dict):
            value = record.get(self.benchmark_text_key)
            if value is None:
                raise ValueError(
                    f"field {self.benchmark_text_key!r} not found in a "
                    f"benchmark record with keys {sorted(record)[:10]}; "
                    "set benchmark_text_key accordingly"
                )
            if isinstance(value, (list, tuple)):
                return "\n".join(str(item) for item in value)
            return str(value)
        return str(record)

    # ---------------------------------------------------------------- #
    # text processing
    # ---------------------------------------------------------------- #
    def _normalize(self, text):
        """Normalize a text so that the index and the samples match."""
        if not isinstance(text, str):
            text = "" if text is None else str(text)
        text = unicodedata.normalize("NFKC", text)
        if self.lowercase:
            text = text.lower()
        if self.normalize_whitespace:
            if self.tokenization == "word" and len(text) > WORD_CHUNK_SIZE:
                # A single re.sub retains a substring per match on long documents.
                return " ".join(" ".join(words) for words in _word_chunks(text) if words)
            text = re.sub(r"\s+", " ", text).strip()
        return text

    def _ngram_hashes(self, text):
        """Return the hashes of all n-grams of a normalized text."""
        size = self.ngram_size
        blake2b = hashlib.blake2b
        if self.tokenization == "char":
            count = max(0, len(text) - size + 1)
            digests = (blake2b(text[i : i + size].encode("utf-8"), digest_size=8).digest() for i in range(count))
        else:
            if len(text) <= WORD_CHUNK_SIZE:
                blocks = [text.split()]
                count = max(0, len(blocks[0]) - size + 1)
            else:
                # Count first to allocate the output once without retaining every word.
                count = max(0, sum(map(len, _word_chunks(text))) - size + 1)
                blocks = _word_windows(text, size)
            # Keep word boundaries in the hash input.
            digests = (
                blake2b(" ".join(tokens[i : i + size]).encode("utf-8"), digest_size=8).digest()
                for tokens in blocks
                for i in range(len(tokens) - size + 1)
            )
        if not count:
            return np.empty(0, dtype=np.uint64)

        # Existing indexes interpret BLAKE2b digests as big-endian integers.
        # Decode in blocks to bound the temporary byte strings for long texts.
        if count <= NGRAM_HASH_BLOCK_SIZE:
            return np.frombuffer(b"".join(digests), dtype=">u8").astype(np.uint64)
        hashes = np.empty(count, dtype=np.uint64)
        for start in range(0, count, NGRAM_HASH_BLOCK_SIZE):
            chunk = b"".join(islice(digests, NGRAM_HASH_BLOCK_SIZE))
            hashes[start : start + NGRAM_HASH_BLOCK_SIZE] = np.frombuffer(chunk, dtype=">u8")
        return hashes

    def _count_hits(self, hashes):
        """Count how many of the given hashes occur in the benchmark index."""
        if self._index.size == 0 or hashes.size == 0:
            return 0
        # binary search over the sorted index, O(k log N)
        positions = np.searchsorted(self._index, hashes)
        positions = np.clip(positions, 0, self._index.size - 1)
        return int(np.count_nonzero(self._index[positions] == hashes))

    # ---------------------------------------------------------------- #
    # operator interface
    # ---------------------------------------------------------------- #
    def compute_stats_single(self, sample, context=False):
        # check if it's computed already
        if self.contamination_ratio_key in sample[Fields.stats]:
            return sample

        text = self._normalize(sample.get(self.text_key))
        hashes = np.unique(self._ngram_hashes(text))
        if hashes.size == 0:
            sample[Fields.stats][self.contamination_ngram_count_key] = 0
            sample[Fields.stats][self.contamination_ratio_key] = 0.0
            return sample

        hits = self._count_hits(hashes)
        sample[Fields.stats][self.contamination_ngram_count_key] = hits
        sample[Fields.stats][self.contamination_ratio_key] = hits / hashes.size
        return sample

    def process_single(self, sample):
        return sample[Fields.stats][self.contamination_ratio_key] <= self.threshold
