import gzip
import hashlib
import heapq
import io
import json
import logging
import math
import os
import re
import unicodedata
from contextlib import ExitStack, nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Json
from filelock import FileLock, Timeout

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.ray_utils import is_ray_mode

from ..base_op import DEFAULT_BATCH_SIZE, OPERATORS, Filter

logger = logging.getLogger(__name__)

OP_NAME = "benchmark_contamination_filter"
INDEX_CACHE_VERSION = 2
INDEX_CACHE_LOCK_TIMEOUT = 300
INDEX_DTYPE = np.dtype("<u8")


class _IncompatibleScores(ValueError):
    """A decoded score needs the standard filter predicate."""


class _HashingReader(io.RawIOBase):
    """Hash the raw bytes supplied to the parser without owning the source."""

    def __init__(self, source, digest):
        super().__init__()
        self._source = source
        self._digest = digest

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self._source.readinto(buffer)
        if size:
            self._digest.update(memoryview(buffer)[:size])
        return size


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

    _NON_FINGERPRINT_ATTRS = Filter._NON_FINGERPRINT_ATTRS | {"trace_order"}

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
        index_cache_dir: str = None,
        trace_order: str = "input",
        **kwargs,
    ):
        """
        Initialization method.

        :param benchmark_path: path to the benchmark file used as the
            reference. Supported formats are ``.jsonl``, ``.json`` and
            ``.txt`` (optionally gzipped, e.g. ``.jsonl.gz``). A ``.txt``
            file is read as one document per line. This argument is
            required in practice; when it is left empty the operator logs
            a warning and keeps every sample, so that config validation
            and ``--help`` keep working.
        :param benchmark_text_key: the field of each benchmark record that
            holds the text to match against. Records of a ``.jsonl`` or
            ``.json`` file must be dicts that contain this field.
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
        :param index_cache_dir: optional local directory for reusing reference
            indexes across runs. Entries are keyed by reference content and
            indexing settings. Concurrent jobs share an index build per
            cache key. Set to None to disable the cache. Entries can be
            removed between runs to reclaim disk space.
        :param trace_order: order of rejected rows in the standalone trace.
            ``input`` records rows in input order. ``highest_overlap`` ranks
            rows by descending contamination ratio, then by matching n-gram
            count and input order. Both respect the configured trace limit.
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
        if trace_order not in ("input", "highest_overlap"):
            raise ValueError(f"trace_order must be 'input' or 'highest_overlap', got {trace_order!r}")
        if trace_order == "highest_overlap" and is_ray_mode():
            raise ValueError("trace_order='highest_overlap' is supported by the standalone executor")

        self.benchmark_path = benchmark_path
        self.benchmark_text_key = benchmark_text_key
        self.ngram_size = ngram_size
        self.tokenization = tokenization
        self.lowercase = lowercase
        self.normalize_whitespace = normalize_whitespace
        self.threshold = threshold
        self.contamination_ratio_key = contamination_ratio_key
        self.contamination_ngram_count_key = contamination_ngram_count_key
        self.index_cache_dir = Path(index_cache_dir) if index_cache_dir else None
        self.trace_order = trace_order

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

        lower_path = str(benchmark_path).lower()
        compressed = lower_path.endswith(".gz")
        plain_path = lower_path.removesuffix(".gz")
        suffix = next((ext for ext in (".jsonl", ".json", ".txt") if plain_path.endswith(ext)), None)
        if suffix is None:
            raise ValueError(
                f"unsupported benchmark file format: {benchmark_path!r}. Supported "
                "formats are .jsonl, .json and .txt, optionally gzipped."
            )

        # Hash then parse the same open file even if its path is replaced.
        with open(benchmark_path, "rb") as source:
            lease = None
            cache_path = None
            if self.index_cache_dir is not None:
                original = os.fstat(source.fileno())
                digest = self._index_digest(suffix, compressed)
                lookup_digest = digest.copy()
                for block in iter(lambda: source.read(1024 * 1024), b""):
                    lookup_digest.update(block)
                expected_digest = lookup_digest.digest()
                cache_path = self.index_cache_dir / f"benchmark-ngram-{expected_digest.hex()}.bin"
                cached = self._read_cached_index(cache_path)
                if cached is not None:
                    self._check_reference_version(source, original, benchmark_path)
                    return cached
                try:
                    cache_path.parent.mkdir(parents=True, exist_ok=True)
                    lease = FileLock(str(cache_path.with_suffix(".lock"))).acquire(timeout=INDEX_CACHE_LOCK_TIMEOUT)
                except (OSError, Timeout) as exc:
                    logger.warning("could not lock benchmark index cache %s: %s", cache_path, exc)

            with lease if lease is not None else nullcontext(), ExitStack() as streams:
                # A different process may have published the index while this one waited.
                if lease is not None:
                    cached = self._read_cached_index(cache_path)
                    if cached is None:
                        cached = self._recover_staged_index(cache_path)
                    if cached is not None:
                        self._check_reference_version(source, original, benchmark_path)
                        return cached
                reader = source
                if cache_path is not None:
                    source.seek(0)
                    # Verify the bytes fed to the parser even if size and mtime are restored.
                    reader = streams.enter_context(io.BufferedReader(_HashingReader(source, digest)))
                if compressed:
                    reader = gzip.GzipFile(fileobj=reader)
                with io.TextIOWrapper(reader, encoding="utf-8") as text_stream:
                    index = self._index_texts(text_stream, suffix, benchmark_path)
                if cache_path is not None:
                    self._check_reference_version(source, original, benchmark_path)
                    if digest.digest() != expected_digest:
                        raise ValueError(f"benchmark file {benchmark_path!r} changed while being read")
                if lease is not None:
                    self._write_cached_index(cache_path, index)
                return index

    def _index_digest(self, suffix, compressed):
        settings = [
            INDEX_CACHE_VERSION,
            unicodedata.unidata_version,
            suffix,
            compressed,
            self.benchmark_text_key,
            self.ngram_size,
            self.tokenization,
            self.lowercase,
            self.normalize_whitespace,
        ]
        return hashlib.sha256(json.dumps(settings).encode("utf-8"))

    @staticmethod
    def _check_reference_version(source, original, benchmark_path):
        current = os.fstat(source.fileno())
        if (current.st_size, current.st_mtime_ns) != (original.st_size, original.st_mtime_ns):
            raise ValueError(f"benchmark file {benchmark_path!r} changed while being read")

    @staticmethod
    def _read_cached_index(path):
        try:
            entry = path.read_bytes()
        except FileNotFoundError:
            return None
        except OSError as exc:
            logger.warning("could not read benchmark index cache %s: %s", path, exc)
            return None

        checksum_length = hashlib.sha256().digest_size
        payload = memoryview(entry)[checksum_length:]
        # Staged and published bytes both belong to the final content-addressed name.
        checksum = hashlib.sha256(path.with_suffix(".bin").name.encode("ascii"))
        checksum.update(payload)
        if len(payload) % INDEX_DTYPE.itemsize or entry[:checksum_length] != checksum.digest():
            logger.warning("rebuilding invalid benchmark index cache %s", path)
            return None
        return np.frombuffer(payload, dtype=INDEX_DTYPE)

    @classmethod
    def _recover_staged_index(cls, path):
        # Only the owner of this key's build lock opens or moves its staging file.
        staged = path.with_suffix(".pending")
        try:
            if not staged.is_file() or staged.is_symlink():
                return None
        except OSError as exc:
            logger.warning("could not inspect staged benchmark index %s: %s", staged, exc)
            return None
        index = cls._read_cached_index(staged)
        if index is not None:
            try:
                os.replace(staged, path)
            except OSError as exc:
                logger.warning("could not publish recovered benchmark index %s: %s", path, exc)
        return index

    @staticmethod
    def _write_cached_index(path, index):
        payload = index.astype(INDEX_DTYPE, copy=False)
        checksum = hashlib.sha256(path.name.encode("ascii"))
        checksum.update(payload)
        staged = path.with_suffix(".pending")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Discard a previous holder's incomplete write before recreating it.
            staged.unlink(missing_ok=True)
            with os.fdopen(os.open(staged, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as stream:
                stream.write(checksum.digest())
                stream.write(payload)
            os.replace(staged, path)
        except OSError as exc:
            logger.warning("could not write benchmark index cache %s: %s", path, exc)
            try:
                staged.unlink(missing_ok=True)
            except OSError as cleanup_error:
                logger.warning("could not remove staged benchmark index %s: %s", staged, cleanup_error)

    def _index_texts(self, source, suffix, benchmark_path):
        hashes = [self._ngram_hashes(self._normalize(text)) for text in self._iter_benchmark_texts(source, suffix)]

        if not hashes:
            logger.warning(
                "benchmark file %r contains no usable text, %s " "will keep every sample.", benchmark_path, OP_NAME
            )
            return np.empty(0, dtype=np.uint64)

        merged = np.concatenate(hashes)
        if merged.size == 0:
            # every benchmark document is shorter than ngram_size
            logger.warning(
                "no %d-gram could be built from the benchmark file %r, "
                "consider lowering ngram_size; %s will keep every sample.",
                self.ngram_size,
                benchmark_path,
                OP_NAME,
            )
            return np.empty(0, dtype=np.uint64)

        index = np.unique(merged)
        logger.info("%s indexed %d distinct %d-grams from %r", OP_NAME, index.size, self.ngram_size, benchmark_path)
        return index

    def _iter_benchmark_texts(self, source, suffix):
        """Yield the raw text of every benchmark record."""
        if suffix == ".txt":
            for line in source:
                line = line.strip()
                if line:
                    yield line
            return

        if suffix == ".jsonl":
            for line in source:
                if not line.strip():
                    continue
                text = self._pick_text(json.loads(line))
                if text:
                    yield text
            return

        payload = json.load(source)
        if isinstance(payload, dict):
            if self.benchmark_text_key in payload:
                # A single record, e.g. {"text": "..."}.
                payload = [payload]
            else:
                # A wrapper object, e.g. {"data": [{...}, {...}]}.
                records = []
                for value in payload.values():
                    if isinstance(value, list):
                        records.extend(value)
                    else:
                        records.append(value)
                payload = records
        for record in payload:
            text = self._pick_text(record)
            if text:
                yield text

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
            text = re.sub(r"\s+", " ", text).strip()
        return text

    def _ngram_hashes(self, text):
        """Return the hashes of all n-grams of a normalized text."""
        size = self.ngram_size
        if self.tokenization == "char":
            count = max(0, len(text) - size + 1)
            hashes = (self._hash(text[i : i + size]) for i in range(count))
        else:
            tokens = text.split()
            count = max(0, len(tokens) - size + 1)
            # Keep word boundaries in the hash input.
            hashes = (self._hash(" ".join(tokens[i : i + size])) for i in range(count))
        return np.fromiter(hashes, dtype=np.uint64, count=count)

    @staticmethod
    def _hash(text):
        """Hash a string into a 64-bit integer.

        ``hashlib`` is used instead of the built-in ``hash`` because the
        latter is randomized per process, which would make the index
        unusable across the worker processes spawned by Data-Juicer.
        """
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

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
    def _add_stats_column(self, dataset):
        # Datasets can infer a JSON extension from Python dictionaries. An empty
        # Arrow struct stores no per-row values and lets scoring infer its fields.
        empty_stats = pa.scalar({}, type=pa.struct([]))
        return dataset.add_column(Fields.stats, pa.repeat(empty_stats, len(dataset)))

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

    @staticmethod
    def _ratio_mask(stats, ratio_key, threshold):
        return pc.less_equal(pc.struct_field(stats, [ratio_key]), threshold)

    def _score_batches(self, dataset, format_type):
        projected = dataset.with_format(format_type, columns=[Fields.stats])
        batch_size = self.batch_size if self.batch_size and self.batch_size > 0 else DEFAULT_BATCH_SIZE
        return projected.iter(batch_size=batch_size)

    def _rejected_batches(self, dataset, ratio_key, threshold):
        """Yield the score batches and positions of rejected logical rows."""
        offset = 0
        for batch in self._score_batches(dataset, "arrow"):
            stats = batch[Fields.stats]
            rejected = pc.indices_nonzero(pc.invert(self._ratio_mask(stats, ratio_key, threshold)))
            if len(rejected):
                yield offset, stats, rejected
            offset += batch.num_rows

    @staticmethod
    def _rejection_rank(index, ratio, count):
        # Earlier logical rows win ties, regardless of physical shards.
        return (-math.inf if isinstance(ratio, float) and math.isnan(ratio) else ratio, count or 0, -index)

    def _rejection_ranks(self, batches, ratio_key):
        count_key = self.contamination_ngram_count_key
        for offset, stats, rejected in batches:
            ratios = pc.take(pc.struct_field(stats, [ratio_key]), rejected).to_pylist()
            count_field = stats.type.get_field_index(count_key)
            if count_field >= 0 and pa.types.is_integer(stats.type[count_field].type):
                counts = pc.take(pc.struct_field(stats, [count_key]), rejected).to_pylist()
            else:
                counts = [0] * len(rejected)
            for index, ratio, count in zip(rejected.to_pylist(), ratios, counts):
                yield self._rejection_rank(offset + index, ratio, count)

    @staticmethod
    def _top_rejections(ranks, limit):
        return [-index for _, _, index in heapq.nlargest(limit, ranks)]

    def _collect_rejections(self, tracer, dataset, positions):
        # Decode complete records only for trace entries.
        for index in positions:
            if not tracer.collect_filter_sample(self._name, dataset[index], False):
                break

    def _trace_rejections(self, tracer, dataset, ratio_key, threshold):
        if tracer.is_collection_complete(self._name):
            return
        batches = self._rejected_batches(dataset, ratio_key, threshold)
        if self.trace_order == "highest_overlap":
            positions = self._top_rejections(self._rejection_ranks(batches, ratio_key), tracer.show_num)
        else:
            candidates = (offset + index for offset, _, rejected in batches for index in rejected.to_pylist())
            positions = islice(candidates, tracer.show_num)
        self._collect_rejections(tracer, dataset, positions)

    def _decoded_rejection_ranks(self, dataset, ratio_key, kept):
        count_key = self.contamination_ngram_count_key
        offset = 0
        for batch in self._score_batches(dataset, None):
            scores = batch[Fields.stats]
            for index, stats in enumerate(scores, start=offset):
                ratio = stats.get(ratio_key) if isinstance(stats, dict) else None
                if type(ratio) not in (int, float):
                    raise _IncompatibleScores
                if ratio <= self.threshold:
                    kept.append(index)
                else:
                    count = stats.get(count_key)
                    yield self._rejection_rank(index, ratio, count if type(count) is int else 0)
            offset += len(scores)

    def _filter_decoded_stats(self, dataset, ratio_key, tracer):
        # Preserve the normal predicate's numeric comparisons and the original
        # storage types when consuming existing scores in logical row order.
        kept = []
        ranks = self._decoded_rejection_ranks(dataset, ratio_key, kept)
        limit = tracer.show_num if tracer is not None and not tracer.is_collection_complete(self._name) else 0
        try:
            if limit and self.trace_order == "highest_overlap":
                positions = self._top_rejections(ranks, limit)
            else:
                positions = [-index for _, _, index in islice(ranks, limit)]
                for _ in ranks:
                    pass
        except _IncompatibleScores:
            return None
        # Finish validation before emitting traces. Invalid stats can therefore
        # still use the normal predicate, with its usual error handling.
        filtered = dataset.select(kept, keep_in_memory=True)
        if positions:
            self._collect_rejections(tracer, dataset, positions)
        return filtered

    def _can_reduce_scores(self, dataset, original_format):
        return (
            getattr(self.process, "__wrapped__", None) == self.process_single
            and type(self).process_single is BenchmarkContaminationFilter.process_single
            and original_format["type"] is None
            and set(original_format["columns"]) == set(dataset.column_names)
            and Fields.stats in dataset.column_names
            and type(self.threshold) in (float, int)
        )

    def _can_reduce_columnar(self, dataset, original_format, ratio_key):
        if not self._can_reduce_scores(dataset, original_format) or (
            isinstance(self.threshold, int) and self.threshold > 2**53
        ):
            return False

        # The scorer writes a non-null double. Fall back for user-supplied stats
        # with another type or missing values, so the usual predicate handles errors.
        stats_type = dataset.data.schema.field(Fields.stats).type
        if not pa.types.is_struct(stats_type) or stats_type.get_field_index(ratio_key) < 0:
            return False
        ratios = pc.struct_field(dataset.data.column(Fields.stats), [ratio_key])
        return ratios.type == pa.float64() and not ratios.null_count

    def _filter_dataset(self, dataset, *, tracer=None):
        ratio_key = self.contamination_ratio_key
        original_format = dataset.format
        if not self._can_reduce_columnar(dataset, original_format, ratio_key):
            ranked = tracer is not None and self.trace_order == "highest_overlap"
            if (ranked or isinstance(dataset.features.get(Fields.stats), Json)) and self._can_reduce_scores(
                dataset, original_format
            ):
                filtered = self._filter_decoded_stats(dataset, ratio_key, tracer)
                if filtered is not None:
                    return filtered
            if tracer is not None and len(dataset) and self.trace_order == "highest_overlap":
                raise ValueError("trace_order='highest_overlap' requires columnar contamination scores")
            return super()._filter_dataset(dataset, tracer=tracer)

        # Only the score column is needed here. Keep this scan inline and avoid
        # serializing the bound predicate (which would carry the whole index).
        threshold = float(self.threshold)
        filtered = dataset.with_format("arrow").filter(
            self._ratio_mask,
            input_columns=[Fields.stats],
            fn_kwargs={"ratio_key": ratio_key, "threshold": threshold},
            batched=True,
            batch_size=self.batch_size,
            desc=self._name + "_process",
        )
        filtered.set_format(
            columns=original_format["columns"],
            output_all_columns=original_format["output_all_columns"],
            **original_format["format_kwargs"],
        )
        if tracer is not None and len(filtered) < len(dataset):
            self._trace_rejections(tracer, dataset, ratio_key, threshold)
        return filtered
