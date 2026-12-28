"""Exact Unicode window matching and external sorting shared by substring deduplicators."""

import hashlib
import heapq
import shutil
import struct
import tempfile
from array import array
from contextlib import ExitStack
from io import BytesIO
from itertools import chain, groupby
from operator import itemgetter
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

RECORD_DTYPE = np.dtype([("fp", "<u8"), ("doc_idx", "<u4"), ("offset", "<u4")], align=False)
INTERVAL_DTYPE = np.dtype([("doc_idx", "<u4"), ("start", "<u4"), ("end", "<u4"), ("owner_doc_idx", "<u4")], align=False)
B = 0xD1B54A32D192ED03
INV_B = pow(B, -1, 1 << 64)
_POWERS = (np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64))
_FAN_IN = 32


def _power_table(base, size):
    values = np.full(size, base, dtype=np.uint64)
    values[0] = 1
    return np.cumprod(values, out=values)


def _powers(size):
    global _POWERS
    cached = _POWERS
    if len(cached[0]) < size:
        capacity = max(size, 2 * len(cached[0]))
        cached = _power_table(B, capacity), _power_table(INV_B, capacity)
        _POWERS = cached
    return cached


def _code_points(text):
    if text.isascii():
        return np.frombuffer(text.encode("ascii"), dtype=np.uint8)
    try:
        return np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    except UnicodeEncodeError:
        return np.fromiter((ord(ch) for ch in text), dtype=np.uint32, count=len(text))


def compute_rolling_fingerprints(
    text: str, min_length: int, *, chunk_size: int = 65536, fingerprint_mask: Optional[int] = None
) -> np.ndarray:
    """Hash every exact k-window, normalizing its polynomial to start at power zero."""
    if len(text) >= 1 << 32:
        raise ValueError("Document length must be below 2**32 code points")
    if min_length < 1:
        raise ValueError("min_length must be positive")
    k = min_length
    result = np.empty(max(0, len(text) - k + 1), dtype=np.uint64)
    step = max(chunk_size, k)
    with np.errstate(over="ignore"):
        for pos in range(0, len(result), step):
            codes = _code_points(text[pos : pos + step + k - 1])
            m = len(codes)
            powers, inverse = _powers(m)
            weighted = (codes.astype(np.uint64) + np.uint64(1)) * powers[:m]
            prefix = np.empty(m + 1, dtype=np.uint64)
            prefix[0] = 0
            np.cumsum(weighted, out=prefix[1:])
            h = (prefix[k:] - prefix[:-k]) * inverse[: m - k + 1]
            # SplitMix64 finalizer spreads even short windows across the high bits.
            h ^= h >> np.uint64(30)
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(27)
            h *= np.uint64(0x94D049BB133111EB)
            h ^= h >> np.uint64(31)
            if fingerprint_mask is not None:
                h &= np.uint64(fingerprint_mask)
            result[pos : pos + len(h)] = h
    return result


def range_partition_ids(fingerprints: np.ndarray, num_partitions: int) -> np.ndarray:
    """Map high words monotonically to partitions without overflowing uint64."""
    if not 1 <= num_partitions <= 256:
        raise ValueError("num_partitions must be in [1, 256]")
    return ((fingerprints >> np.uint64(32)) * np.uint64(num_partitions)) >> np.uint64(32)


def secondary_substring_hash(substring: str, salt: bytes) -> int:
    """Redistribute unresolved strings when a fingerprint exceeds the owner budget."""
    digest = hashlib.blake2b(substring.encode("utf-8", errors="surrogatepass"), digest_size=8, person=salt[:16])
    return struct.unpack("<Q", digest.digest())[0]


def merge_intervals(intervals: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    """Union overlapping or touching half-open intervals."""
    merged = []
    for start, end in sorted(intervals):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def compact_attributed_intervals(records: np.ndarray) -> np.ndarray:
    """Union intervals independently for each (document, owner) pair."""
    if len(records) < 2:
        return records
    doc, start, end, owner = (records[name] for name in INTERVAL_DTYPE.names)
    ordered = records[np.lexsort((end, start, owner, doc))]
    doc, start, end, owner = (ordered[name] for name in INTERVAL_DTYPE.names)
    changed = (doc[1:] != doc[:-1]) | (owner[1:] != owner[:-1])
    # Encode the group in the high word to reset the running maximum at each
    # boundary. Comparing only neighboring ends would break nested intervals.
    running = np.empty(len(end), dtype=np.uint64)
    running[0] = 0
    np.cumsum(changed, dtype=np.uint64, out=running[1:])
    running <<= np.uint64(32)
    running |= end
    np.maximum.accumulate(running, out=running)
    cuts = np.r_[0, np.flatnonzero(changed | (start[1:] > running[:-1].astype(np.uint32))) + 1]
    compacted = ordered[cuts]
    compacted["end"] = np.maximum.reduceat(end, cuts)
    return compacted


def rewrite_text_from_spans(text: str, spans: Sequence[Tuple[int, int]], replacement_separator: str = "") -> str:
    """Replace each sorted, disjoint span once, using original code-point offsets."""
    pieces = []
    pos = 0
    for start, end in spans:
        pieces.append(text[pos:start])
        pos = end
    pieces.append(text[pos:])
    return replacement_separator.join(pieces)


def build_audit_record(
    text_len: int,
    source_refs: Sequence[Tuple[int, int, int]],
    source_id_lookup: Optional[Callable[[int], Any]] = None,
) -> Dict[str, Any]:
    """Describe the union and independently attributed spans in one original document."""
    spans = merge_intervals([(s, e) for _, s, e in source_refs])
    count = sum(e - s for s, e in spans)
    indices = sorted({int(o) for o, _, _ in source_refs})
    record = {
        "duplicate_spans": [[int(s), int(e)] for s, e in spans],
        "duplicate_char_count": int(count),
        "duplicate_ratio": float(count / text_len) if text_len else 0.0,
        "source_doc_indices": indices,
        "source_references": [{"source_doc_idx": int(o), "start": int(s), "end": int(e)} for o, s, e in source_refs],
    }
    if source_id_lookup is not None:
        record["source_doc_ids"] = [source_id_lookup(i) for i in indices]
    return record


def _sort_postings(records):
    return records[np.argsort(records["fp"], kind="stable")]


def _posting_blocks(file, size):
    """Yield bounded slices of one fingerprint, including keys split over reads."""
    while len(block := np.fromfile(file, dtype=RECORD_DTYPE, count=size)):
        fps = block["fp"]
        start = 0
        for stop in chain(np.flatnonzero(fps[1:] != fps[:-1]) + 1, [len(fps)]):
            yield int(fps[start]), block[start:stop]
            start = stop


def _interval_rows(block):
    for doc, start, end, owner in struct.iter_unpack("<IIII", block):
        yield doc, owner, start, end


def _interval_run(file, size):
    while block := file.read(size * INTERVAL_DTYPE.itemsize):
        yield from _interval_rows(block)


class ExternalSpanIndex:
    """Single-use, stable external index over a random-access text reader.

    Consume iter_doc_spans to exhaustion or close the iterator on early exit.
    The posting budget controls the sort input, excluding sort workspace,
    individual texts, output rows and the reader cache.
    """

    def __init__(
        self,
        text_reader,
        num_docs,
        min_length,
        max_memory_bytes,
        num_spill_partitions,
        temp_dir=None,
        _fingerprint_mask=None,
    ):
        if not 0 <= num_docs <= 1 << 32:
            raise ValueError("Document indices must fit in uint32")
        self.get_text = text_reader.get_text
        self.num_docs = num_docs
        self.k = min_length
        self.max_records = max(64, max_memory_bytes // RECORD_DTYPE.itemsize)
        self.interval_limit = max(256, max_memory_bytes // 32)
        self.collision_budget = max(4096, max_memory_bytes // 4)
        self.partitions = num_spill_partitions
        self.temp_dir = temp_dir
        self.mask = _fingerprint_mask
        self.spilled = False
        self.peak_scratch_bytes = self.current_scratch_bytes = 0
        self.total_postings = self.collision_spills = self.oversized_partitions = 0
        self._scratch = None
        self._pending = array("I")
        self._retained = np.empty(0, dtype=INTERVAL_DTYPE)
        self._interval_runs = 0
        self._round = 0
        self._overflow = None

    def _path(self, name):
        if self._scratch is None:
            self._scratch = Path(tempfile.mkdtemp(prefix="dj_substring_dedup_", dir=self.temp_dir))
            self.spilled = True
        return self._scratch / name

    def _write(self, file, block):
        size = file.write(memoryview(block).cast("B"))
        self.current_scratch_bytes += size
        self.peak_scratch_bytes = max(self.peak_scratch_bytes, self.current_scratch_bytes)

    def _unlink(self, path):
        self.current_scratch_bytes -= path.stat().st_size
        path.unlink()

    def _scatter(self, records, paths):
        buckets = range_partition_ids(records["fp"], self.partitions).astype(np.uint8)
        ordered = records[np.argsort(buckets, kind="stable")]
        start = 0
        for path, stop in zip(paths, np.bincount(buckets, minlength=self.partitions).cumsum()):
            if stop > start:
                with path.open("ab") as file:
                    self._write(file, ordered[start:stop])
            start = stop

    def _scan(self):
        paths = []
        buffer = np.empty(self.max_records, dtype=RECORD_DTYPE)
        used = 0
        for doc in range(self.num_docs):
            text = self.get_text(doc)
            if len(text) >= 1 << 32:
                raise ValueError("Document length must be below 2**32 code points")
            offset = 0
            while offset + self.k <= len(text):
                if used == self.max_records:
                    if not paths:
                        paths = [self._path(f"part_{i}.bin") for i in range(self.partitions)]
                        for path in paths:
                            path.touch()
                    self._scatter(buffer, paths)
                    used = 0
                # Bound the fingerprint array even for a single enormous document.
                size = min(self.max_records - used, len(text) - self.k + 1 - offset)
                rows = buffer[used : used + size]
                rows["fp"] = compute_rolling_fingerprints(
                    text[offset : offset + size + self.k - 1], self.k, fingerprint_mask=self.mask
                )
                rows["doc_idx"] = doc
                rows["offset"] = np.arange(offset, offset + size, dtype=np.uint32)
                offset += size
                self.total_postings += size
                used += size
        if paths:
            if used:
                self._scatter(buffer[:used], paths)
        else:
            self._verify_sorted(_sort_postings(buffer[:used]))
        return paths

    def _merge_files(self, paths, stack, intervals):
        size = max(64, min(65536, self.max_records // max(4, 2 * len(paths))))
        files = [stack.enter_context(path.open("rb")) for path in paths]
        if intervals:
            return heapq.merge(*(_interval_run(file, size) for file in files))
        # heapq.merge breaks equal-key ties by stream index. Sequential run
        # splitting therefore gives exactly (fp, run_id) order, even when a
        # single fp spans several buffers in one run.
        return heapq.merge(*(_posting_blocks(file, size) for file in files), key=itemgetter(0))

    def _merge_runs(self, prefix, count, stack, intervals=False):
        """Limit open files and read buffers even for arbitrarily many runs."""
        while count > _FAN_IN:
            for start in range(0, count, _FAN_IN):
                paths = [self._path(f"{prefix}{i}.bin") for i in range(start, min(start + _FAN_IN, count))]
                target = self._path(f"{prefix}m{start // _FAN_IN}.bin")
                with ExitStack() as batch, target.open("wb") as out:
                    merged = self._merge_files(paths, batch, intervals)
                    if intervals:
                        for doc, owner, left, right in merged:
                            self._write(out, struct.pack("<IIII", doc, left, right, owner))
                    else:
                        for _, block in merged:
                            self._write(out, block)
                for path in paths:
                    self._unlink(path)
            prefix += "m"
            count = (count + _FAN_IN - 1) // _FAN_IN
        paths = [self._path(f"{prefix}{i}.bin") for i in range(count)]
        for path in paths:
            stack.callback(self._unlink, path)
        return self._merge_files(paths, stack, intervals)

    def _process_file(self, path):
        if path.stat().st_size <= self.max_records * RECORD_DTYPE.itemsize:
            records = np.fromfile(path, dtype=RECORD_DTYPE)
            self._unlink(path)
            if len(records):
                self._verify_sorted(_sort_postings(records))
            return

        self.oversized_partitions += 1
        count = 0
        with path.open("rb") as file:
            while len(block := np.fromfile(file, dtype=RECORD_DTYPE, count=self.max_records)):
                with self._path(f"run_{count}.bin").open("wb") as run:
                    self._write(run, _sort_postings(block))
                count += 1
        self._unlink(path)
        with ExitStack() as stack:
            merged = self._merge_runs("run_", count, stack)
            for _, group in groupby(merged, key=itemgetter(0)):
                blocks = map(itemgetter(1), group)
                first = next(blocks)
                second = next(blocks, None)
                # A single-document slice alone says nothing about other runs.
                if second is None:
                    if not self._round and first["doc_idx"][0] == first["doc_idx"][-1]:
                        continue
                    if len(first) == 1:
                        continue
                    self._verify_group([first])
                else:
                    self._verify_group(chain((first, second), blocks))

    def _verify_sorted(self, records):
        fps = records["fp"]
        repeated = fps[1:] == fps[:-1]
        starts = np.flatnonzero(repeated & ~np.r_[False, repeated[:-1]])
        stops = np.flatnonzero(repeated & ~np.r_[repeated[1:], False]) + 2
        docs = records["doc_idx"]
        # In a secondary round different original buckets may be interleaved.
        # Order is still stable for each exact string, but not across strings.
        if not self._round:
            multi = docs[starts] != docs[stops - 1]
            starts, stops = starts[multi], stops[multi]
        doc_ids = memoryview(docs)
        offsets = memoryview(records["offset"])
        for start, stop in zip(memoryview(starts), memoryview(stops)):
            if stop - start == 2:
                # Common case: a copied passage with exactly one later copy.
                owner, doc = doc_ids[start], doc_ids[start + 1]
                a, b = offsets[start], offsets[start + 1]
                if doc > owner and self.get_text(owner)[a : a + self.k] == self.get_text(doc)[b : b + self.k]:
                    self._emit(doc, b, owner)
            else:
                self._verify_group([records[start:stop]])

    def _verify_group(self, blocks):
        owners = {}
        used = 0
        for block in blocks:
            for _, doc, offset in struct.iter_unpack("<QII", block):
                substring = self.get_text(doc)[offset : offset + self.k]
                owner = owners.get(substring)
                if owner is not None:
                    if doc > owner:
                        self._emit(doc, offset, owner)
                elif not owners or used + len(substring) * 4 + 64 <= self.collision_budget:
                    owners[substring] = doc
                    used += len(substring) * 4 + 64
                else:
                    # All occurrences of an unseen string go to the next round.
                    # Always admitting one string guarantees eventual progress.
                    self._defer(substring, doc, offset)

    def _defer(self, substring, doc, offset):
        if self._overflow is None:
            # The unresolved subset can never exceed the original posting
            # buffer. Keep small corpora entirely in RAM even under collisions.
            if self.spilled:
                self._overflow = self._path(f"collision_{self._round}.bin").open("wb")
                self.collision_spills += 1
            else:
                self._overflow = BytesIO()
        fp = secondary_substring_hash(substring, struct.pack("<Q", self._round))
        record = struct.pack("<QII", fp, doc, offset)
        if self.spilled:
            self._write(self._overflow, record)
        else:
            self._overflow.write(record)

    def _resolve_collisions(self):
        while self._overflow is not None:
            overflow, self._overflow = self._overflow, None
            self._round += 1
            if self.spilled:
                overflow.close()
                self._process_file(Path(overflow.name))
            else:
                with overflow:
                    records = np.frombuffer(overflow.getvalue(), dtype=RECORD_DTYPE)
                    self._verify_sorted(_sort_postings(records))
        self._round = 0

    def _emit(self, doc, start, owner):
        pending = self._pending
        end = start + self.k
        if pending and pending[-4] == doc and pending[-1] == owner and pending[-3] <= start <= pending[-2]:
            pending[-2] = max(pending[-2], end)
        else:
            pending.extend((doc, start, end, owner))
        if len(pending) >= 4 * self.interval_limit:
            self._compact()

    def _compact(self):
        if not self._pending:
            return
        records = np.frombuffer(self._pending, dtype=INTERVAL_DTYPE)
        self._pending = array("I")
        if len(self._retained):
            records = np.concatenate((self._retained, records))
        self._retained = compact_attributed_intervals(records)
        # Without a posting spill even the uncompressed marks fit in the
        # posting budget. Preserve the no-disk path for those corpora.
        if self.spilled and len(self._retained) > self.interval_limit:
            with self._path(f"iv_run_{self._interval_runs}.bin").open("wb") as file:
                self._write(file, self._retained)
            self._interval_runs += 1
            self._retained = np.empty(0, dtype=INTERVAL_DTYPE)

    def _doc_spans(self, num_docs):
        self._compact()
        with ExitStack() as stack:
            runs = self._merge_runs("iv_run_", self._interval_runs, stack, intervals=True)
            rows = heapq.merge(runs, _interval_rows(self._retained))
            row = next(rows, None)
            for doc in range(num_docs):
                refs = []
                while row is not None and row[0] == doc:
                    _, owner, start, end = row
                    if refs and refs[-1][0] == owner and start <= refs[-1][2]:
                        refs[-1] = (owner, refs[-1][1], max(end, refs[-1][2]))
                    else:
                        refs.append((owner, start, end))
                    row = next(rows, None)
                refs.sort(key=itemgetter(1, 2, 0))
                yield doc, refs

    def iter_doc_spans(self, num_docs):
        """Build the index and stream (document, attributed spans) in input order."""
        try:
            if num_docs != self.num_docs:
                raise ValueError("num_docs must match the indexed document count")
            if num_docs == 1:
                if len(self.get_text(0)) >= 1 << 32:
                    raise ValueError("Document length must be below 2**32 code points")
            elif num_docs:
                paths = self._scan()
                self._resolve_collisions()
                for path in paths:
                    self._process_file(path)
                    self._resolve_collisions()
            yield from self._doc_spans(num_docs)
        finally:
            try:
                if self._overflow is not None:
                    self._overflow.close()
            finally:
                if self._scratch is not None:
                    shutil.rmtree(self._scratch, ignore_errors=True)
                    self.current_scratch_bytes = 0
