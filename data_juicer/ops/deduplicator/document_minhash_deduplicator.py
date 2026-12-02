# Some code here has been modified from:
# https://github.com/bigcode-project/bigcode-dataset/blob/main/near_deduplication/minhash_deduplication.py
# --------------------------------------------------------

import hashlib
import random
import struct
import sys
from contextlib import nullcontext
from copy import copy
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import regex
from datasets import concatenate_datasets
from datasets.table import concat_tables
from datasets.utils.filelock import FileLock
from loguru import logger
from pydantic import Field, PositiveInt
from tqdm import tqdm
from typing_extensions import Annotated

from data_juicer.utils import cache_utils
from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.fingerprint_utils import Hasher, generate_fingerprint
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import prepare_sentencepiece_model

from ..base_op import OPERATORS, Deduplicator
from ..common.helper_func import UnionFind, split_on_whitespace

integrate = LazyLoader("scipy.integrate")

OP_NAME = "document_minhash_deduplicator"

MERSENNE_PRIME = np.uint64((1 << 61) - 1)
MAX_HASH = np.uint64((1 << 32) - 1)
_MINHASH_PERMUTATION_BLOCK_BYTES = 8 * 1024 * 1024
_MINHASH_BATCH_ROWS = 128
_MINHASH_CACHE_BYTES = 128 * 1024 * 1024
_MINHASH_CACHE_SAMPLE_ROWS = 4096
_MINHASH_CACHE_SAMPLE_BYTES = 16 * 1024 * 1024


class _RetryMinhashByRow(Exception):
    """Use the existing single-row error handling for a failed batch."""


def _minhash_representatives(dataset, physical_rows, text_key):
    """Reuse the first backing row of an exact-hash group when its text matches."""
    if (
        HashKeys.hash not in dataset.column_names
        or len(physical_rows) == dataset.data.num_rows
        or dataset.data.num_rows > np.iinfo(np.int32).max
        or not cache_utils.is_caching_enabled()
    ):
        return physical_rows, None
    hashes = dataset.data.column(HashKeys.hash)
    texts = dataset.data.column(text_key)
    if (
        not (pa.types.is_string(hashes.type) or pa.types.is_large_string(hashes.type))
        or not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type))
        or hashes.null_count
    ):
        return physical_rows, None

    rows = pa.array(physical_rows)
    anchors = pc.index_in(hashes.take(rows), value_set=hashes).to_numpy()
    moved = np.flatnonzero(anchors != physical_rows)
    if not len(moved):
        return physical_rows, None
    # Exact hashing can normalize case, punctuation and whitespace. Compare
    # the raw texts before using a different row's MinHash signature.
    sources = physical_rows.copy()
    for start in range(0, len(moved), _MINHASH_BATCH_ROWS):
        positions = moved[start : start + _MINHASH_BATCH_ROWS]
        original_texts = texts.take(pa.array(physical_rows[positions]))
        anchor_texts = texts.take(pa.array(anchors[positions]))
        same = pc.fill_null(pc.equal(original_texts, anchor_texts), False).to_numpy(zero_copy_only=False)
        sources[positions[same]] = anchors[positions[same]]
    return np.unique(sources, return_inverse=True)


class _MinhashSignatureCache:
    """Bound the retained exact texts and packed signatures in a map worker."""

    def __init__(self, budget, signature_bytes):
        self.budget = budget
        # Include room for the Python bytes header and the dictionary entry.
        self.entry_overhead = sys.getsizeof(b"") + signature_bytes + 192
        self.retained_bytes = 0
        self.entries = {}

    def get(self, text):
        return self.entries.get(text)

    def add(self, text, signature):
        size = sys.getsizeof(text) + self.entry_overhead
        # Keep admitted entries until this shard finishes. Evicting on every
        # miss would discard all reuse when repeated sweeps exceed the budget.
        if self.retained_bytes + size > self.budget:
            return
        self.entries[text] = signature
        self.retained_bytes += size


def _has_cross_batch_repeats(column, batch_size, num_proc, indices=None):
    sample_count = _MINHASH_CACHE_SAMPLE_ROWS
    row_count = len(column) if indices is None else len(indices)
    if row_count < 4 * sample_count:
        return False
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return False
    # Dataset.map uses contiguous shards. Repeats across shards cannot share
    # a worker's cache, and each shard starts a new sequence of batches.
    shard_size, larger_shards = divmod(row_count, min(num_proc, row_count))
    if shard_size + bool(larger_shards) <= batch_size:
        return False
    larger_end = larger_shards * (shard_size + 1)
    positions = sorted(random.Random(0).sample(range(row_count), sample_count))
    batches = {}
    repeated = 0
    sampled_bytes = 0
    # Reading individual scalars avoids concatenating the chunked text column.
    for position in positions:
        physical_row = position if indices is None else indices[position].as_py()
        # A StringScalar may copy the entire value. Inspect the one-row
        # Arrow slice first when its storage could exceed the remaining budget.
        cell = column.slice(physical_row, 1)
        remaining = _MINHASH_CACHE_SAMPLE_BYTES - sampled_bytes
        if cell.nbytes > remaining:
            size = pc.binary_length(cell)[0].as_py()
            if size is None:
                continue
            if size > remaining:
                return False
        value = column[physical_row]
        if not value.is_valid:
            continue
        sampled_bytes += value.as_buffer().size
        text = value.as_py()
        if position < larger_end:
            shard, offset = divmod(position, shard_size + 1)
        else:
            shard, offset = divmod(position - larger_end, shard_size)
            shard += larger_shards
        batch = offset // batch_size
        if batches.setdefault((shard, text), batch) != batch:
            repeated += 1
            if repeated >= sample_count // 100:
                return True
    return False


def _hash_minhash_batch(samples, operator):
    hashes = []
    signatures = {}
    try:
        for text in samples[operator.text_key]:
            if text not in signatures:
                signatures[text] = operator._text_minhash(text)
            hashes.append(signatures[text])
    except Exception as error:
        if not operator.skip_op_error:
            raise
        raise _RetryMinhashByRow from error
    return {HashKeys.minhash: hashes}


def _hash_minhash_arrow_batch(samples, operator, band_bytes, signature_only, worker_cache=None):
    """Write the existing list-of-binary schema from contiguous band bytes."""
    rows = []
    signatures = {}
    signature_bytes = operator.num_bands * band_bytes
    try:
        for text in samples[operator.text_key].to_pylist():
            packed = signatures.get(text)
            if packed is None:
                packed = worker_cache.get(text) if worker_cache is not None else None
                if packed is None:
                    packed = b"".join(operator._text_minhash(text))
                    if len(packed) != signature_bytes:
                        raise _RetryMinhashByRow("Unexpected band signature width")
                    if worker_cache is not None:
                        worker_cache.add(text, packed)
                signatures[text] = packed
            rows.append(packed)
    except Exception as error:
        if not operator.skip_op_error:
            raise
        raise _RetryMinhashByRow from error

    band_count = len(rows) * operator.num_bands
    band_offsets = np.arange(band_count + 1, dtype=np.int32) * band_bytes
    bands = pa.Array.from_buffers(
        pa.binary(), band_count, [None, pa.py_buffer(band_offsets), pa.py_buffer(b"".join(rows))]
    )
    row_offsets = np.arange(len(rows) + 1, dtype=np.int32) * operator.num_bands
    column = pa.ListArray.from_arrays(pa.array(row_offsets), bands)
    if signature_only:
        return pa.table({HashKeys.minhash: column})
    return samples.append_column(HashKeys.minhash, column)


def _minhash_block_minima(hashes, perm_a, perm_b):
    """Reduce one nonempty block with the existing unsigned hash arithmetic."""
    permuted = hashes[:, None] * perm_a[None, :]
    permuted += perm_b
    np.remainder(permuted, MERSENNE_PRIME, out=permuted)
    # Casting keeps the low 32 bits. It must happen before taking the minimum.
    return permuted.astype(np.uint32).min(axis=0)


def sha1_hash32(data):
    """
    Directly taken from datasketch package to avoid dependency.

    Parameters
    ----------
    data : bytes

    Returns
    -------
    int
    """
    return struct.unpack("<I", hashlib.sha1(data).digest()[:4])[0]


def check_band_params(num_bands: int, num_rows_per_band: int, num_perm: int):
    """
    Reject LSH band settings that need more rows than there are permutations.

    A band past the last permutation is empty and identical for every sample,
    which would mark all samples as duplicates of each other.
    """
    if num_bands * num_rows_per_band > num_perm:
        raise ValueError(
            f"num_bands * num_rows_per_band ({num_bands} * "
            f"{num_rows_per_band}) must not exceed num_permutations "
            f"({num_perm})."
        )


def optimal_param(
    threshold: float,
    num_perm: int,
    false_positive_weight: float = 0.5,
    false_negative_weight: float = 0.5,
):
    """
    Compute the optimal `MinHashLSH` parameter that minimizes the weighted sum
    of probabilities of false positive and false negative, taken from
    datasketch.

    :param threshold: float. The threshold for similarity
    :param num_perm: int. The number of permutations
    :param false_positive_weight: float. The weight of false positive
    :param false_negative_weight: float. The weight of false negative
    :return: Tuple[int, int]. The optimal `b` and `r` parameters. The number of
        bands, and the number of rows per band respectively
    """

    def false_positive_probability(th: float, band: int, rows: int):
        """Source: `datasketch.lsh`"""

        def proba(s):
            return 1 - (1 - s ** float(rows)) ** float(band)

        a, _ = integrate.quad(proba, 0.0, th)
        return a

    def false_negative_probability(th: float, band: int, rows: int):
        """Source: `datasketch.lsh`"""

        def proba(s):
            return 1 - (1 - (1 - s ** float(rows)) ** float(band))

        a, _ = integrate.quad(proba, th, 1.0)
        return a

    # object: minimize the weighted FP and FN ratio
    min_error = float("inf")
    opt = (0, 0)
    for b in range(1, num_perm + 1):
        max_r = int(num_perm / b)
        for r in range(1, max_r + 1):
            fp = false_positive_probability(threshold, b, r)
            fn = false_negative_probability(threshold, b, r)
            error = fp * false_positive_weight + fn * false_negative_weight
            if error < min_error:
                min_error = error
                opt = (b, r)
    return opt


@OPERATORS.register_module(OP_NAME)
class DocumentMinhashDeduplicator(Deduplicator):
    """Deduplicates samples at the document level using MinHash LSH.

    This operator computes MinHash values for each sample and uses Locality-Sensitive
    Hashing (LSH) to identify and remove near-duplicate documents. The Jaccard similarity
    threshold determines when two documents are considered duplicates. The tokenization
    method can be customized, and a Hugging Face tokenizer can be used for 'sentencepiece'
    tokenization. The minhash values are stored as bytes and are not kept in the final
    dataset. The number of bands and rows per band in LSH can be set manually or determined
    by an optimal parameter computation algorithm. Important notes:
    - If using 'punctuation' tokenization with an ignore pattern, ensure the pattern does
      not include punctuations.
    - For 'sentencepiece' tokenization, a tokenizer model path is required.
    - The deduplication process involves clustering and filtering, and only unique samples
      or the first sample in a cluster are retained.
    - Shingle hashes are folded in bounded blocks instead of materializing every shingle
      and every hash. Shingle hash and permutation buffers are bounded by the block
      size. Tokenization may still materialize all tokens for a document."""

    # The checkpoint configuration mirrors the initialized parameters and
    # includes the job's work directory.
    _NON_FINGERPRINT_ATTRS = Deduplicator._NON_FINGERPRINT_ATTRS | {"hash_tables", "_op_cfg"}

    def __init__(
        self,
        tokenization: str = "space",
        window_size: PositiveInt = 5,
        lowercase: bool = True,
        ignore_pattern: Optional[str] = None,
        num_permutations: PositiveInt = 256,
        jaccard_threshold: Annotated[float, Field(ge=0, le=1)] = 0.7,
        num_bands: Optional[PositiveInt] = None,
        num_rows_per_band: Optional[PositiveInt] = None,
        tokenizer_model: Optional[str] = None,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param tokenization: tokenization method for sample texts. It
            should be one of [space, punctuation, character,
            sentencepiece]. For English-like languages, we recommend
            to use 'space', for Chinese-like languages, we recommend
            to use 'character', and for multiple languages, we recommend
            to use 'sentencepiece'. If using 'sentencepiece', please
            provided the model path in the 'tokenizer_model' field.
        :param window_size: window size of shingling
        :param lowercase: whether to convert text to lower case first
        :param ignore_pattern: whether to ignore sub-strings with
            specific pattern when computing minhash
        :param num_permutations: number of permutations in minhash
            computing
        :param jaccard_threshold: the min jaccard similarity threshold
            in near-duplicate detection. When the jaccard similarity of
            two sample texts is >= this threshold, they are regarded as
            similar samples and this op will only keep one of them after
            deduplication
        :param num_bands: number of bands in LSH. Default it's None, and
            it will be determined by an optimal params computation
            algorithm by minimize the weighted sum of probs of False
            Positives and False Negatives. It must be provided together
            with num_rows_per_band.
        :param num_rows_per_band: number of rows in each band in LSH.
            Default it's None, and it will be determined by an optimal
            params computation algorithm. It must be provided together
            with num_bands.
        :param tokenizer_model: path for the sentencepiece model, used for
            sentencepiece tokenization.
        """
        super().__init__(*args, **kwargs)
        # about minhash computation
        self.tokenization = tokenization
        self.window_size = window_size
        self.lowercase = lowercase
        self.ignore_pattern = ignore_pattern
        if self.ignore_pattern:
            self.ignore_pattern = regex.compile(self.ignore_pattern)

        # check parameters
        if self.ignore_pattern and self.tokenization == "punctuation":
            logger.warning(
                "Be careful that tokenization with punctuations "
                "won't work if the ignore pattern includes "
                "punctuations."
            )
        self.punctuation_pattern = regex.compile(r"\p{P}")

        if self.tokenization == "sentencepiece":
            if tokenizer_model is None:
                raise ValueError("To use 'sentencepiece' tokenization, " "'tokenizer_model' is required.")
            self.tokenizer = prepare_sentencepiece_model(tokenizer_model)
        else:
            self.tokenizer = None

        # about deduplication
        self.num_permutation = num_permutations
        self.jaccard_threshold = jaccard_threshold
        self.num_bands = num_bands
        self.num_rows_per_band = num_rows_per_band

        # initialize deduplication parameters
        # check number of bands and rows
        if (self.num_bands is None) != (self.num_rows_per_band is None):
            # Otherwise a lone num_bands / num_rows_per_band would be
            # silently overwritten by the optimal params computation.
            raise ValueError(
                "`num_bands` and `num_rows_per_band` must be set together, "
                f"got num_bands={self.num_bands} and "
                f"num_rows_per_band={self.num_rows_per_band}."
            )
        if self.num_bands is None:
            self.num_bands, self.num_rows_per_band = optimal_param(
                self.jaccard_threshold,
                self.num_permutation,
            )
        check_band_params(self.num_bands, self.num_rows_per_band, self.num_permutation)

        # compute hash ranges and create hash tables
        self.hash_ranges = [
            (i * self.num_rows_per_band, (i + 1) * self.num_rows_per_band) for i in range(self.num_bands)
        ]
        self._reset_hash_tables()

        # generate permutations
        gen = np.random.RandomState(seed=42)
        self.perm_a, self.perm_b = np.array(
            [
                (
                    gen.randint(1, MERSENNE_PRIME, dtype=np.uint64),
                    gen.randint(0, MERSENNE_PRIME, dtype=np.uint64),
                )
                for _ in range(self.num_permutation)
            ],
            dtype=np.uint64,
        ).T

    def _iter_shingles(self, text):
        """Yield encoded shingles without hashing or keeping them all.

        The caller folds one bounded block at a time and deduplicates encoded
        shingles before SHA-1, so repeated shingles do not pay hashing or
        permutation cost. MinHash's minimum is unchanged by duplicates.
        """
        window_size = self.window_size
        if self.tokenization == "character":
            for i in range(len(text) - window_size + 1):
                yield str.encode(text[i : i + window_size])
        elif self.tokenization == "punctuation":
            tokens = self.punctuation_pattern.split(text)
            for i in range(len(tokens) - window_size + 1):
                yield str.encode(" ".join(tokens[i : i + window_size]))
        elif self.tokenization == "space":
            tokens = split_on_whitespace(text)
            for i in range(len(tokens) - window_size + 1):
                yield str.encode(" ".join(tokens[i : i + window_size]))
        elif self.tokenization == "sentencepiece":
            tokens = self.tokenizer.encode(text, out_type=str)
            for i in range(len(tokens) - window_size + 1):
                yield str.encode("".join(tokens[i : i + window_size]))
        else:
            raise NotImplementedError(f"Unimplemented tokenization method [{self.tokenization}]")

    def _fold_minhash_block(self, block, hash_values):
        """Deduplicate one block's shingles, then fold their hashes."""
        unique_shingles = set(block)
        if not unique_shingles:
            return
        hv = np.fromiter((sha1_hash32(shingle) for shingle in unique_shingles), dtype=np.uint64)
        block_min = _minhash_block_minima(hv, self.perm_a, self.perm_b)
        np.minimum(hash_values, block_min, out=hash_values)

    def compute_hash(self, sample):
        """
        Compute minhash values for the sample.

        :param sample: input sample
        :return: sample with minhash value.
        """
        # check if it's computed already
        if HashKeys.minhash in sample:
            return sample

        sample[HashKeys.minhash] = self._text_minhash(sample[self.text_key])
        return sample

    def _text_minhash(self, text):
        if self.lowercase:
            text = text.lower()
        if self.ignore_pattern:
            text = self.ignore_pattern.sub("", text)

        # Fold shingle hashes in bounded blocks instead of materializing the
        # full shingle set and a second full array of hashes.  ``np.minimum``
        # is associative, so the result is identical to the previous blockwise
        # implementation over ``np.unique`` shingles.
        bytes_per_token = self.num_permutation * np.dtype(np.uint64).itemsize
        tokens_per_block = max(1, _MINHASH_PERMUTATION_BLOCK_BYTES // bytes_per_token)
        hash_values = np.full(self.num_permutation, MAX_HASH, dtype=np.uint64)
        block = []
        for shingle in self._iter_shingles(text):
            block.append(shingle)
            if len(block) == tokens_per_block:
                self._fold_minhash_block(block, hash_values)
                block.clear()
        if block:
            self._fold_minhash_block(block, hash_values)

        return [bytes(hash_values[start:end].byteswap().data) for start, end in self.hash_ranges]

    def _map_hashes(self, dataset):
        from data_juicer.core.data.dj_dataset import NestedDataset

        # Custom formats, text lookup and overrides rely on the row callback.
        dataset_format = dataset.format
        if (
            type(self) not in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid)
            or self.is_batched_op()
            or not self.batch_size
            or self.batch_size < 0
            or self.use_cuda()
            or dataset_format["type"] not in (None, "python")
            or set(dataset_format["columns"]) != set(dataset.column_names)
            or "." in self.text_key
            or self.text_key not in dataset.column_names
            or HashKeys.minhash in dataset.column_names
        ):
            return super()._map_hashes(dataset)
        map_options = {
            "batched": True,
            "batch_size": min(self.batch_size, _MINHASH_BATCH_ROWS),
            "num_proc": self.runtime_np(),
        }
        hash_input = dataset
        physical_rows = None
        signature_indices = None
        band_bytes = self.num_rows_per_band * np.dtype(np.uint64).itemsize
        signature_bytes = self.num_bands * band_bytes
        use_arrow = (
            type(dataset) is NestedDataset
            and len(dataset) > 0
            and dataset_format["type"] is None
            and not dataset_format["format_kwargs"]
            and not dataset.list_indexes()
            and signature_bytes * map_options["batch_size"] <= np.iinfo(np.int32).max
        )
        if (
            type(dataset) is NestedDataset
            and len(dataset) > 0
            and len(dataset.column_names) > 1
            and dataset_format["type"] is None
            and (dataset._indices is None or (use_arrow and dataset.data.num_rows <= 4 * len(dataset)))
            and dataset.cache_files
            and not dataset.need_to_cleanup_caches
            and not cache_utils.CACHE_COMPRESS
            and not dataset.list_indexes()
            and dataset.data.nbytes > dataset.data.num_rows * signature_bytes
        ):
            # Map only the column needed by the hash worker and store only
            # signatures in its Arrow files. The other columns stay mapped
            # to the original dataset.
            hash_input = dataset.select_columns([self.text_key])
            if dataset._indices is not None:
                # A seed changes the logical order, while a canonical selection
                # of physical rows keeps the signature cache key stable.
                # Datasets' contiguous slicing uses signed Arrow table offsets.
                indices = dataset._indices.column(0).to_numpy().astype(np.int64, copy=False)
                physical_rows = np.unique(indices)
                backing = NestedDataset(hash_input.data, info=hash_input.info.copy(), split=hash_input.split)
                hash_rows, signature_indices = _minhash_representatives(dataset, physical_rows, self.text_key)
                hash_input = backing if len(hash_rows) == len(backing) else backing.select(hash_rows)
            map_options["remove_columns"] = [self.text_key]
        worker_cache = None
        num_proc = map_options["num_proc"] or 1
        if use_arrow and num_proc > 0:
            indices = None if hash_input._indices is None else hash_input._indices.column(0)
            if _has_cross_batch_repeats(
                hash_input.data.column(self.text_key), map_options["batch_size"], num_proc, indices
            ):
                worker_cache = _MinhashSignatureCache(_MINHASH_CACHE_BYTES // num_proc, signature_bytes)
        mapper = _hash_minhash_batch
        map_input = hash_input
        fn_kwargs = {"operator": self}
        if use_arrow:
            mapper = _hash_minhash_arrow_batch
            map_input = hash_input.with_format("arrow")
            fn_kwargs.update(band_bytes=band_bytes, signature_only=hash_input is not dataset, worker_cache=worker_cache)
        shared_cache = map_input.cache_files and cache_utils.is_caching_enabled() and not cache_utils.CACHE_COMPRESS
        fingerprint_operator = self
        fingerprint_options = map_options
        if shared_cache:
            # Datasets can reuse shards written with a different worker count
            # when the logical map key is shared. Workers still use map_options.
            # Preserve the configured integer type used by the original key.
            worker_type = type(self.num_proc) if isinstance(self.num_proc, int) else int
            cache_workers = worker_type(1)
            fingerprint_operator = copy(self)
            fingerprint_operator.num_proc = cache_workers
            fingerprint_options = {**map_options, "num_proc": cache_workers}
        # Worker kwargs contain execution-only state such as the work directory.
        fingerprint = generate_fingerprint(hash_input, fingerprint_operator._text_minhash, **fingerprint_options)
        cache_lock = nullcontext()
        if shared_cache:
            cache_path = map_input._get_cache_file_path(fingerprint)
            # Protect the cache check and shard publication with the same lock.
            cache_lock = FileLock(f"{cache_path}.lock")
        try:
            with cache_lock:
                mapped = map_input.map(
                    mapper,
                    fn_kwargs=fn_kwargs,
                    new_fingerprint=fingerprint,
                    desc=self._name + "_compute_hash",
                    **map_options,
                )
        except _RetryMinhashByRow:
            return super()._map_hashes(dataset)
        if use_arrow:
            # The Arrow format is temporary. Keep the logical map fingerprint
            # after restoring Python access, as Datasets does in transmit_format.
            mapped_fingerprint = mapped._fingerprint
            columns = (
                sorted(mapped.column_names) if hash_input is dataset and dataset._format_columns is not None else None
            )
            mapped.set_format(columns=columns, output_all_columns=dataset_format["output_all_columns"])
            mapped._fingerprint = mapped_fingerprint
        if hash_input is dataset:
            return mapped
        info = dataset.info.copy()
        info.features.update(mapped.features)
        if physical_rows is not None:
            # Attach signatures in physical row order while keeping the
            # original logical selection. Repeated indices share a signature.
            physical_to_logical = np.full(dataset.data.num_rows, -1, dtype=np.int64)
            if signature_indices is None:
                signature_indices = np.arange(len(physical_rows), dtype=np.int64)
            physical_to_logical[physical_rows] = signature_indices
            positions = pa.array(physical_to_logical, mask=physical_to_logical < 0)
            signatures = mapped.data.column(HashKeys.minhash).take(positions)
            table = concat_tables([dataset.data, pa.table({HashKeys.minhash: signatures})], axis=1)
            fingerprint = Hasher.hash((dataset._fingerprint, mapped._fingerprint, "indexed-minhash"))
            result = NestedDataset(
                table, info=info, split=dataset.split, indices_table=dataset._indices, fingerprint=fingerprint
            )
        else:
            result = NestedDataset(concatenate_datasets([dataset, mapped], info=info, split=dataset.split, axis=1))
        if dataset._format_columns is not None:
            result._format_columns = sorted(result.column_names)
        return result

    def _reset_hash_tables(self):
        # each table maps a band hash to the first sample that has it; a
        # set per hash would be allocated for every sample in every band
        self.hash_tables = [{} for _ in range(self.num_bands)]

    def process(self, dataset, show_num=0):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :return: deduplicated dataset and the sampled duplicate pairs.
        """
        self._reset_hash_tables()

        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, {}

        minhashes = dataset[HashKeys.minhash]
        # remove bytes minhash column otherwise unexpected error would occur
        # when exporting the processed dataset
        dataset = dataset.remove_columns([HashKeys.minhash])

        # make clusters -- union each sample with the first sample that
        # shares one of its band hashes. Roots are the smallest index of
        # each cluster, as UnionFind.union always keeps the minimum.
        logger.info(f"Start clustering for {len(dataset)} samples...")
        union_find = UnionFind()
        batch_size = 10000
        for i in tqdm(
            range(0, len(minhashes), batch_size), dynamic_ncols=True, desc="Iterating MinHashes of samples..."
        ):
            batch = minhashes[i : i + batch_size]
            for idx, hs in enumerate(batch, start=i):
                for h, hashtable in zip(hs, self.hash_tables):
                    first = hashtable.setdefault(h, idx)
                    if first != idx:
                        union_find.union(idx, first)
        logger.info(
            f"There are {len(set(union_find.parent.values()))} "
            f"clusters that includes multiple near-duplicate samples."
        )

        # record the duplicate sample pairs
        dup_pairs = {}
        if show_num > 0:
            for i in range(len(dataset)):
                cluster_idx = union_find.find(i)
                if cluster_idx != i:
                    if cluster_idx not in dup_pairs:
                        dup_pairs[cluster_idx] = [
                            dataset[cluster_idx],
                            dataset[i],
                        ]
                    else:
                        dup_pairs[cluster_idx].append(dataset[i])
                if len(dup_pairs) >= show_num:
                    break

        # Keep roots only. `select` avoids a Python UDF call for every row.
        keep_indices = [index for index in range(len(dataset)) if union_find.find(index) == index]
        dataset = dataset.select(keep_indices)
        logger.info(f"Keep {len(dataset)} samples after MinHash dedup.")

        return dataset, dup_pairs


@OPERATORS.register_module(f"{OP_NAME}_with_uid")
class DocumentMinhashDeduplicatorWithUid(DocumentMinhashDeduplicator):
    """
    A Deduplicator that performs document-level deduplication using MinHashLSH.

    Unlike `DocumentMinhashDeduplicator`, this class requires the dataset to include an additional column named
    '__dj__uid' of type int, with unique values for each sample. This column is essential for supporting
    incremental deduplication scenarios.

    For example, consider a scenario where you have an already deduplicated dataset A and a new dataset B that
    you wish to add. If you want to perform joint deduplication on both A and B while prioritizing the retention of
    data from A, you can ensure that all '__dj__uid' values in B are greater than those in A. Then, by applying
    this deduplicator to the combined dataset, duplicates will be resolved in favor of the entries from A.
    """

    def process(self, dataset, show_num=0):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :return: deduplicated dataset and the sampled duplicate pairs.
        """
        self._reset_hash_tables()

        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, {}

        minhashes = dataset[HashKeys.minhash]
        # remove bytes minhash column otherwise unexpected error would occur
        # when exporting the processed dataset
        dataset = dataset.remove_columns([HashKeys.minhash])
        uids = dataset[HashKeys.uid]

        # make clusters -- union each sample with the first sample that
        # shares one of its band hashes. Roots are the smallest uid of each
        # cluster, as UnionFind.union always keeps the minimum.
        logger.info(f"Start clustering for {len(dataset)} samples...")
        union_find = UnionFind()
        batch_size = 10000
        for i in tqdm(
            range(0, len(minhashes), batch_size), dynamic_ncols=True, desc="Iterating MinHashes of samples..."
        ):
            batch = minhashes[i : i + batch_size]
            batch_uid = uids[i : i + batch_size]
            for uid, hs in zip(batch_uid, batch):
                for h, hashtable in zip(hs, self.hash_tables):
                    first = hashtable.setdefault(h, uid)
                    if first != uid:
                        union_find.union(uid, first)
        logger.info(
            f"There are {len(set(union_find.parent.values()))} "
            f"clusters that includes multiple near-duplicate samples."
        )

        # record the duplicate sample pairs
        dup_pairs = {}
        if show_num > 0:
            uid2idx = {uid: idx for idx, uid in enumerate(iter_column(dataset, HashKeys.uid))}
            for i in range(len(dataset)):
                uid = uids[i]
                cluster_uid = union_find.find(uid)
                cluster_idx = uid2idx[cluster_uid]
                if cluster_uid != uid and cluster_idx not in dup_pairs:
                    dup_pairs[cluster_idx] = [
                        dataset[cluster_idx],
                        dataset[i],
                    ]
                if len(dup_pairs) >= show_num:
                    break

        # Keep the minimum UID in each component, in input row order. Read
        # only the UID column: filtering full rows also decodes text/media.
        keep_indices = [
            idx for idx, uid in enumerate(iter_column(dataset, HashKeys.uid)) if union_find.find(uid) == uid
        ]
        dataset = dataset.select(keep_indices)
        logger.info(f"Keep {len(dataset)} samples after MinHash dedup.")

        return dataset, dup_pairs
