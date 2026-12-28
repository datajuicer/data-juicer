# Some code here has been modified from:
# https://github.com/bigcode-project/bigcode-dataset/blob/main/near_deduplication/minhash_deduplication.py
# --------------------------------------------------------

import hashlib
import struct
from itertools import islice
from typing import Optional

import numpy as np
import regex
from loguru import logger
from pydantic import Field, PositiveInt
from tqdm import tqdm
from typing_extensions import Annotated

from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import prepare_sentencepiece_model

from ..base_op import OPERATORS, Deduplicator
from ..common.helper_func import UnionFind, split_on_whitespace

integrate = LazyLoader("scipy.integrate")
special = LazyLoader("scipy.special")

OP_NAME = "document_minhash_deduplicator"

MERSENNE_PRIME = np.uint64((1 << 61) - 1)
MAX_HASH = np.uint64((1 << 32) - 1)
_MINHASH_PERMUTATION_BLOCK_BYTES = 8 * 1024 * 1024
_WORD_SPLIT_BLOCK_CHARS = 1 << 16
_WORD_SHINGLE_BLOCK_TOKENS = 1 << 13


def _iter_literal_space_tokens(text):
    """Yield nonempty tokens separated by ASCII spaces in bounded slices."""
    start = 0
    while start < len(text):
        limit = start + _WORD_SPLIT_BLOCK_CHARS
        if limit < len(text):
            end = text.rfind(" ", start, limit)
            if end < 0:
                end = text.find(" ", limit)
        else:
            end = len(text)
        if end < 0:
            end = len(text)
        for token in text[start:end].split(" "):
            if token:
                yield token
        start = end + 1


def _shingle_starts(units, window_size):
    """Use one partial window only when no full window fits the document."""
    if len(units) < window_size:
        return range(1) if any(units) else range(0)
    return range(len(units) - window_size + 1)


def _iter_word_shingles(tokens, window_size):
    """Emit shingles with the original overlap between consecutive token blocks."""
    tokens = iter(tokens)
    carry = []
    block_size = max(_WORD_SHINGLE_BLOCK_TOKENS, window_size)
    while block := list(islice(tokens, block_size)):
        words = carry + block
        # A full block is at least one window wide, so only a short first block
        # can have too few words once the overlap is included.
        for start in _shingle_starts(words, window_size):
            yield str.encode(" ".join(words[start : start + window_size]))
        carry = words[-(window_size - 1) :] if window_size > 1 else []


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

    if 0 < threshold < 1 and num_perm > 0 and false_positive_weight > 0 and false_negative_weight > 0:
        band_counts = np.arange(1, num_perm + 1)
        rows_per_band = num_perm // band_counts
        bands = np.repeat(band_counts, rows_per_band)
        rows = np.concatenate([np.arange(1, count + 1) for count in rows_per_band])

        # Substitute u = s**rows in the integral of (1 - s**rows)**bands.
        # The full integral is Beta(1 / rows, bands + 1) / rows. Its
        # lower part is the non-collision area below the threshold.
        log_x = rows * np.log(threshold)
        shape = 1 / rows
        total = special.beta(shape, bands + 1) * shape
        below = total * special.betainc(shape, bands + 1, np.exp(log_x))
        above = total * special.betainc(bands + 1, shape, -np.expm1(log_x))
        losses = false_positive_weight * np.maximum(threshold - below, 0) + false_negative_weight * above

        best = int(np.argmin(losses))
        # Keep the original evaluation when the two best candidates are
        # within twice quad's default absolute tolerance on the weighted sum.
        tolerance = 3e-8 * (false_positive_weight + false_negative_weight)
        if np.count_nonzero(losses <= losses[best] + tolerance) == 1:
            return int(bands[best]), int(rows[best])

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


def _iter_trace_rows(dataset, row_indices_by_group):
    from itertools import islice

    from datasets import Dataset

    from data_juicer.core.data.dj_dataset import NestedDataset, nested_obj_factory

    # Custom formats can distinguish single rows from batches. Datasets
    # cannot reconstruct individual rows from a batch with no columns.
    requested = ((group, index) for group, indices in row_indices_by_group.items() for index in indices)
    dataset_format = dataset.format if type(dataset) in (Dataset, NestedDataset) else None
    if (
        dataset_format is None
        or dataset_format["type"] is not None
        or not (dataset_format["columns"] or dataset_format["output_all_columns"])
    ):
        for group, index in requested:
            yield group, dataset[index]
        return

    while batch := list(islice(requested, 256)):
        groups, indices = zip(*batch)
        rows = dataset.__getitems__(list(indices))
        if type(dataset) is NestedDataset:
            rows = nested_obj_factory(rows)
        yield from zip(groups, rows, strict=True)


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
        :param window_size: window size of shingling. Shorter nonempty
            documents contribute one shingle over their available tokens.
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
            for i in _shingle_starts(text, window_size):
                yield str.encode(text[i : i + window_size])
        elif self.tokenization == "punctuation":
            if len(text) >= _WORD_SPLIT_BLOCK_CHARS:
                yield from _iter_word_shingles(self.punctuation_pattern.splititer(text), window_size)
            else:
                tokens = self.punctuation_pattern.split(text)
                for i in _shingle_starts(tokens, window_size):
                    yield str.encode(" ".join(tokens[i : i + window_size]))
        elif self.tokenization == "space":
            if len(text) >= _WORD_SPLIT_BLOCK_CHARS:
                yield from _iter_word_shingles(_iter_literal_space_tokens(text), window_size)
            else:
                tokens = split_on_whitespace(text)
                for i in _shingle_starts(tokens, window_size):
                    yield str.encode(" ".join(tokens[i : i + window_size]))
        elif self.tokenization == "sentencepiece":
            tokens = self.tokenizer.encode(text, out_type=str)
            for i in _shingle_starts(tokens, window_size):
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

        text = sample[self.text_key]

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

        sample[HashKeys.minhash] = [bytes(hash_values[start:end].byteswap().data) for start, end in self.hash_ranges]
        return sample

    def _reset_hash_tables(self):
        # each table maps a band hash to the first sample that has it; a
        # set per hash would be allocated for every sample in every band
        self.hash_tables = [{} for _ in range(self.num_bands)]

    def _process_trace_indices(self, dataset, show_num, first_pair_only=False):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :param first_pair_only: keep only the first pair from each traced group.
        :return: retained dataset, trace source, and ordered trace row indices.
        """
        self._reset_hash_tables()

        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, dataset, {}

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

        # The forest contains only rows that participated in a collision.
        # A missing entry is a singleton and can be kept without inserting it.
        parents = union_find.parent
        trace_indices = {}
        keep_indices = []
        for i in range(len(dataset)):
            if parents.get(i, i) == i:
                keep_indices.append(i)
            elif len(trace_indices) < show_num:
                cluster_idx = union_find.find(i)
                indices = trace_indices.setdefault(cluster_idx, [cluster_idx])
                if not first_pair_only or len(indices) == 1:
                    indices.append(i)
        retained = dataset.select(keep_indices)
        logger.info(f"Keep {len(retained)} samples after MinHash dedup.")

        return retained, dataset, trace_indices

    def process(self, dataset, show_num=0):
        """Return the deduplicated dataset and sampled duplicate groups."""
        retained, trace_source, trace_indices = self._process_trace_indices(dataset, show_num)
        duplicate_groups = {group: [] for group in trace_indices}
        if duplicate_groups:
            for group, row in _iter_trace_rows(trace_source, trace_indices):
                duplicate_groups[group].append(row)
        return retained, duplicate_groups

    def _reduce(self, dataset, tracer):
        if tracer is None:
            return super()._reduce(dataset, tracer)

        from datasets import Dataset

        from data_juicer.core.data.dj_dataset import NestedDataset
        from data_juicer.core.tracer.tracer import Tracer

        if (
            type(self) not in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid)
            or type(tracer) is not Tracer
            or type(dataset) not in (Dataset, NestedDataset)
            or dataset.format["type"] is not None
        ):
            return super()._reduce(dataset, tracer)

        show_num = tracer.show_num if tracer.should_trace_op(self._name) else 0
        retained, trace_source, trace_indices = self._process_trace_indices(dataset, show_num, first_pair_only=True)
        rows = (row for _, row in _iter_trace_rows(trace_source, trace_indices))
        tracer.trace_duplicate_pairs(self._name, zip(rows, rows, strict=True), len(trace_indices))
        return retained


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

    def _process_trace_indices(self, dataset, show_num, first_pair_only=False):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :param first_pair_only: accepted for both modes. UID traces use one pair per group.
        :return: retained dataset, trace source, and ordered trace row indices.
        """
        self._reset_hash_tables()

        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, dataset, {}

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

        parents = union_find.parent
        trace_indices = {}
        if show_num > 0:
            # Representatives may occur later in input order than the first
            # duplicate sampled for their group. Resolve their rows after the scan.
            first_duplicate = {}
            representative_rows = {}
            keep_indices = []
            for idx, uid in enumerate(iter_column(dataset, HashKeys.uid)):
                parent = parents.get(uid)
                if parent is None or uid == parent:
                    keep_indices.append(idx)
                    # A singleton cannot be the representative of a traced pair.
                    if parent is not None:
                        representative_rows[uid] = idx
                elif len(first_duplicate) < show_num:
                    first_duplicate.setdefault(union_find.find(uid), idx)
            for root, duplicate_idx in first_duplicate.items():
                root_idx = representative_rows[root]
                trace_indices[root_idx] = [root_idx, duplicate_idx]
        else:
            keep_indices = [
                idx for idx, uid in enumerate(iter_column(dataset, HashKeys.uid)) if parents.get(uid, uid) == uid
            ]
        retained = dataset.select(keep_indices)
        logger.info(f"Keep {len(retained)} samples after MinHash dedup.")

        return retained, dataset, trace_indices
