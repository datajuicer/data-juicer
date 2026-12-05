# Some code here has been modified from:
# https://github.com/bigcode-project/bigcode-dataset/blob/main/near_deduplication/minhash_deduplication.py
# --------------------------------------------------------

import hashlib
import struct
from typing import Optional

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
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

OP_NAME = "document_minhash_deduplicator"

MERSENNE_PRIME = np.uint64((1 << 61) - 1)
MAX_HASH = np.uint64((1 << 32) - 1)
_MINHASH_PERMUTATION_BLOCK_BYTES = 8 * 1024 * 1024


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


_MINHASH_COLLISION_BATCH_ROWS = 10000
_MINHASH_MIN_ARROW_CHUNK_ROWS = 32
_MINHASH_BINARY_OFFSET_LIMIT = np.iinfo(np.int32).max
_MINHASH_ARROW_BAND_WINDOW_ROWS = 384 * 1024


def _encode_arrow_band(minhashes, band, *, wide_offsets=False):
    values = pc.list_element(minhashes, band)
    if wide_offsets or values.nbytes > _MINHASH_BINARY_OFFSET_LIMIT:
        values = values.cast(pa.large_binary())
    # Keep nulls in the indices so Arrow can unify dictionaries across windows.
    return pc.dictionary_encode(values, null_encoding="mask").combine_chunks()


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

    def _cluster_dataset(self, dataset, *, with_uid=False):
        from datasets import Dataset

        from data_juicer.core.data.dj_dataset import NestedDataset

        if (
            type(self) in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid)
            and type(dataset) in (Dataset, NestedDataset)
            and _MINHASH_COLLISION_BATCH_ROWS <= len(dataset) <= np.iinfo(np.int32).max
            and dataset.format["type"] is None
            and set(dataset.format["columns"]) == set(dataset.column_names)
        ):
            column = dataset.data.column(HashKeys.minhash)
            uid_column = dataset.data.column(HashKeys.uid) if with_uid else None
            if (
                pa.types.is_list(column.type)
                and pa.types.is_binary(column.type.value_type)
                # Repeated kernel calls dominate on fragmented row-wise output.
                and len(dataset) >= _MINHASH_MIN_ARROW_CHUNK_ROWS * column.num_chunks
                # Dictionary encoding scans the backing column. Use the row
                # path for sparse views or physical positions beyond int32.
                and len(column) <= min(4 * len(dataset), np.iinfo(np.int32).max)
                and (uid_column is None or pa.types.is_integer(uid_column.type))
            ):
                lengths = pc.list_value_length(column)
                size = pc.min_max(lengths).as_py()
                if size["min"] == size["max"] == self.num_bands:
                    row_indices = dataset._indices.column(0) if dataset._indices is not None else None
                    if row_indices is not None:
                        if lengths.null_count:
                            lengths = pc.take(lengths, row_indices)
                        if uid_column is not None:
                            uid_column = pc.take(uid_column, row_indices)
                    if not lengths.null_count and (uid_column is None or not uid_column.null_count):
                        uids = uid_column.to_numpy() if uid_column is not None else None
                        return self._cluster_minhashes(column, uids, row_indices=row_indices)
        uids = dataset[HashKeys.uid] if with_uid else None
        return self._cluster_minhashes(dataset[HashKeys.minhash], uids)

    def _cluster_arrow_minhashes(self, minhashes, uids, *, row_indices=None):
        union_find = UnionFind()
        count = len(minhashes) if row_indices is None else len(row_indices)
        positions = np.arange(count, dtype=np.int32)
        last_joined = np.full(count, -1, dtype=np.int32)
        window = _MINHASH_ARROW_BAND_WINDOW_ROWS
        # Reconcile local dictionaries only when the leading band compresses
        # well. High-cardinality inputs can use the single encoding pass.
        windowed = (
            len(minhashes) >= 2 * window
            and len(_encode_arrow_band(minhashes.slice(0, window), 0).dictionary) <= window // 2
        )
        wide_offsets = windowed and minhashes.nbytes > _MINHASH_BINARY_OFFSET_LIMIT
        description = "Checking MinHash bands in windows..." if windowed else "Checking MinHash bands..."
        for band in tqdm(range(self.num_bands), dynamic_ncols=True, desc=description):
            # Hold one band's dictionary at a time. Band order can change
            # the union sequence, but each component still keeps its minimum.
            if windowed:
                # Only the encoded indices and dictionaries survive projection
                # of each window. Unify them before finding the first matches.
                encoded = pa.chunked_array(
                    [
                        _encode_arrow_band(minhashes.slice(start, window), band, wide_offsets=wide_offsets)
                        for start in range(0, len(minhashes), window)
                    ]
                ).combine_chunks()
            else:
                encoded = _encode_arrow_band(minhashes, band)
            distinct = len(encoded.dictionary)
            indices = encoded.indices
            del encoded
            if row_indices is not None:
                # Gather integer codes in logical order. Gathering signatures
                # before encoding would copy the payloads of every band.
                indices = pc.take(indices, row_indices)
            if indices.null_count:
                indices = pc.fill_null(indices, distinct)
                distinct += 1
            if row_indices is None and distinct == count:
                continue
            codes = indices.to_numpy()
            first = np.full(distinct, count, dtype=np.int32)
            np.minimum.at(first, codes, positions)
            # Bound the temporary index arrays and Python objects even when
            # most rows in a band share a collision target.
            for start in range(0, len(codes), _MINHASH_COLLISION_BATCH_ROWS):
                batch = slice(start, start + _MINHASH_COLLISION_BATCH_ROWS)
                rows = positions[batch]
                targets = first[codes[batch]]
                duplicates = (targets != rows) & (targets != last_joined[batch])
                rows = rows[duplicates]
                matches = targets[duplicates]
                last_joined[rows] = matches
                if uids is not None:
                    rows, matches = uids[rows], uids[matches]
                for row_id, first_id in zip(rows.tolist(), matches.tolist(), strict=True):
                    if row_id != first_id:
                        union_find.union(row_id, first_id)
        return union_find

    def _cluster_minhashes(self, minhashes, uids=None, *, row_indices=None):
        if isinstance(minhashes, pa.ChunkedArray):
            union_find = self._cluster_arrow_minhashes(minhashes, uids, row_indices=row_indices)
        else:
            union_find = self._cluster_python_minhashes(minhashes, uids)

        # Only rows involved in a collision are in the forest. Intermediate
        # parents can still appear in the map after a merge.
        duplicate_clusters = sum(row_id == parent for row_id, parent in union_find.parent.items())
        logger.info(f"There are {duplicate_clusters} clusters that includes multiple near-duplicate samples.")
        return union_find

    def _cluster_python_minhashes(self, minhashes, uids):
        # The band tables are only needed while finding collision edges.
        # Release them before selecting survivors or loading trace rows.
        tables = [{} for _ in range(self.num_bands)]
        union_find = UnionFind()
        batch_size = _MINHASH_COLLISION_BATCH_ROWS
        previous_hashes = None
        previous_row_id = None
        for start in tqdm(
            range(0, len(minhashes), batch_size), dynamic_ncols=True, desc="Iterating MinHashes of samples..."
        ):
            batch = minhashes[start : start + batch_size]
            row_ids = range(start, start + len(batch)) if uids is None else uids[start : start + batch_size]
            for row_id, hashes in zip(row_ids, batch):
                signature = hashes if type(hashes) is list else None
                if signature and signature == previous_hashes:
                    # The preceding row already joined the components for
                    # every band in this signature.
                    if row_id != previous_row_id:
                        union_find.union(row_id, previous_row_id)
                else:
                    last_joined = row_id
                    for band_hash, table in zip(hashes, tables):
                        first = table.setdefault(band_hash, row_id)
                        # Several bands can point to the same earlier row.
                        # Keep every band lookup and link that row only once
                        # while it remains the most recent collision target.
                        if first != row_id and first != last_joined:
                            union_find.union(row_id, first)
                            last_joined = first
                previous_hashes = signature
                previous_row_id = row_id

        return union_find

    def process(self, dataset, show_num=0):
        """
        For doc-level, dataset --> dataset.

        :param dataset: input dataset
        :param show_num: number of traced samples used when tracer is
            open.
        :return: deduplicated dataset and the sampled duplicate pairs.
        """
        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, {}

        # make clusters -- union each sample with the first sample that
        # shares one of its band hashes. Roots are the smallest index of
        # each cluster, as UnionFind.union always keeps the minimum.
        logger.info(f"Start clustering for {len(dataset)} samples...")
        union_find = self._cluster_dataset(dataset)
        # Do not export the binary signatures.
        dataset = dataset.remove_columns([HashKeys.minhash])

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
        # no need to deduplicate because too few samples
        if len(dataset) <= 1:
            # Keep the early return consistent with the main path: the bytes
            # minhash column must not be exported.
            if HashKeys.minhash in dataset.column_names:
                dataset = dataset.remove_columns([HashKeys.minhash])
            return dataset, {}

        # make clusters -- union each sample with the first sample that
        # shares one of its band hashes. Roots are the smallest uid of each
        # cluster, as UnionFind.union always keeps the minimum.
        logger.info(f"Start clustering for {len(dataset)} samples...")
        union_find = self._cluster_dataset(dataset, with_uid=True)
        # Do not export the binary signatures.
        dataset = dataset.remove_columns([HashKeys.minhash])
        uids = dataset[HashKeys.uid]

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
