# Some code here has been modified from:
# https://github.com/bigscience-workshop/data-preparation
# --------------------------------------------------------

from collections import deque
from hashlib import md5
from itertools import combinations, islice
from struct import Struct
from typing import Dict, Optional

import numpy as np
import regex
from loguru import logger
from pydantic import PositiveInt

from data_juicer.utils.constant import HashKeys
from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Deduplicator
from ..common.helper_func import split_on_whitespace

simhash = LazyLoader("simhash", "simhash-pybind")
sparse = LazyLoader("scipy.sparse", "scipy")
csgraph = LazyLoader("scipy.sparse.csgraph", "scipy")

OP_NAME = "document_simhash_deduplicator"

_HASH_BATCH_SIZE = 8192
_HASH_PREFIX = Struct(">Q")
_MATCH_BATCH_EDGES = 1 << 20
_MATCH_CHUNK_PAIRS = 1 << 18
_SIEVE_MIN_SIZE = 2048
_SIEVE_MAX_BITS = 20
_SIEVE_MIX = np.uint64(0x9E3779B97F4A7C15)
_BYTE_POPCOUNT = np.array([bin(byte).count("1") for byte in range(256)], dtype=np.uint8)


def _stream_simhash(shingles):
    # simhash.compute materializes both a Python list and a C++ vector.
    # Read the same first eight MD5 bytes as simhash.unsigned_hash, in
    # big-endian order, without creating a Python integer per shingle.
    digests = (md5(shingle).digest() for shingle in shingles)
    ones = np.zeros(64, dtype=np.uint64)
    count = 0
    while (batch := np.fromiter(islice(digests, _HASH_BATCH_SIZE), dtype="V8")).size:
        bits = np.unpackbits(batch.view(np.uint8)).reshape(-1, 64)
        ones += bits.sum(axis=0)
        count += batch.size

    # Only a strict majority sets a bit, including across batch boundaries.
    return int.from_bytes(np.packbits(ones > count // 2).tobytes(), "big")


def _popcount_bytes(values):
    return _BYTE_POPCOUNT[values.view(np.uint8)].reshape(-1, 8).sum(axis=1)


# np.bitwise_count needs NumPy 2.0
_popcount = getattr(np, "bitwise_count", _popcount_bytes)


def _block_masks(num_blocks):
    """Split the 64 bits into num_blocks contiguous blocks."""
    masks, start = [], 0
    for block in range(num_blocks):
        width = 64 // num_blocks + (block < 64 % num_blocks)
        masks.append(((1 << width) - 1) << start)
        start += width
    return masks


def _roots(parent, nodes):
    """Follow parent links until every node reaches its root."""
    roots = parent[nodes]
    while True:
        above = parent[roots]
        if np.array_equal(above, roots):
            return roots
        roots = above


def _unmerged_runs(positions, offset, order, parent):
    """Drop the runs whose remaining pairs are already in one component.

    Consecutive positions belong to the same run of equal keys, and the pairs
    still to compare are (p, p + offset) for each position p.
    """
    if not positions.size:
        return positions
    starts = np.flatnonzero(np.diff(positions, prepend=-2) != 1)
    left, right = _roots(parent, order[positions]), _roots(parent, order[positions + offset])
    low = np.minimum.reduceat(np.minimum(left, right), starts)
    high = np.maximum.reduceat(np.maximum(left, right), starts)
    mixed = np.repeat(low != high, np.diff(np.append(starts, len(positions))))
    return positions[mixed]


def _cluster_simhashes(hashes, num_blocks, hamming_distance):
    """Group the distinct hashes linked by Hamming distances within a bound.

    The components are the same as merging every pair that simhash.find_all
    returns, but the pairs are never all kept. Two hashes within the distance
    are equal on at least num_blocks - hamming_distance blocks, so they share
    a run after sorting by those blocks. Matches found in the runs are merged
    into the components in batches of bounded size, and runs whose hashes are
    already connected are skipped.

    :param hashes: uint64 SimHash values, possibly repeated.
    :param num_blocks: number of blocks of the 64 bits.
    :param hamming_distance: max Hamming distance of a match.
    :return: dict that maps every distinct hash with a match to the smallest
        hash of its component.
    """
    values = np.unique(hashes)
    size = len(values)
    if size <= 1:
        return {}
    index_type = np.int32 if size < 2**31 else np.int64
    batch_edges = max(_MATCH_BATCH_EDGES, size)
    sieve_bits = min(max((size * 16).bit_length() - 1, 12), _SIEVE_MAX_BITS)
    sieve_size = 1 << sieve_bits
    use_sieve = size >= _SIEVE_MIN_SIZE and size * 2 <= sieve_size
    sieve_shift = np.uint64(64 - sieve_bits)
    # Values are sorted. A root is the smallest index of its component, and
    # links only point to smaller indices.
    parent = np.arange(size, dtype=index_type)
    pending = []
    pending_edges = 0
    merges = 0

    def merge():
        nonlocal pending, pending_edges, merges
        left = _roots(parent, np.concatenate([edge[0] for edge in pending]))
        right = _roots(parent, np.concatenate([edge[1] for edge in pending]))
        nodes = np.unique(np.concatenate([left, right]))
        rows, cols = np.searchsorted(nodes, left), np.searchsorted(nodes, right)
        graph = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(len(nodes), len(nodes)))
        _, components = csgraph.connected_components(graph, directed=False)
        _, first = np.unique(components, return_index=True)
        parent[nodes] = nodes[first[components]]
        # point every value at its root, so equal parents mean connected
        parent[:] = _roots(parent, np.arange(size, dtype=index_type))
        pending, pending_edges = [], 0
        merges += 1

    for blocks in combinations(_block_masks(num_blocks), num_blocks - hamming_distance):
        mask = np.uint64(sum(blocks))
        run_len = size
        if use_sieve:
            # Hash masked keys into a bounded table so sparse tables only sort
            # colliding buckets. Equal masked keys always share a bucket.
            keys = values & mask
            buckets = keys ^ (keys >> np.uint64(32))
            del keys
            buckets *= _SIEVE_MIX
            buckets >>= sieve_shift
            buckets = buckets.astype(np.uint32)
            counts = np.bincount(buckets, minlength=sieve_size)
            cand = np.flatnonzero(counts[buckets] > 1)
            del counts, buckets
            if not cand.size:
                continue
            if cand.size <= size // 2:
                cand_idx = cand.astype(index_type)
                run_len = cand.size
                sub_keys = values[cand_idx] & mask
                sub_order = np.argsort(sub_keys)
                order = cand_idx[sub_order]
                keys = sub_keys[sub_order]
                del cand_idx, sub_keys, sub_order
            else:
                keys = values & mask
                order = np.argsort(keys).astype(index_type)
                keys = keys[order]
        else:
            keys = values & mask
            order = np.argsort(keys).astype(index_type)
            keys = keys[order]
        # same[p]: sorted positions p and p + 1 share their key
        same = keys[1:] == keys[:-1]
        del keys
        offset = 1
        positions = np.flatnonzero(same).astype(index_type)
        if merges and positions.size:
            positions = _unmerged_runs(positions, offset, order, parent)
        while positions.size:
            merges_before = merges
            # bound the temporary arrays of one offset
            for start in range(0, positions.size, _MATCH_CHUNK_PAIRS):
                chunk = positions[start : start + _MATCH_CHUNK_PAIRS]
                left, right = order[chunk], order[chunk + offset]
                # roots since the last merge; equal ones are already connected
                unlinked = parent[left] != parent[right]
                left, right = left[unlinked], right[unlinked]
                match = _popcount(values[left] ^ values[right]) <= hamming_distance
                if match.any():
                    pending.append((left[match], right[match]))
                    pending_edges += len(pending[-1][0])
                    if pending_edges >= batch_edges:
                        merge()
            if merges != merges_before:
                positions = _unmerged_runs(positions, offset, order, parent)
            # p and p + offset share a key, so p and p + offset + 1 do when
            # p + offset and p + offset + 1 do
            positions = positions[positions + offset < run_len - 1]
            positions = positions[same[positions + offset]]
            offset += 1
    if pending:
        merge()
    if not merges:
        return {}

    # merge() leaves every value pointing at its root
    linked = parent != np.arange(size, dtype=index_type)
    matched = linked.copy()
    matched[parent[linked]] = True
    return dict(zip(values[matched].tolist(), values[parent[matched]].tolist()))


@OPERATORS.register_module(OP_NAME)
class DocumentSimhashDeduplicator(Deduplicator):
    """Deduplicates samples at the document level using SimHash.

    This operator computes SimHash values for each sample and removes duplicates based on a
    specified Hamming distance threshold. It supports different tokenization methods:
    'space', 'punctuation', and 'character'. The SimHash is computed over shingles of a
    given window size, and the deduplication process clusters similar documents and retains
    only one from each cluster. The default mode converts text to lowercase and can ignore
    specific patterns. The key metric, Hamming distance, is used to determine similarity
    between SimHash values. Important notes:
    - The `ignore_pattern` parameter can be used to exclude certain substrings during
      SimHash computation.
    - For punctuation-based tokenization, the `ignore_pattern` should not include
      punctuations to avoid conflicts.
    - The `hamming_distance` must be less than the number of blocks (`num_blocks`).
    - Only the first sample in each cluster is retained by default."""

    def __init__(
        self,
        tokenization: str = "space",
        window_size: PositiveInt = 6,
        lowercase: bool = True,
        ignore_pattern: Optional[str] = None,
        num_blocks: PositiveInt = 6,
        hamming_distance: PositiveInt = 4,
        *args,
        **kwargs,
    ):
        """
        Initialization method :param tokenization: tokenization method for
        sample texts.

        It should be one of [space, punctuation, character]. For
        English-like languages, we recommend to use 'space'. And for
        Chinese-like languages, we recommend to use 'character'

        :param tokenization: tokenization method for sample texts
        :param window_size: window size of shingling
        :param lowercase: whether to convert text to lower case first
        :param ignore_pattern: whether to ignore sub-strings with
            specific pattern when computing simhash
        :param num_blocks: number of blocks in simhash computing
        :param hamming_distance: the max hamming distance threshold in
            near-duplicate detection. When the hamming distance of two
            sample texts is <= this threshold, they are regarded as
            similar samples and this op will only keep one of them after
            deduplication. This threshold should be always less than
            num_blocks
        """
        # about simhash computation
        super().__init__(*args, **kwargs)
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

        # about deduplication
        if num_blocks > 64:
            raise ValueError(f"num_blocks must be at most 64 for a 64-bit SimHash, got {num_blocks}.")
        if hamming_distance >= num_blocks:
            raise ValueError(
                f"hamming_distance ({hamming_distance}) must be less than "
                f"num_blocks ({num_blocks}); otherwise a block-level match "
                f"cannot bound the Hamming distance."
            )
        self.num_blocks = num_blocks
        self.hamming_distance = hamming_distance

    def compute_hash(self, sample):
        """
        Compute simhash values for the sample.

        :param sample: input sample
        :return: sample with simhash value.
        """
        # check if it's computed already
        if HashKeys.simhash in sample:
            return sample

        text = sample[self.text_key]

        if self.lowercase:
            text = text.lower()
        if self.ignore_pattern:
            text = self.ignore_pattern.sub("", text)

        shingles = self._shingles(text)
        if len(text) <= _HASH_BATCH_SIZE:
            # For small documents the native reduction avoids NumPy setup.
            unpack = _HASH_PREFIX.unpack_from
            value = simhash.compute([unpack(md5(shingle).digest())[0] for shingle in shingles])
        else:
            value = _stream_simhash(shingles)
        sample[HashKeys.simhash] = str(np.uint64(value))
        return sample

    def _shingles(self, text):
        # Always emit one shingle for a short document, even when it is empty.
        size = self.window_size
        if self.tokenization == "character":
            for start in range(max(len(text) - size + 1, 1)):
                end = start + size
                yield text[start:end].encode()
            return

        if self.tokenization == "punctuation":
            # Keep empty fields at the edges and between adjacent marks.
            tokens = self.punctuation_pattern.splititer(text, concurrent=False)
        elif self.tokenization == "space":
            # split_on_whitespace only splits on ASCII spaces by default.
            if len(text) <= _HASH_BATCH_SIZE:
                tokens = iter(split_on_whitespace(text))
            else:
                tokens = filter(None, regex.splititer(" ", text, concurrent=False))
        else:
            raise NotImplementedError(f"Unimplemented tokenization method [{self.tokenization}]")

        window = deque(islice(tokens, size), maxlen=size)
        yield " ".join(window).encode()
        for token in tokens:
            window.append(token)
            yield " ".join(window).encode()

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
            return dataset, {}

        # read the hash column once: iterating dataset[column] decodes it
        # row by row
        simhashes_str = dataset[HashKeys.simhash][:]
        # convert to uint64 for faster integer-keyed dicts
        simhashes = np.uint64(simhashes_str)
        # release the strings for the hash sets below
        del simhashes_str

        # find matches
        logger.info(f"Start querying {len(dataset)} samples.")
        # Matching pairs are merged in bounded batches: a dense duplicate
        # cluster can contain millions of pairs, which simhash.find_all would
        # return all at once.
        parent = _cluster_simhashes(simhashes, self.num_blocks, self.hamming_distance)
        logger.info(f"Querying done, found {len(parent)} hashes with matches.")

        # Keep the previous set-pop traversal order for cluster numbering and
        # show_num sampling; union roots must not determine which traces win.
        unique_hashes = set(simhashes.tolist())
        hash2cluster: Dict[int, int] = {}
        root2cluster = {}
        dup_pairs = {}
        while unique_hashes:
            hash_val = unique_hashes.pop()
            if hash_val not in parent:
                continue
            root = parent[hash_val]
            if root not in root2cluster:
                cluster_id = len(root2cluster)
                root2cluster[root] = cluster_id
                if show_num > 0 and len(dup_pairs) < show_num:
                    dup_pairs[cluster_id] = []
            hash2cluster[hash_val] = root2cluster[root]
        logger.info(f"Found {len(root2cluster)} clusters and {len(parent)} hashes.")

        # filter duplicated samples
        # NOTICE: For now, we only keep the first sample in a cluster. Maybe
        # there are some better strategies later.
        # The kept indices are computed from the hash column alone, so the
        # other columns are never decoded.
        visited_clusters = set()
        visited_hashes = set()
        exact = {}
        keep = []
        for idx, sample_hash_val in enumerate(simhashes):
            if sample_hash_val not in hash2cluster:
                # single-sample cluster, we need to check hash value still.
                if sample_hash_val not in visited_hashes:
                    visited_hashes.add(sample_hash_val)
                    keep.append(idx)
                elif len(dup_pairs) + len(exact) < show_num:
                    exact.setdefault(sample_hash_val, idx)
            else:
                cluster_num = hash2cluster[sample_hash_val]
                if show_num > 0 and cluster_num in dup_pairs and len(dup_pairs[cluster_num]) < 2:
                    dup_pairs[cluster_num].append(dataset[idx])
                # regular cluster, check cluster number.
                if cluster_num not in visited_clusters:
                    visited_clusters.add(cluster_num)
                    keep.append(idx)

        # Exact repeats outside near-duplicate clusters use the remaining
        # trace budget. Only look up representatives for the selected pairs.
        if exact:
            first = {}
            for idx in keep:
                value = simhashes[idx]
                if value in exact:
                    first[value] = idx
                    if len(first) == len(exact):
                        break
            for cluster_id, (value, idx) in enumerate(exact.items(), start=len(root2cluster)):
                dup_pairs[cluster_id] = [dataset[first[value]], dataset[idx]]

        dataset = dataset.select(keep)
        logger.info(f"Keep {len(dataset)} samples after SimHash dedup.")

        return dataset, dup_pairs
