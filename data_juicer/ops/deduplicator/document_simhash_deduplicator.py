# Some code here has been modified from:
# https://github.com/bigscience-workshop/data-preparation
# --------------------------------------------------------

from collections import deque
from hashlib import md5
from itertools import islice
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

OP_NAME = "document_simhash_deduplicator"

_HASH_BATCH_SIZE = 8192
_HASH_PREFIX = Struct(">Q")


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

        # find matches
        logger.info(f"Start querying {len(dataset)} samples.")
        matches = simhash.find_all(
            simhashes,
            self.num_blocks,
            self.hamming_distance,
        )
        logger.info(f"Querying done, found {len(matches)} matches.")

        # Merge matches directly instead of storing both directions of every
        # edge in an adjacency graph. Dense duplicate clusters need O(V) extra
        # clustering state rather than O(V + E), excluding find_all's output.
        parent = {}
        sizes = {}

        def find_root(value):
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        for x, y in matches:
            px = parent.setdefault(x, x)
            py = parent.setdefault(y, y)
            # Most edges in a dense cluster join already merged nodes.
            if px == py:
                continue
            if parent[px] != px:
                px = find_root(px)
            if parent[py] != py:
                py = find_root(py)
            if px == py:
                continue
            sx, sy = sizes.get(px, 1), sizes.get(py, 1)
            if sx < sy:
                px, py = py, px
            parent[py] = px
            sizes[px] = sx + sy
        del matches, sizes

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
            if parent[root] != root:
                root = find_root(root)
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
