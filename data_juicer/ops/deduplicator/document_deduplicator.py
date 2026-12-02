# Some code here has been modified from:
# https://github.com/bigscience-workshop/data-preparation/blob/main/preprocessing/training/01a_catalogue_cleaning_and_filtering/clean_helpers/deduplication.py
# --------------------------------------------------------

import hashlib
import string
from collections import defaultdict
from contextlib import nullcontext
from heapq import nlargest
from operator import itemgetter

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import regex as re
from datasets import concatenate_datasets
from datasets.table import concat_tables
from datasets.utils.filelock import FileLock

from data_juicer.utils import cache_utils
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.fingerprint_utils import Hasher

from ..base_op import OPERATORS, Deduplicator


def _hash_document(text, lowercase, remove_pattern):
    if lowercase:
        text = text.lower()
    if remove_pattern:
        text = remove_pattern.sub("", text)
    return hashlib.md5(text.strip().encode("utf-8")).hexdigest()


class _RetryDocumentHashByRow(Exception):
    """Retry a failed batch through the operator's sample-level handler."""


def _hash_text_batch(texts, lowercase, remove_pattern, skip_op_error):
    try:
        return {HashKeys.hash: [_hash_document(text, lowercase, remove_pattern) for text in texts]}
    except Exception as error:
        if not skip_op_error:
            raise
        raise _RetryDocumentHashByRow from error


@OPERATORS.register_module("document_deduplicator")
class DocumentDeduplicator(Deduplicator):
    """Deduplicates samples at the document level using exact matching.

    This operator computes an MD5 hash for each sample's text. It can optionally convert the
    text to lowercase and ignore non-alphabet characters, including whitespaces, digits, and
    punctuation. The deduplication is based on the computed hash values, where samples with
    identical hashes are considered duplicates. The `compute_hash` method adds a 'hash' key
    to each sample, storing its MD5 hash. During processing, the first occurrence of each
    unique hash is kept, and subsequent duplicates are filtered out. If the `show_num`
    parameter is set, the operator also returns a specified number of duplicate pairs for
    inspection."""

    def __init__(self, lowercase: bool = False, ignore_non_character: bool = False, *args, **kwargs):
        """
        Initialization method.

        :param lowercase: Whether to convert sample text to lower case
        :param ignore_non_character: Whether to ignore non-alphabet
            characters, including whitespaces, digits, and punctuations
        :param args: extra args
        :param kwargs: extra args.
        """
        super().__init__(*args, **kwargs)
        self.lowercase = lowercase
        self.remove_non_character_regex = (
            re.compile(f"\s+|\d+|[{re.escape(string.punctuation)}]") if ignore_non_character else None  # noqa: W605
        )

    def compute_hash(self, sample):
        """
        Compute md5 hash values for the sample.

        :param sample: input sample
        :return: sample with md5 hash value.
        """
        # check if it's computed already
        if HashKeys.hash in sample:
            return sample

        sample[HashKeys.hash] = _hash_document(sample[self.text_key], self.lowercase, self.remove_non_character_regex)
        return sample

    def _map_hashes(self, dataset):
        from data_juicer.core.data import NestedDataset

        dataset_format = dataset.format
        if (
            type(self) is not DocumentDeduplicator
            or type(dataset) is not NestedDataset
            or self.is_batched_op()
            or self.use_cuda()
            or not self.batch_size
            or self.batch_size < 0
            or not len(dataset)
            or self.text_key not in dataset.column_names
            or "." in self.text_key
            or HashKeys.hash in dataset.column_names
            or dataset_format["type"] is not None
            or dataset_format["format_kwargs"]
            or set(dataset_format["columns"]) != set(dataset.column_names)
            or dataset_format["output_all_columns"]
            or (dataset._indices is not None and dataset.data.num_rows > 4 * len(dataset))
            or dataset.list_indexes()
            or cache_utils.CACHE_COMPRESS
        ):
            return super()._map_hashes(dataset)

        texts = dataset.data.column(self.text_key)
        if not (pa.types.is_string(texts.type) or pa.types.is_large_string(texts.type)):
            return super()._map_hashes(dataset)
        indices = dataset._indices.column(0) if dataset._indices is not None else None
        if texts.null_count and (indices is None or pc.any(pc.take(pc.is_null(texts), indices)).as_py()):
            return super()._map_hashes(dataset)

        projected = dataset.select_columns([self.text_key])
        physical_rows = None
        if indices is not None:
            # Hash the selected physical rows once in a stable order so shuffling
            # or repeating the same selection can reuse its hash shards.
            # Datasets' contiguous slicing uses signed Arrow table offsets.
            physical_rows = np.unique(indices.to_numpy().astype(np.int64, copy=False))
            backing = NestedDataset(projected.data, info=projected.info.copy(), split=projected.split)
            projected = backing if len(physical_rows) == len(backing) else backing.select(physical_rows)
        map_options = {
            "input_columns": [self.text_key],
            "remove_columns": [self.text_key],
            "batched": True,
            "batch_size": self.batch_size,
            "num_proc": self.runtime_np(),
            "fn_kwargs": {
                "lowercase": self.lowercase,
                "remove_pattern": self.remove_non_character_regex,
                "skip_op_error": self.skip_op_error,
            },
            "desc": self._name + "_compute_hash",
        }
        cache_lock = nullcontext()
        if projected.cache_files and cache_utils.is_caching_enabled():
            pattern = self.remove_non_character_regex
            # Hash the normalization settings rather than a serialized compiled regex.
            fingerprint = Hasher.hash(
                (
                    "document-deduplicator-projected-md5-v1",
                    projected._fingerprint,
                    self.lowercase,
                    (pattern.pattern, int(pattern.flags)) if pattern else None,
                    self.skip_op_error,
                )
            )
            map_options["new_fingerprint"] = fingerprint
            cache_path = projected._get_cache_file_path(fingerprint)
            # Check for existing shards and publish new ones under the same lock.
            cache_lock = FileLock(f"{cache_path}.lock")
        try:
            with cache_lock:
                hashes = projected.map(_hash_text_batch, **map_options)
        except _RetryDocumentHashByRow:
            return super()._map_hashes(dataset)
        info = dataset.info.copy()
        info.features.update(hashes.features)
        if physical_rows is not None:
            # Keep the original row view while attaching hashes to the backing
            # table. Repeated logical rows read the same physical hash.
            positions = np.full(dataset.data.num_rows, -1, dtype=np.int64)
            positions[physical_rows] = np.arange(len(physical_rows), dtype=np.int64)
            aligned = hashes.data.column(HashKeys.hash).take(pa.array(positions, mask=positions < 0))
            table = concat_tables([dataset.data, pa.table({HashKeys.hash: aligned})], axis=1)
            fingerprint = Hasher.hash((dataset._fingerprint, hashes._fingerprint, "indexed-document-md5"))
            result = NestedDataset(
                table, info=info, split=dataset.split, indices_table=dataset._indices, fingerprint=fingerprint
            )
        else:
            result = NestedDataset(concatenate_datasets([dataset, hashes], info=info, split=dataset.split, axis=1))
        if dataset._format_columns is not None:
            # Match Dataset.map's formatted column order after adding a column.
            result._format_columns = sorted(result.column_names)
        return result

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
        sample_hashes = dataset[HashKeys.hash][:]

        keep = []
        dup_pairs = {}
        if show_num > 0:
            counts = defaultdict(int)
            for idx, hash_value in enumerate(sample_hashes):
                count = counts[hash_value]
                if count == 0:
                    keep.append(idx)
                counts[hash_value] = count + 1

            # Counts retain first-seen order, which breaks ties at the trace limit.
            duplicates = (entry for entry in counts.items() if entry[1] > 1)
            selected = {value for value, _ in nlargest(show_num, duplicates, key=itemgetter(1))}
            dup_pairs = {value: [] for value in selected}
            for idx, hash_value in enumerate(sample_hashes):
                if not selected:
                    break
                if hash_value in selected:
                    pair = dup_pairs[hash_value]
                    pair.append(dataset[idx])
                    if len(pair) == 2:
                        selected.remove(hash_value)
        else:
            hashes = set()
            for idx, hash_value in enumerate(sample_hashes):
                if hash_value not in hashes:
                    hashes.add(hash_value)
                    keep.append(idx)
        return dataset.select(keep), dup_pairs
