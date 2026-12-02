import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow as pa
from datasets import (
    ClassLabel,
    Features,
    Value,
    disable_caching,
    enable_caching,
    is_caching_enabled,
)
from jsonargparse.typing import PositiveInt

from data_juicer.core.data import NestedDataset
from data_juicer.core.tracer.tracer import Tracer
from data_juicer.ops.base_op import Deduplicator
from data_juicer.ops.common.helper_func import split_on_whitespace
from data_juicer.ops.deduplicator.document_deduplicator import DocumentDeduplicator
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    _MINHASH_PERMUTATION_BLOCK_BYTES,
    MAX_HASH,
    MERSENNE_PRIME,
    DocumentMinhashDeduplicator,
    DocumentMinhashDeduplicatorWithUid,
    _has_cross_batch_repeats,
    _MinhashSignatureCache,
    sha1_hash32,
)
from data_juicer.ops.load import load_ops
from data_juicer.utils.constant import HashKeys
from data_juicer.utils.fingerprint_utils import generate_fingerprint
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def reference_minhash(op, text):
    """The previous set-based implementation, kept as the oracle."""
    if op.lowercase:
        text = text.lower()
    if op.ignore_pattern:
        text = op.ignore_pattern.sub("", text)

    window_size = op.window_size
    if op.tokenization == "character":
        tokens = {str.encode(text[i : i + window_size]) for i in range(len(text) - window_size + 1)}
    elif op.tokenization == "punctuation":
        parts = op.punctuation_pattern.split(text)
        tokens = {str.encode(" ".join(parts[i : i + window_size])) for i in range(len(parts) - window_size + 1)}
    elif op.tokenization == "space":
        parts = split_on_whitespace(text)
        tokens = {str.encode(" ".join(parts[i : i + window_size])) for i in range(len(parts) - window_size + 1)}
    else:
        raise NotImplementedError(op.tokenization)

    hv = np.fromiter((sha1_hash32(token) for token in tokens), dtype=np.uint64, count=len(tokens))
    if len(hv) == 0:
        hash_values = np.full(op.num_permutation, MAX_HASH, dtype=np.uint64)
    else:
        bytes_per_token = op.num_permutation * np.dtype(np.uint64).itemsize
        tokens_per_block = max(1, _MINHASH_PERMUTATION_BLOCK_BYTES // bytes_per_token)
        hash_values = None
        for start in range(0, len(hv), tokens_per_block):
            block = hv[start : start + tokens_per_block]
            phv = np.bitwise_and(
                (block[:, None] * op.perm_a + op.perm_b) % MERSENNE_PRIME,
                MAX_HASH,
            )
            block_min = phv.min(axis=0)
            if hash_values is None:
                hash_values = block_min
            else:
                np.minimum(hash_values, block_min, out=hash_values)
    return [bytes(hash_values[start:end].byteswap().data) for start, end in op.hash_ranges]


class DocumentMinhashStreamingShinglesTest(DataJuicerTestCaseBase):

    def _make_op(self, tokenization="space", **kwargs):
        return DocumentMinhashDeduplicator(
            tokenization=tokenization,
            num_permutations=16,
            num_bands=4,
            num_rows_per_band=4,
            **kwargs,
        )

    def _assert_matches_reference(self, op, texts):
        for text in texts:
            result = op.compute_hash({"text": text})
            self.assertEqual(
                result[HashKeys.minhash],
                reference_minhash(op, text),
                msg=f"mismatch for tokenization={op.tokenization!r}, text={text[:60]!r}",
            )

    def test_space_tokenization_matches_reference(self):
        rng = random.Random(20261115)
        vocab = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
        texts = [" ".join(rng.choice(vocab) for _ in range(rng.randint(0, 80))) for _ in range(40)]
        texts += ["", "alpha", "alpha alpha alpha alpha alpha", "alpha beta"]
        self._assert_matches_reference(self._make_op("space"), texts)

    def test_character_tokenization_matches_reference(self):
        texts = [
            "注意力机制是深度学习中的一个重要组成部分",
            "aaaaaaaaaaaaaaaaaaaa",
            "abcde",
            "abc",
            "",
        ]
        self._assert_matches_reference(self._make_op("character"), texts)

    def test_punctuation_tokenization_matches_reference(self):
        texts = [
            "Hello, world! This is a test.",
            "a,b,c,d,e,f,g",
            "one two three",
            "",
        ]
        self._assert_matches_reference(self._make_op("punctuation"), texts)

    def test_lowercase_and_ignore_pattern_match_reference(self):
        op = self._make_op("space", lowercase=True, ignore_pattern=r"<[^>]+>")
        self._assert_matches_reference(
            op,
            [
                "<b>Alpha</b> beta gamma delta epsilon zeta",
                "ALPHA BETA GAMMA DELTA",
                "<tag>only</tag>",
            ],
        )

    def test_duplicate_shingles_do_not_change_result(self):
        op = self._make_op("space")
        unique = op.compute_hash({"text": "alpha alpha alpha alpha alpha"})
        repeated = op.compute_hash({"text": "alpha " * 200})
        self.assertEqual(unique[HashKeys.minhash], repeated[HashKeys.minhash])

    def test_repeated_shingles_across_blocks_and_partial_tail(self):
        from unittest.mock import patch

        op = self._make_op("character", window_size=1)
        # Two full blocks share hashes. The short final block contributes a new hash.
        text = "aabb" + "abba" + "cc"
        block_bytes = 4 * op.num_permutation * np.dtype(np.uint64).itemsize
        target = DocumentMinhashDeduplicator.__module__ + "._MINHASH_PERMUTATION_BLOCK_BYTES"
        sizes = []
        original_fold = op._fold_minhash_block

        def record(block, minima):
            sizes.append(len(block))
            return original_fold(block, minima)

        with patch(target, block_bytes), patch.object(op, "_fold_minhash_block", side_effect=record):
            self._assert_matches_reference(op, [text])
        self.assertEqual(sizes, [4, 4, 2])

    def test_empty_text_uses_max_hash(self):
        op = self._make_op("space")
        result = op.compute_hash({"text": ""})
        expected = bytes(np.full(4, MAX_HASH, dtype=np.uint64).byteswap().data)
        self.assertEqual(result[HashKeys.minhash][0], expected)

    def test_existing_hash_is_not_recomputed(self):
        op = self._make_op("space")
        result = op.compute_hash({"text": "alpha beta gamma", HashKeys.minhash: ["sentinel"]})
        self.assertEqual(result[HashKeys.minhash], ["sentinel"])

    def test_batched_hashes_keep_rows_and_trace_in_input_order(self):
        texts = ["a cat sleeps here", "unrelated string", "a cat sleeps here", "a cat sleeps here", "猫睡着了"]
        dataset = NestedDataset.from_dict(
            {
                "text": texts,
                "id": [10, 4, 6, 2, 1],
                HashKeys.uid: [10, 4, 6, 2, 1],
                "meta": [{"labels": [index]} for index in range(len(texts))],
            }
        ).select([3, 1, 0, 4, 2])
        for cls in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid):
            with self.subTest(operator=cls.__name__), tempfile.TemporaryDirectory() as directory:
                op = cls(
                    tokenization="character",
                    window_size=4,
                    num_permutations=4,
                    num_bands=4,
                    num_rows_per_band=1,
                    auto_op_parallelism=False,
                    batch_size=3,
                )
                expected_hashes = [reference_minhash(op, row["text"]) for row in dataset]
                scored = []
                original_minhash = cls._text_minhash

                def record_signature(operator, text):
                    scored.append(text)
                    return original_minhash(operator, text)

                with patch.object(cls, "_text_minhash", record_signature):
                    hashes = op.run(dataset, reduce=False)
                self.assertEqual(list(hashes[HashKeys.minhash]), expected_hashes)
                self.assertEqual(hashes.remove_columns(HashKeys.minhash).to_list(), dataset.to_list())
                self.assertEqual(len(scored), 4)

                trace_name = f"duplicate-{op._name}.jsonl"
                baseline = Tracer(Path(directory) / "baseline", show_num=100)
                with patch.object(cls, "_map_hashes", Deduplicator._map_hashes):
                    expected = op.run(dataset, tracer=baseline)
                candidate = Tracer(Path(directory) / "candidate", show_num=100)
                actual = op.run(dataset, tracer=candidate)
                self.assertEqual(actual.to_list(), expected.to_list())
                self.assertEqual(
                    (Path(candidate.work_dir) / trace_name).read_bytes(),
                    (Path(baseline.work_dir) / trace_name).read_bytes(),
                )

    def test_batched_hashes_preserve_single_row_error_handling(self):
        dataset = NestedDataset.from_dict({"text": ["alpha beta gamma", None, "third sample"], "id": [0, 1, 2]})
        op = DocumentMinhashDeduplicator(
            num_permutations=4, num_bands=4, num_rows_per_band=1, auto_op_parallelism=False, batch_size=3
        )
        with self.assertRaises(AttributeError):
            op.run(dataset, reduce=False)

        op = DocumentMinhashDeduplicator(
            num_permutations=4,
            num_bands=4,
            num_rows_per_band=1,
            auto_op_parallelism=False,
            batch_size=3,
            skip_op_error=True,
        )
        with patch.object(DocumentMinhashDeduplicator, "_map_hashes", Deduplicator._map_hashes):
            expected = op.run(dataset, reduce=False)
        actual = op.run(dataset, reduce=False)
        self.assertEqual(actual.to_list(), expected.to_list())

    def test_cross_batch_cache_reuses_signatures_in_hash_mapping(self):
        texts = [f"第 {index} 个不同文本" for index in range(32)]
        dataset = NestedDataset.from_dict({"text": texts * 512})
        op = self._make_op("character", auto_op_parallelism=False, batch_size=128)
        expected = [reference_minhash(op, text) for text in texts]
        hashed = []
        original_minhash = DocumentMinhashDeduplicator._text_minhash

        def record_signature(operator, text):
            hashed.append(text)
            return original_minhash(operator, text)

        with (
            patch.object(op, "runtime_np", return_value=None),
            patch.object(DocumentMinhashDeduplicator, "_text_minhash", record_signature),
        ):
            result = op.run(dataset, reduce=False)
        self.assertEqual(hashed, texts)
        self.assertEqual(list(result[HashKeys.minhash]), expected * 512)

    def test_cross_batch_sampling_distinguishes_batch_and_shard_boundaries(self):
        texts = [str(index) for index in range(16384)]
        self.assertFalse(_has_cross_batch_repeats(pa.array(texts), 128, 2))
        adjacent = [text for text in texts[:128] for _ in range(128)]
        self.assertFalse(_has_cross_batch_repeats(pa.array(adjacent), 128, 2))
        separated = pa.array(texts * 2)
        self.assertTrue(_has_cross_batch_repeats(separated, 128, 1))
        self.assertFalse(_has_cross_batch_repeats(separated, 128, 2))
        logical_order = pa.array(list(range(len(texts) - 1, -1, -1)) * 2)
        self.assertTrue(_has_cross_batch_repeats(pa.array(texts), 128, 1, logical_order))
        self.assertFalse(_has_cross_batch_repeats(pa.array(texts), 128, 2, logical_order))
        chunked = pa.chunked_array([texts[:8192]] * 8 + [[None]], type=pa.large_string())
        self.assertTrue(_has_cross_batch_repeats(chunked, 128, 3))
        module = DocumentMinhashDeduplicator.__module__
        with patch(module + "._MINHASH_CACHE_SAMPLE_BYTES", 1):
            self.assertFalse(_has_cross_batch_repeats(chunked, 128, 3))

    def test_sample_budget_checked_before_materializing_a_string_scalar(self):
        class TrackingColumn:
            def __init__(self, array):
                self.array = array
                self.type = array.type
                self.scalar_reads = []

            def __len__(self):
                return len(self.array)

            def slice(self, offset, length):
                return self.array.slice(offset, length)

            def __getitem__(self, index):
                self.scalar_reads.append(index)
                return self.array[index]

        module = DocumentMinhashDeduplicator.__module__
        for dtype in (pa.string(), pa.large_string()):
            # Logical position zero indexes past a physical slice offset.
            array = pa.chunked_array([pa.array(["prefix", None, "é", "abc"], type=dtype).slice(1)])
            column = TrackingColumn(array)
            indices = pa.array([0, 1, 2] + [2] * 16381)
            with (
                patch(module + "._MINHASH_CACHE_SAMPLE_BYTES", 2),
                patch.object(random.Random, "sample", return_value=[0, 1, 2]),
            ):
                self.assertFalse(_has_cross_batch_repeats(column, 128, 1, indices))
            self.assertIn(1, column.scalar_reads)
            self.assertNotIn(2, column.scalar_reads)

    def test_signature_cache_keeps_admitted_entries_when_full(self):
        signature = b"abcdef"
        entry_size = sys.getsizeof("a") + sys.getsizeof(b"abcdef") + 192
        cache = _MinhashSignatureCache(2 * entry_size, 6)
        cache.add("a", signature)
        cache.add("b", signature)
        cache.add("c", signature)
        self.assertIsNone(cache.get("c"))
        self.assertEqual(cache.get("a"), signature)
        self.assertEqual(cache.get("b"), signature)
        self.assertLessEqual(cache.retained_bytes, cache.budget)

    def test_arrow_batches_keep_original_features_and_binary_band_lists(self):
        texts = ["α 中文", "α 中文", "", "a larger sample", "α 中文"]
        features = Features(
            {
                "text": Value("string"),
                "label": ClassLabel(names=["plain", "math"]),
                "meta": {"tags": [Value("string")]},
            }
        )
        source = NestedDataset.from_dict(
            {"text": texts, "label": [0, 1, 0, 1, 0], "meta": [{"tags": ["x"]}, None, {"tags": []}, None, None]},
            features=features,
            split="train",
        )
        op = self._make_op(auto_op_parallelism=False, batch_size=2)
        mapped = op.run(source, reduce=False)
        self.assertEqual(mapped.format["type"], source.format["type"])
        self.assertEqual(mapped.split, source.split)
        self.assertEqual(mapped.remove_columns(HashKeys.minhash).features, features)
        self.assertEqual(mapped.remove_columns(HashKeys.minhash).to_list(), source.to_list())
        self.assertEqual(mapped.data.column(HashKeys.minhash).type, pa.list_(pa.binary()))
        self.assertEqual(list(mapped[HashKeys.minhash]), [reference_minhash(op, text) for text in texts])

    def test_arrow_batches_follow_indexed_row_order(self):
        source = NestedDataset.from_dict({"text": ["one", "two", "three", "four"], "id": [0, 1, 2, 3]})
        indexed = source.select([2, 0, 2, 3])
        for operator in (DocumentMinhashDeduplicator, DocumentMinhashDeduplicatorWithUid):
            with self.subTest(operator=operator.__name__):
                op = operator(
                    window_size=2,
                    num_permutations=4,
                    num_bands=4,
                    num_rows_per_band=1,
                    batch_size=2,
                    auto_op_parallelism=False,
                )
                with (
                    patch.object(op, "runtime_np", return_value=None),
                    patch(DocumentMinhashDeduplicator.__module__ + "._hash_minhash_batch", side_effect=AssertionError),
                ):
                    mapped = op.run(indexed, reduce=False)
                self.assertEqual(mapped.format["type"], indexed.format["type"])
                self.assertEqual(mapped.remove_columns(HashKeys.minhash).to_list(), indexed.to_list())
                self.assertEqual(
                    list(mapped[HashKeys.minhash]), [reference_minhash(op, text) for text in indexed["text"]]
                )

    def test_dotted_text_keys_keep_literal_and_nested_lookup(self):
        dataset = NestedDataset.from_dict({"meta.text": ["literal value"], "meta": [{"text": "nested value"}]})
        op = DocumentMinhashDeduplicator(
            text_key="meta.text",
            window_size=2,
            num_permutations=4,
            num_bands=4,
            num_rows_per_band=1,
            auto_op_parallelism=False,
        )
        for source, text in ((dataset, "literal value"), (dataset.remove_columns("meta.text"), "nested value")):
            self.assertEqual(list(op.run(source, reduce=False)[HashKeys.minhash]), [reference_minhash(op, text)])

    def test_hash_cache_reuses_signatures_across_jobs_and_after_clustering(self):
        if not is_caching_enabled():
            enable_caching()
            self.addCleanup(disable_caching)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input"
            NestedDataset.from_dict({"text": ["one two three", "one two three", "four five six"]}).save_to_disk(source)
            dataset = NestedDataset.load_from_disk(source)
            settings = dict(
                window_size=2,
                num_permutations=4,
                num_bands=4,
                num_rows_per_band=1,
                auto_op_parallelism=False,
                batch_size=2,
            )

            def configured_operator(work_dir):
                return load_ops([{"document_minhash_deduplicator": {**settings, "work_dir": str(root / work_dir)}}])[0]

            settings["num_proc"] = PositiveInt(1)
            first = configured_operator("first")
            settings["num_proc"] = PositiveInt(2)
            second = configured_operator("second")
            self.assertEqual(first.runtime_np(), 1)
            self.assertEqual(second.runtime_np(), 2)
            self.assertIsInstance(first.runtime_np(), PositiveInt)
            legacy_key = generate_fingerprint(
                dataset, first._text_minhash, batched=True, batch_size=2, num_proc=first.runtime_np()
            )
            original = first.run(dataset, reduce=False)
            self.assertEqual(original.cache_files, [{"filename": dataset._get_cache_file_path(legacy_key)}])
            first.process(original)
            with patch.object(DocumentMinhashDeduplicator, "_fold_minhash_block", side_effect=AssertionError):
                for operator in (first, second):
                    repeated = operator.run(dataset, reduce=False)
                    self.assertEqual(repeated.cache_files, original.cache_files)
                    self.assertEqual(repeated.to_list(), original.to_list())

            settings["window_size"] = 3
            modified = configured_operator("second")
            changed = modified.run(dataset, reduce=False)
            self.assertNotEqual(changed.cache_files, original.cache_files)
            self.assertNotEqual(list(changed[HashKeys.minhash]), list(original[HashKeys.minhash]))

    def test_disk_backed_hash_mapping_stores_only_signatures(self):
        if not is_caching_enabled():
            enable_caching()
            self.addCleanup(disable_caching)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset"
            features = Features(
                {"text": Value("string"), "label": ClassLabel(names=["plain", "math"]), "payload": Value("string")}
            )
            NestedDataset.from_dict(
                {
                    "text": ["one two three", "one two three", "four five six"],
                    "label": [0, 1, 0],
                    "payload": ["α" * 4096, "β" * 4096, "中" * 4096],
                },
                features=features,
                split="train",
            ).save_to_disk(source)
            dataset = NestedDataset.load_from_disk(source)
            op = self._make_op(auto_op_parallelism=False)
            mapped = op.run(dataset, reduce=False)
            self.assertEqual(mapped.split, dataset.split)
            self.assertEqual(mapped.features["label"], features["label"])
            self.assertEqual(mapped.remove_columns(HashKeys.minhash).to_list(), dataset.to_list())
            self.assertEqual(list(mapped[HashKeys.minhash]), [reference_minhash(op, row["text"]) for row in dataset])

            original_paths = {cache["filename"] for cache in dataset.cache_files}
            mapped_paths = {cache["filename"] for cache in mapped.cache_files}
            self.assertTrue(original_paths <= mapped_paths)
            extra_paths = mapped_paths - original_paths
            self.assertEqual(len(extra_paths), 1)
            with pa.memory_map(extra_paths.pop(), "r") as stream:
                self.assertEqual(pa.ipc.open_stream(stream).schema.names, [HashKeys.minhash])

    def test_projection_reuses_signatures_after_exact_duplicate_representative_changes(self):
        if not is_caching_enabled():
            enable_caching()
            self.addCleanup(disable_caching)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset"
            texts = ["apple orchard morning", "apple orchard morning", "APPLE ORCHARD MORNING", "pear museum guide"]
            exact = DocumentDeduplicator(lowercase=True)
            NestedDataset.from_dict(
                {
                    "text": texts,
                    HashKeys.hash: [exact.compute_hash({"text": text})[HashKeys.hash] for text in texts],
                    "payload": ["α" * 4096] * len(texts),
                    "position": range(len(texts)),
                },
            ).save_to_disk(source)
            backing = NestedDataset.load_from_disk(source)
            op = self._make_op("character", lowercase=False, auto_op_parallelism=False, batch_size=2)

            def check(indices):
                view = backing.select(indices)
                mapped = op.run(view, reduce=False)
                self.assertEqual(mapped.remove_columns(HashKeys.minhash).to_list(), view.to_list())
                self.assertEqual(
                    list(mapped[HashKeys.minhash]),
                    [reference_minhash(op, text) for text in view["text"]],
                )
                return {path: path.stat().st_mtime_ns for path in source.glob("cache-*.arrow")}

            original = check([0, 3])
            self.assertEqual(len(original), 1)
            self.assertEqual(check([3, 1, 1]), original)
            # The exact hash normalizes case, while this MinHash configuration
            # distinguishes it and must compute a different signature.
            self.assertEqual(len(check([3, 2])), 2)

    def test_indexed_projection_keeps_payload_buffers_and_reuses_cache(self):
        if not is_caching_enabled():
            enable_caching()
            self.addCleanup(disable_caching)
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dataset"
            NestedDataset.from_dict(
                {
                    "text": ["apple pie", "two pears", "red plum", "green fig"],
                    "payload": ["α" * 4096] * 4,
                },
                split="train",
            ).save_to_disk(source)
            backing = NestedDataset.load_from_disk(source).with_format(None, columns=["payload", "text"])
            dataset = backing.select([3, 0, 3])
            op = self._make_op(auto_op_parallelism=False, batch_size=2)
            existing = set(source.glob("cache-*.arrow"))
            mapped = op.run(dataset, reduce=False)
            self.assertEqual(mapped._indices.column(0).to_pylist(), [3, 0, 3])
            self.assertEqual(mapped.split, dataset.split)
            self.assertEqual(mapped.format["columns"], sorted(mapped.column_names))
            self.assertEqual(mapped.remove_columns(HashKeys.minhash).to_list(), dataset.to_list())
            self.assertEqual(
                list(mapped[HashKeys.minhash]),
                [reference_minhash(op, text) for text in dataset["text"]],
            )
            self.assertEqual(
                mapped.data.column("payload").chunk(0).buffers()[2].address,
                dataset.data.column("payload").chunk(0).buffers()[2].address,
            )

            cache = set(source.glob("cache-*.arrow")) - existing
            self.assertEqual(len(cache), 1)
            path = next(iter(cache))
            modified = path.stat().st_mtime_ns
            with pa.memory_map(str(path), "r") as stream:
                self.assertEqual(pa.ipc.open_stream(stream).schema.names, [HashKeys.minhash])
            self.assertEqual(op.run(dataset, reduce=False).to_list(), mapped.to_list())
            reordered = backing.select([0, 3, 0, 3])
            reordered_result = op.run(reordered, reduce=False)
            self.assertEqual(
                reordered_result.remove_columns(HashKeys.minhash).to_list(),
                reordered.to_list(),
            )
            self.assertEqual(
                list(reordered_result[HashKeys.minhash]),
                [reference_minhash(op, text) for text in reordered["text"]],
            )
            self.assertEqual(set(source.glob("cache-*.arrow")) - existing, cache)
            self.assertEqual(path.stat().st_mtime_ns, modified)

            different = backing.select([2, 0, 2])
            different_result = op.run(different, reduce=False)
            self.assertEqual(
                list(different_result[HashKeys.minhash]),
                [reference_minhash(op, text) for text in different["text"]],
            )
            self.assertEqual(len(set(source.glob("cache-*.arrow")) - existing), 2)

            contiguous = backing.select([3, 2, 3])
            contiguous_result = op.run(contiguous, reduce=False)
            self.assertEqual(
                list(contiguous_result[HashKeys.minhash]),
                [reference_minhash(op, text) for text in contiguous["text"]],
            )
            self.assertEqual(len(set(source.glob("cache-*.arrow")) - existing), 3)

    def test_invalid_tokenization_raises(self):
        op = self._make_op("space")
        op.tokenization = "unknown"
        with self.assertRaises(NotImplementedError):
            op.compute_hash({"text": "alpha beta gamma"})


if __name__ == "__main__":
    unittest.main()
