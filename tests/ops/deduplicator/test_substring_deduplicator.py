import json
import os
import random
import re
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import yaml
from datasets import Dataset, Features, Value

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.core.tracer import Tracer
from data_juicer.ops.deduplicator import SubstringDeduplicator
from data_juicer.ops.deduplicator import _substring_span_index as kernel
from data_juicer.ops.deduplicator import substring_deduplicator as operator_module
from data_juicer.ops.deduplicator.substring_deduplicator import (
    _TEMP_DOC_LEN_COL,
    OP_NAME,
)
from data_juicer.ops.load import load_ops
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

AUDIT = "substring_dedup_audit"


def _naive_hash(window):
    mask = (1 << 64) - 1
    value = sum((ord(ch) + 1) * 0xD1B54A32D192ED03**i for i, ch in enumerate(window)) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    return value ^ (value >> 31)


def _oracle(texts, k, separator):
    """Search earlier strings directly and paint character masks, independently of the index."""
    result = []
    for doc, text in enumerate(texts):
        by_owner = {}
        marked = bytearray(len(text))
        for start in range(len(text) - k + 1):
            window = text[start : start + k]
            for owner in range(doc):
                if window in texts[owner]:
                    if owner not in by_owner:
                        by_owner[owner] = bytearray(len(text))
                    by_owner[owner][start : start + k] = marked[start : start + k] = b"x" * k
                    break
        spans = [list(m.span()) for m in re.finditer(b"x+", marked)]
        attributed = sorted(
            (m.start(), m.end(), owner) for owner, mask in by_owner.items() for m in re.finditer(b"x+", mask)
        )
        count = marked.count(b"x")
        audit = {
            "duplicate_spans": spans,
            "duplicate_char_count": count,
            "duplicate_ratio": count / len(text) if text else 0.0,
            "source_doc_indices": sorted(by_owner),
            "source_references": [{"source_doc_idx": o, "start": s, "end": e} for s, e, o in attributed],
        }
        for start, end in reversed(spans):
            text = text[:start] + separator + text[end:]
        result.append((audit, text))
    return result


def _index(texts, k, budget, partitions, mask=None, temp_dir=None):
    reader = SimpleNamespace(get_text=texts.__getitem__)
    return kernel.ExternalSpanIndex(reader, len(texts), k, budget, partitions, temp_dir, _fingerprint_mask=mask)


def _evaluate(index, texts, separator):
    result = []
    for doc, refs in index.iter_doc_spans(len(texts)):
        record = kernel.build_audit_record(len(texts[doc]), refs)
        output = kernel.rewrite_text_from_spans(texts[doc], record["duplicate_spans"], separator)
        result.append((record, output))
    return result


def _random_corpus(rng, case):
    k = rng.randrange(1, 13)

    def string(size):
        return "".join(rng.choices("abCD中文日本語かな🧡😀 \t\n\r!?。", k=size))

    template = string(k) + "\r\n" + string(k)
    if case % 20 == 0:
        return [template * 3], k
    texts = ["", string(k - 1), string(k), string(k + 1)]
    if case % 3 == 0:
        texts.extend([template[: 1 + k], template[2:], template, template * 2])
    else:
        texts.extend([template * 2, string(5) + template + string(3)])
    texts.append(texts[2] + texts[3] + texts[2])
    for _ in range(rng.randrange(1, 6)):
        texts.append(string(rng.randrange(10, 53)) + rng.choice(texts)[:k])
    rng.shuffle(texts)
    return texts, k


class SubstringDeduplicatorTest(DataJuicerTestCaseBase):
    def test_rolling_fingerprints(self):
        for text in ["", "abc\nxyz", "中文\r\nかな🧡", "\ud800A\udfff", "a🧡\n三" * 40]:
            for k in {1, 2, 7, 13, max(1, len(text)), len(text) + 1}:
                with self.subTest(text=text, k=k):
                    expected = [_naive_hash(text[i : i + k]) for i in range(len(text) - k + 1)]
                    actual = kernel.compute_rolling_fingerprints(text, k, chunk_size=5)
                    self.assertEqual(actual.dtype, np.uint64)
                    self.assertEqual(actual.tolist(), expected)
                    masked = kernel.compute_rolling_fingerprints(text, k, fingerprint_mask=3)
                    self.assertEqual(masked.tolist(), [v & 3 for v in expected])

    def test_record_bounds_and_partition_edges(self):
        self.assertEqual(kernel.RECORD_DTYPE.itemsize, 16)
        self.assertEqual(kernel.INTERVAL_DTYPE.itemsize, 16)
        fps = np.array([0, 1 << 32, 1 << 63, (1 << 64) - 1], dtype=np.uint64)
        for partitions in range(1, 257):
            buckets = kernel.range_partition_ids(fps, partitions)
            self.assertEqual(buckets.tolist(), [((int(fp) >> 32) * partitions) >> 32 for fp in fps])
        with self.assertRaises(ValueError):
            kernel.ExternalSpanIndex(None, 2**32 + 1, 1, 1024, 1)

        class TooLong(str):
            def __len__(self):
                return 2**32

        with self.assertRaises(ValueError):
            kernel.compute_rolling_fingerprints(TooLong(), 1)
        with self.assertRaises(ValueError):
            _evaluate(_index([TooLong(), "a"], 1, 1024, 1), [TooLong(), "a"], "")

    def test_interval_compaction(self):
        records = np.array(
            [(1, 8, 11, 0), (2, 4, 6, 0), (2, 4, 6, 1), (1, 2, 4, 0), (1, 0, 8, 0), (2, 8, 9, 1)],
            dtype=kernel.INTERVAL_DTYPE,
        )
        self.assertEqual(
            kernel.compact_attributed_intervals(records).tolist(),
            [(1, 0, 11, 0), (2, 4, 6, 0), (2, 4, 6, 1), (2, 8, 9, 1)],
        )

    def test_1000_multilingual_corpora_against_oracle(self):
        rng = random.Random(314159)
        configs = [(65536, None), (1024, None), (1024, 3), (1024, 0)]
        spills = [0] * len(configs)
        collisions = [0] * len(configs)
        for case in range(1000):
            texts, k = _random_corpus(rng, case)
            separator = rng.choice(["", " ", "\n", "<DUP>"])
            expected = _oracle(texts, k, separator)
            for i, (budget, mask) in enumerate(configs):
                with self.subTest(case=case, k=k, budget=budget, mask=mask):
                    index = _index(texts, k, budget, 4, mask)
                    self.assertEqual(_evaluate(index, texts, separator), expected)
                    spills[i] += index.spilled
                    collisions[i] += index.collision_spills
        self.assertEqual(spills[0], 0)
        self.assertGreater(min(spills[1:]), 0)
        self.assertGreater(min(collisions[2:]), 0)

    def test_repeated_secondary_collision_and_hot_key(self):
        # Every secondary key also collides, forcing several rounds of exact verification.
        texts = ["".join(chr(i) for i in range(300, 500))] * 3
        index = _index(texts, 5, 1024, 4, 0)
        with patch.object(kernel, "secondary_substring_hash", return_value=0):
            self.assertEqual(_evaluate(index, texts, "@"), _oracle(texts, 5, "@"))
        self.assertGreater(index.collision_spills, 2)

    def test_in_memory_collision_overflow_never_touches_disk(self):
        # Each distinct window alone exceeds the owner table budget.
        text = "".join(chr(i) for i in range(300, 1400))
        texts = [text, text]
        index = _index(texts, 1080, 1024, 4, 0)
        with patch.object(kernel.tempfile, "mkdtemp", side_effect=AssertionError("unexpected spill")):
            self.assertEqual(_evaluate(index, texts, "X"), _oracle(texts, 1080, "X"))
        self.assertFalse(index.spilled)
        self.assertEqual(index.peak_scratch_bytes, 0)

    def test_hot_template_multiple_runs_and_interval_spill(self):
        texts = [chr(300 + i) + "shared\npassage" + chr(1000 + i) for i in range(600)]
        index = _index(texts, 5, 1024, 1)
        # Exercise multiple levels of both posting and interval merges.
        with patch.object(kernel, "_FAN_IN", 3):
            self.assertEqual(_evaluate(index, texts, "-"), _oracle(texts, 5, "-"))
        self.assertTrue(index.spilled)
        self.assertGreater(index.oversized_partitions, 0)
        self.assertGreater(index._interval_runs, 3)
        self.assertGreaterEqual(index.peak_scratch_bytes, 2 * index.total_postings * 16)
        self.assertEqual(index.current_scratch_bytes, 0)

    def test_exact_posting_limit_and_repeated_key_across_read_buffers(self):
        for length in (32, 33, 260):
            texts = ["x" * length] * 2
            index = _index(texts, 1, 1024, 1)
            self.assertEqual(_evaluate(index, texts, ""), _oracle(texts, 1, ""))
            self.assertEqual(index.spilled, length > 32)
            self.assertEqual(index.total_postings, 2 * length)
            self.assertEqual(index.peak_scratch_bytes, 64 * length if length > 32 else 0)

    def test_single_document_key_across_runs(self):
        texts = ["A" * 800, "B" * 100, "AB"]
        index = _index(texts, 3, 1024, 1)
        self.assertEqual(_evaluate(index, texts, "*"), _oracle(texts, 3, "*"))
        self.assertTrue(index.oversized_partitions)

    def test_projected_reader_byte_budget(self):
        dataset = Dataset.from_dict({"text": ["abc", "def", "x" * 200]})
        reader = operator_module._TextReader(dataset, "text", 1024)
        reader.limit = 100
        for i in (0, 1, 1, 0, 2):
            self.assertEqual(reader.get_text(i), dataset[i]["text"])
            self.assertLessEqual(reader.size, reader.limit)
        self.assertEqual(list(reader.cache), [0])

    def test_overlapping_and_adjacent_sources(self):
        texts = ["abcabc", "cde", "fgh", "abcdefgh", "abcfgh", "abcabc", "中文", "中 文"]
        expected = _oracle(texts, 3, "")
        result = SubstringDeduplicator(min_length=3, num_proc=1).run(NestedDataset.from_dict({"text": texts}))
        self.assertEqual(list(result["text"]), texts)
        self.assertEqual(list(result[AUDIT]), [audit for audit, _ in expected])
        self.assertEqual(result[3][AUDIT]["duplicate_spans"], [[0, 8]])
        self.assertEqual(len(result[3][AUDIT]["source_references"]), 3)

    def test_rewrite_with_and_without_audit(self):
        texts = ["abc\ndef", "xabc\ndef🌟abc\ndef", "abc\ndef", ""]
        ds = NestedDataset.from_dict({"text": texts})
        for separator in ("", " ", "\n", "<DUP>"):
            expected = _oracle(texts, 4, separator)
            for field in ("report", None):
                with self.subTest(separator=separator, field=field):
                    op = SubstringDeduplicator(
                        min_length=4, action="rewrite", replacement_separator=separator, audit_field=field, num_proc=1
                    )
                    result = op.run(ds)
                    self.assertEqual(list(result["text"]), [text for _, text in expected])
                    self.assertEqual(result.column_names, ["text", field] if field else ["text"])
                    if field:
                        self.assertEqual(list(result[field]), [audit for audit, _ in expected])

    def test_ids_views_extra_columns_and_both_paths(self):
        for ids in (["a", "b", "c"], [45, 2, 89]):
            ds = Dataset.from_dict({"body": ["xyzabc", "abc", "xyz"], "meta_col": ids, "int_col": [1, 2, 3]}).select(
                [2, 1, 0]
            )
            op = SubstringDeduplicator(
                text_key="body", source_id_key="meta_col", min_length=3, action="rewrite", num_proc=1
            )
            direct, pairs = op.process(ds, show_num=2)
            hashed = ds.map(op.compute_hash)
            self.assertEqual(list(hashed[_TEMP_DOC_LEN_COL]), [3, 3, 6])
            manual, _ = op.process(hashed)
            self.assertEqual(direct.to_list(), manual.to_list())
            self.assertEqual(op.run(ds).to_list(), manual.to_list())
            self.assertNotIn(_TEMP_DOC_LEN_COL, manual.column_names)
            self.assertEqual(list(manual["int_col"]), [3, 2, 1])
            self.assertEqual(list(manual["meta_col"]), ids[::-1])
            self.assertEqual(manual[2]["body"], "")
            self.assertEqual(manual[2][AUDIT]["source_doc_ids"], [ids[2], ids[1]])
            self.assertEqual(pairs, {"0->2": ["xyz", "xyzabc"]})

    def test_schema_on_empty_single_and_multiple_rows(self):
        integer = pa.int64()
        expected = pa.struct(
            [
                ("duplicate_spans", pa.list_(pa.list_(integer))),
                ("duplicate_char_count", integer),
                ("duplicate_ratio", pa.float64()),
                ("source_doc_indices", pa.list_(integer)),
                (
                    "source_references",
                    pa.list_(pa.struct([("source_doc_idx", integer), ("start", integer), ("end", integer)])),
                ),
                ("source_doc_ids", pa.list_(integer)),
            ]
        )
        for texts in ([], ["abc"], ["abc", "abc"]):
            features = Features({"text": Value("string"), "id": Value("int64"), _TEMP_DOC_LEN_COL: Value("int64")})
            ds = NestedDataset.from_dict(
                {"text": texts, "id": list(range(len(texts))), _TEMP_DOC_LEN_COL: [3] * len(texts)}, features=features
            )
            for action in ("audit", "rewrite"):
                op = SubstringDeduplicator(source_id_key="id", min_length=3, action=action, num_proc=1)
                result, pairs = op.process(ds)
                self.assertEqual(result.data.column(AUDIT).type, expected)
                self.assertNotIn(_TEMP_DOC_LEN_COL, result.column_names)
                self.assertEqual(result.to_list(), op.run(ds).to_list())
                self.assertEqual(pairs, {})
                if texts:
                    self.assertEqual(result[0][AUDIT], {**_oracle(["abc"], 3, "")[0][0], "source_doc_ids": []})

    def test_trace_original_pairs(self):
        ds = NestedDataset.from_dict({"text": ["abc", "abc中", "abc😀", "abc!"]})
        with tempfile.TemporaryDirectory() as directory:
            tracer = Tracer(directory, show_num=2)
            op = SubstringDeduplicator(min_length=3, action="rewrite", num_proc=1)
            op.run(ds, tracer=tracer)
            path = Path(tracer.work_dir) / f"duplicate-{OP_NAME}.jsonl"
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, [{"dup1": "abc", "dup2": "abc中"}, {"dup1": "abc", "dup2": "abc😀"}])

    def test_yaml_recipe(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source.jsonl"
            source.write_text('{"text":"abcd"}\n{"text":"abcd!"}\n', encoding="utf-8")
            config = root / "recipe.yaml"
            config.write_text(
                yaml.safe_dump(
                    {
                        "dataset_path": str(source),
                        "export_path": str(root / "output.jsonl"),
                        "work_dir": directory,
                        "np": 1,
                        "process": [{OP_NAME: {"min_length": 4, "action": "rewrite", "replacement_separator": "*"}}],
                    }
                ),
                encoding="utf-8",
            )
            cfg = init_configs(["--config", str(config)], load_configs_only=True)
            ds = NestedDataset.from_list([json.loads(line) for line in source.read_text().splitlines()])
            result = ds.process(load_ops(cfg.process), open_monitor=False)
        self.assertEqual(list(result["text"]), ["abcd", "*!"])
        self.assertEqual(result[1][AUDIT]["duplicate_spans"], [[0, 4]])

    def test_invalid_parameters(self):
        invalid = {
            "min_length": [0, -1, True, 1.5],
            "action": ["drop", None],
            "audit_field": [None, "", "text", 10],
            "source_id_key": ["", 10, AUDIT],
            "replacement_separator": [123],
            "max_memory_bytes": [100, False, 1024.0],
            "num_spill_partitions": [0, 300, True, 2.5],
            "temp_dir": ["", 42, b"path"],
        }
        for name, values in invalid.items():
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    SubstringDeduplicator(**{name: value})
        with self.assertRaises(ValueError):
            SubstringDeduplicator(action="rewrite", audit_field="")

    def test_invalid_data_and_ray(self):
        op = SubstringDeduplicator(num_proc=1)
        for row in ({"text": None}, {"text": 123}, {"absent": "x"}):
            with self.assertRaises(ValueError):
                op.compute_hash(row)
            with self.assertRaises(ValueError):
                op.process(NestedDataset.from_list([row]))
            with self.assertRaises(ValueError):
                op.run(NestedDataset.from_list([row]))
        for ids in ([1, None], [True, False], [0.5, 1.5], [None, None], [["x"], ["y"]]):
            with self.assertRaises(ValueError):
                SubstringDeduplicator(source_id_key="id").process(Dataset.from_dict({"text": ["a", "b"], "id": ids}))
        with self.assertRaises(ValueError):
            SubstringDeduplicator(source_id_key="id").process(Dataset.from_dict({"text": []}))
        ray = type("RayDataset", (), {"__len__": lambda self: 0, "select_columns": None})()
        for method in (op.process, op.run):
            for dataset in (ray, object()):
                with self.assertRaisesRegex(NotImplementedError, "RaySubstringDeduplicator"):
                    method(dataset)

    def test_cleanup_during_spill_verification_and_output(self):
        ds = NestedDataset.from_dict({"text": ["abc" * 100] * 4})
        with tempfile.TemporaryDirectory() as directory:
            op = SubstringDeduplicator(
                min_length=3, temp_dir=Path(directory), max_memory_bytes=1024, num_spill_partitions=1
            )

            def fail(*args, **kwargs):
                self.assertTrue(any(p.stat().st_size for p in Path(directory).rglob("*.bin")))
                raise RuntimeError("interrupted")

            scatter = kernel.ExternalSpanIndex._scatter

            def fail_after_write(index, records, paths):
                scatter(index, records, paths)
                fail()

            for method, failure in (("_scatter", fail_after_write), ("_verify_group", fail)):
                with self.subTest(method=method), patch.object(kernel.ExternalSpanIndex, method, failure):
                    with self.assertRaisesRegex(RuntimeError, "interrupted"):
                        op.process(ds)
                    self.assertTrue(op._last_index_stats["spilled"])
                    self.assertEqual(os.listdir(directory), [])

            with patch.object(operator_module, "build_audit_record", side_effect=RuntimeError("output failed")):
                with self.assertRaisesRegex(RuntimeError, "output failed"):
                    op.process(ds)
            self.assertTrue(op._last_index_stats["spilled"])
            self.assertEqual(os.listdir(directory), [])
