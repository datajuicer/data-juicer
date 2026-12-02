import gzip
import json
import os
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, local
from unittest.mock import patch

import numpy as np
import pyarrow as pa
from datasets import Features, Json, Value
from filelock import Timeout

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.core.tracer import Tracer
from data_juicer.ops.base_op import Filter
from data_juicer.ops.filter.benchmark_contamination_filter import (
    BenchmarkContaminationFilter,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

BENCH_EN = (
    "Natalia sold clips to 48 of her friends in April, and then she "
    "sold half as many clips in May. How many clips did Natalia sell "
    "altogether in April and May? The answer is 72."
)
BENCH_ZH = (
    "某商店第一季度销售额为120万元，第二季度比第一季度增长了百分之二十五，"
    "请问第二季度的销售额是多少万元？答案是150万元。"
)
UNRELATED_EN = (
    "Photosynthesis is the process by which green plants convert "
    "light energy into chemical energy stored in glucose "
    "molecules, releasing oxygen as a byproduct of the reaction."
)
UNRELATED_ZH = (
    "长江发源于青藏高原的唐古拉山脉，自西向东流经十一个省级行政区，" "最终在上海附近注入东海，全长约六千三百公里。"
)
LONG_TAIL = (
    "Quantum entanglement describes a correlation between particles "
    "that cannot be explained by local hidden variables, and it was "
    "famously criticized by Einstein as spooky action at a distance, "
    "yet Bell inequalities and subsequent experiments confirmed the "
    "reality of the phenomenon beyond any reasonable doubt."
)


class BenchmarkContaminationFilterTest(DataJuicerTestCaseBase):

    def setUp(self):
        self.tmp_dir = tempfile.mkdtemp()
        self.bench_path = os.path.join(self.tmp_dir, "bench.jsonl")
        with open(self.bench_path, "w", encoding="utf-8") as fout:
            for text in [BENCH_EN, BENCH_ZH]:
                record = json.dumps({"text": text}, ensure_ascii=False)
                fout.write(record + "\n")

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _run_filter(self, ds_list, op):
        dataset = Dataset.from_list(ds_list)
        if Fields.stats not in dataset.features:
            # only add the stats column when a filter OP is used
            dataset = dataset.add_column(name=Fields.stats, column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats, batch_size=op.batch_size)
        dataset = dataset.filter(op.process, batch_size=op.batch_size)
        dataset = dataset.select_columns(column_names=["text"])
        return dataset.to_list()

    def test_exact_copy_is_filtered(self):
        ds_list = [
            {"text": BENCH_EN},
            {"text": BENCH_ZH},
            {"text": UNRELATED_EN},
            {"text": UNRELATED_ZH},
        ]
        tgt_list = [
            {"text": UNRELATED_EN},
            {"text": UNRELATED_ZH},
        ]
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=13, tokenization="char")
        self.assertEqual(self._run_filter(ds_list, op), tgt_list)

    def test_short_text_is_kept(self):
        # texts shorter than ngram_size carry no n-gram, they must not crash
        ds_list = [
            {"text": "hi"},
            {"text": ""},
            {"text": BENCH_ZH},
        ]
        tgt_list = [
            {"text": "hi"},
            {"text": ""},
        ]
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path)
        self.assertEqual(self._run_filter(ds_list, op), tgt_list)

    def test_threshold_controls_partial_overlap(self):
        # a document that quotes the benchmark and then drifts away from it
        partial = BENCH_EN + " " + LONG_TAIL
        ds_list = [{"text": partial}]

        # any overlap is enough to drop the sample
        strict = BenchmarkContaminationFilter(benchmark_path=self.bench_path, threshold=0.0)
        self.assertEqual(self._run_filter(ds_list, strict), [])

        # a loose threshold keeps the partially overlapping sample ...
        loose = BenchmarkContaminationFilter(benchmark_path=self.bench_path, threshold=0.9)
        self.assertEqual(self._run_filter(ds_list, loose), [{"text": partial}])

        # ... but still drops a verbatim copy, whose ratio is 1.0
        copy_ds = [{"text": BENCH_EN}]
        self.assertEqual(self._run_filter(copy_ds, loose), [])

    def test_stats_are_recorded(self):
        partial = BENCH_EN + " " + LONG_TAIL
        dataset = Dataset.from_list([{"text": partial}])
        dataset = dataset.add_column(name=Fields.stats, column=[{}] * dataset.num_rows)
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path)
        dataset = dataset.map(op.compute_stats, batch_size=1)
        stats = dataset[0][Fields.stats]
        self.assertIn("contamination_ratio", stats)
        self.assertIn("contamination_ngram_count", stats)
        self.assertGreater(stats["contamination_ratio"], 0.0)
        self.assertLess(stats["contamination_ratio"], 1.0)
        self.assertGreater(stats["contamination_ngram_count"], 0)

    def test_run_filters_scored_rows_in_order_with_custom_ratio_key(self):
        ratio_key = "audit.ratio"
        dataset = Dataset.from_list(
            [
                {"id": index, "text": str(index), Fields.stats: {ratio_key: ratio, "other_stat": index}}
                for index, ratio in enumerate((0.25, 0.5, 0.0, 0.75, float("nan")))
            ]
        ).select([2, 4, 3, 0, 1])
        op = BenchmarkContaminationFilter(
            contamination_ratio_key=ratio_key, threshold=0.25, batch_size=2, auto_op_parallelism=False
        )
        with patch.object(Filter, "_filter_dataset", side_effect=AssertionError("expected batched ratio mask")):
            result = op.run(dataset)
        self.assertEqual(list(result["id"]), [2, 0])
        self.assertEqual(
            list(result[Fields.stats]), [{ratio_key: 0.0, "other_stat": 2}, {ratio_key: 0.25, "other_stat": 0}]
        )
        self.assertEqual(result.format, dataset.format)

    def test_run_uses_normal_predicate_for_custom_filter(self):
        class KeepEverySample(BenchmarkContaminationFilter):
            def process_single(self, sample):
                return True

        dataset = Dataset.from_list([{"text": BENCH_EN}, {"text": UNRELATED_EN}])
        op = KeepEverySample(benchmark_path=self.bench_path, auto_op_parallelism=False)
        self.assertEqual(list(op.run(dataset)["text"]), [BENCH_EN, UNRELATED_EN])

    def test_run_traces_rejected_sample_and_restores_predicate(self):
        label = "复核\U0001f9ea"
        dataset = Dataset.from_list(
            [{"id": 1, "text": BENCH_EN, "label": label}, {"id": 2, "text": UNRELATED_EN, "label": "keep"}]
        )
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, auto_op_parallelism=False)
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=1)
        original = op.process
        with patch.object(Filter, "_filter_dataset", side_effect=AssertionError("expected columnar trace")):
            result = op.run(dataset, tracer=tracer)
        self.assertEqual(list(result["id"]), [2])
        self.assertIs(op.process, original)
        entry = json.loads(Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8"))
        self.assertEqual(entry["id"], 1)
        self.assertEqual(entry["label"], label)
        self.assertEqual(entry[Fields.stats][op.contamination_ratio_key], 1.0)

    def test_run_ranks_fresh_scores_from_cold_and_cached_indexes(self):
        dataset = Dataset.from_list(
            [
                {"id": 0, "text": BENCH_EN + " " + LONG_TAIL},
                {"id": 1, "text": BENCH_ZH},
                {"id": 2, "text": "hi"},
                {"id": 3, "text": BENCH_EN},
                {"id": 4, "text": BENCH_EN},
                {"id": 5, "text": ""},
                {"id": 6, "text": BENCH_EN},
            ]
        ).select([0, 1, 6, 5, 4, 2, 3])
        self.assertNotIn(Fields.stats, dataset.column_names)
        options = dict(
            benchmark_path=self.bench_path,
            index_cache_dir=str(Path(self.tmp_dir) / "index-cache"),
            trace_order="highest_overlap",
            threshold=0.2,
            batch_size=2,
            auto_op_parallelism=False,
        )
        cold = BenchmarkContaminationFilter(**options)
        with patch.object(BenchmarkContaminationFilter, "_index_texts", side_effect=AssertionError("cache miss")):
            warm = BenchmarkContaminationFilter(**options)

        expected_entries = None
        for name, op in (("cold", cold), ("warm", warm)):
            with self.subTest(index=name):
                tracer = Tracer(str(Path(self.tmp_dir) / name), op_list_to_trace=[op._name], show_num=2)
                result = op.run(dataset, tracer=tracer)
                self.assertEqual(list(result["id"]), [5, 2])
                stats_type = result.data.schema.field(Fields.stats).type
                self.assertTrue(pa.types.is_struct(stats_type))
                self.assertEqual(stats_type.field(op.contamination_ngram_count_key).type, pa.int64())
                self.assertEqual(stats_type.field(op.contamination_ratio_key).type, pa.float64())
                self.assertEqual(
                    list(result[Fields.stats]),
                    [{op.contamination_ngram_count_key: 0, op.contamination_ratio_key: 0.0}] * 2,
                )
                trace_path = Path(tracer.get_trace_file_path(op._name))
                entries = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
                self.assertEqual([row["id"] for row in entries], [6, 4])
                self.assertTrue(all(row[Fields.stats][op.contamination_ratio_key] == 1.0 for row in entries))
                if expected_entries is None:
                    expected_entries = entries
                else:
                    self.assertEqual(entries, expected_entries)

    def test_run_traces_in_selected_order_and_applies_budget_across_runs(self):
        op = BenchmarkContaminationFilter(threshold=0.2, batch_size=2, auto_op_parallelism=False)
        dataset = Dataset.from_list(
            [
                {"id": index, "text": str(index), Fields.stats: {op.contamination_ratio_key: ratio}}
                for index, ratio in enumerate((0.9, 0.0, 0.65, 0.3, 0.1))
            ]
        ).select([2, 1, 3, 0, 4])
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=2)
        for _ in range(2):
            self.assertEqual(list(op.run(dataset, tracer=tracer)["id"]), [1, 4])
        entries = Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["id"] for line in entries], [2, 3])

    def test_columnar_trace_preserves_reordered_format_columns(self):
        op = BenchmarkContaminationFilter(threshold=0.2, auto_op_parallelism=False)
        dataset = Dataset.from_list(
            [
                {"id": 0, "text": BENCH_EN, Fields.stats: {op.contamination_ratio_key: 0.9}},
                {"id": 1, "text": UNRELATED_EN, Fields.stats: {op.contamination_ratio_key: 0.0}},
            ]
        ).with_format(columns=["text", Fields.stats, "id"])
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=1)
        with patch.object(Filter, "_filter_dataset", side_effect=AssertionError("expected columnar trace")):
            result = op._filter_dataset(dataset, tracer=tracer)
        self.assertEqual(result.format, dataset.format)
        self.assertEqual(list(result["id"]), [1])
        entry = json.loads(Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8"))
        self.assertEqual(entry["id"], 0)

    def test_trace_ranks_rejected_rows_across_batches_with_stable_ties(self):
        op = BenchmarkContaminationFilter(
            threshold=0.2, batch_size=2, auto_op_parallelism=False, trace_order="highest_overlap"
        )
        stats = [(0.9, 500), (0.0, 0), (1.0, 9), (1.0, None), (1.0, 9), (1.0, 12), (0.95, 22), (float("nan"), 1200)]
        dataset = Dataset.from_list(
            [
                {
                    "id": index,
                    "text": str(index),
                    Fields.stats: {op.contamination_ratio_key: ratio, op.contamination_ngram_count_key: count},
                }
                for index, (ratio, count) in enumerate(stats)
            ]
        ).select([3, 4, 6, 0, 2, 1, 5, 7])
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=3)
        self.assertEqual(list(op.run(dataset, tracer=tracer)["id"]), [1])
        entries = Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(line)["id"] for line in entries], [5, 4, 2])

    def test_trace_order_can_reuse_existing_scores(self):
        standard = BenchmarkContaminationFilter(benchmark_path=self.bench_path)
        ranked = BenchmarkContaminationFilter(benchmark_path=self.bench_path, trace_order="highest_overlap")
        self.assertEqual(standard._fingerprint_bytes(), ranked._fingerprint_bytes())

    def test_saved_json_stats_preserve_ranked_trace_and_selected_rows(self):
        op = BenchmarkContaminationFilter(
            threshold=0.2, batch_size=2, auto_op_parallelism=False, trace_order="highest_overlap"
        )
        rows = [
            {
                "id": index,
                "text": str(index),
                "source": f"来源{index}",
                Fields.stats: {
                    op.contamination_ratio_key: ratio,
                    op.contamination_ngram_count_key: count,
                    "other_op": {"values": [index, "数据"]},
                },
            }
            for index, (ratio, count) in enumerate([(1.0, 5), (0.2, 0), (1.0, 5), (1, 7), (0.0, 0), (1, None)])
        ]
        features = Features(
            {"id": Value("int64"), "text": Value("string"), "source": Value("string"), Fields.stats: Json()}
        )
        path = os.path.join(self.tmp_dir, "scored")
        Dataset.from_list(rows, features=features).save_to_disk(path)
        dataset = Dataset.load_from_disk(path).select([5, 4, 2, 1, 0, 3])
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=3)
        with patch.object(Filter, "_filter_dataset", side_effect=AssertionError("expected JSON score reduction")):
            result = op.run(dataset, tracer=tracer)
        self.assertEqual([result[i] for i in range(len(result))], [rows[4], rows[1]])
        self.assertEqual(result.with_format("arrow")[:], dataset.select([1, 3]).with_format("arrow")[:])
        self.assertEqual(result.features, features)
        self.assertEqual(result.format, dataset.format)
        entries = Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8").splitlines()
        self.assertEqual([json.loads(entry) for entry in entries], [rows[3], rows[2], rows[0]])

    def test_json_stats_preserve_input_trace_order(self):
        op = BenchmarkContaminationFilter(threshold=0.2, batch_size=2, auto_op_parallelism=False)
        dataset = Dataset.from_dict(
            {
                "text": ["first", "second", "third"],
                Fields.stats: [{op.contamination_ratio_key: v} for v in (0.3, 1, 0)],
            },
            features=Features({"text": Value("string"), Fields.stats: Json()}),
        )
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=1)
        with patch.object(Filter, "_filter_dataset", side_effect=AssertionError("expected JSON score reduction")):
            result = op.run(dataset, tracer=tracer)
        self.assertEqual(list(result["text"]), ["third"])
        entry = json.loads(Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8"))
        self.assertEqual(entry["text"], "first")

    def test_json_stats_fall_back_for_malformed_scores(self):
        op = BenchmarkContaminationFilter(auto_op_parallelism=False, batch_size=1)
        dataset = Dataset.from_dict(
            {"text": [BENCH_EN, UNRELATED_EN], Fields.stats: [{op.contamination_ratio_key: v} for v in (1.0, None)]},
            features=Features({"text": Value("string"), Fields.stats: Json()}),
        )
        with self.assertRaises(TypeError):
            op.run(dataset)

        tolerant = BenchmarkContaminationFilter(auto_op_parallelism=False, batch_size=1, skip_op_error=True)
        expected = Filter._filter_dataset(tolerant, dataset)
        self.assertEqual(list(tolerant.run(dataset)["text"]), list(expected["text"]))

        ranked = BenchmarkContaminationFilter(auto_op_parallelism=False, batch_size=1, trace_order="highest_overlap")
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=1)
        with self.assertRaisesRegex(ValueError, "requires columnar contamination scores"):
            ranked.run(dataset, tracer=tracer)
        self.assertFalse(Path(tracer.get_trace_file_path(op._name)).exists())

    def test_json_trace_matches_predicate_at_float_boundary(self):
        ratio_key = "contamination_ratio"
        dataset = Dataset.from_dict(
            {"text": ["near", "higher"], Fields.stats: [{ratio_key: v} for v in (0.3, 0.8)]},
            features=Features({"text": Value("string"), Fields.stats: Json()}),
        )
        op = BenchmarkContaminationFilter(
            threshold=0.3, auto_op_parallelism=False, batch_size=1, trace_order="highest_overlap"
        )
        expected = Filter._filter_dataset(op, dataset)
        tracer = Tracer(self.tmp_dir, op_list_to_trace=[op._name], show_num=2)
        self.assertEqual(list(op.run(dataset)["text"]), list(expected["text"]))
        self.assertEqual(list(op.run(dataset, tracer=tracer)["text"]), list(expected["text"]))
        entries = Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8").splitlines()
        expected_trace = [text for text in ("higher", "near") if text not in expected["text"]]
        self.assertEqual([json.loads(entry)["text"] for entry in entries], expected_trace)

    def test_run_keeps_strict_error_for_null_ratio(self):
        op = BenchmarkContaminationFilter(auto_op_parallelism=False)
        dataset = Dataset.from_list(
            [
                {"text": UNRELATED_EN, Fields.stats: {op.contamination_ratio_key: 0.0}},
                {"text": BENCH_EN, Fields.stats: {op.contamination_ratio_key: None}},
            ]
        )
        with self.assertRaises(TypeError):
            op.run(dataset)

    def test_ranked_trace_preserves_numeric_score_types_and_thresholds(self):
        for dtype, ratios, threshold in (
            ("float32", [0.3, 1, 1, 0.25, 1], 0.3),
            ("int64", [0, 1, 1, 0, 1], 0),
            ("uint64", [2**53, 2**53 + 2, 2**53 + 2, 0, 2**53 + 1], 2**53 + 1),
        ):
            with self.subTest(dtype=dtype):
                op = BenchmarkContaminationFilter(
                    threshold=threshold, batch_size=2, auto_op_parallelism=False, trace_order="highest_overlap"
                )
                ratio, count = op.contamination_ratio_key, op.contamination_ngram_count_key
                features = Features(
                    {"text": Value("string"), Fields.stats: {ratio: Value(dtype), count: Value("uint64")}}
                )
                counts = [0, 2**53, 2**53 + 1, 0, 2**53 + 1]
                rows = [
                    {"text": str(i), Fields.stats: {ratio: r, count: c}} for i, (r, c) in enumerate(zip(ratios, counts))
                ]
                dataset = Dataset.from_list(rows, features=features).select([4, 3, 1, 0, 2])
                expected = Filter._filter_dataset(op, dataset)
                candidates = [row for row in dataset if not op.process_single(row)]
                candidates.sort(key=lambda row: (-row[Fields.stats][ratio], -row[Fields.stats][count]))
                tracer = Tracer(os.path.join(self.tmp_dir, dtype), op_list_to_trace=[op._name], show_num=3)
                result = op.run(dataset, tracer=tracer)
                self.assertEqual(result.features, features)
                self.assertEqual(list(result), list(expected))
                trace = Path(tracer.get_trace_file_path(op._name)).read_text(encoding="utf-8").splitlines()
                self.assertEqual([json.loads(line) for line in trace], candidates[:3])

    def test_word_tokenization(self):
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=8, tokenization="word")
        ds_list = [
            {"text": BENCH_EN},
            {"text": UNRELATED_EN},
        ]
        self.assertEqual(self._run_filter(ds_list, op), [{"text": UNRELATED_EN}])

    def test_ngram_hashes_match_existing_index_format(self):
        text = "  Ａ中\t🔬 Cafe\u0301\r\n\u3000x  "
        for tokenization, separator in [("char", ""), ("word", " ")]:
            for size in (1, 2, 13):
                with self.subTest(tokenization=tokenization, size=size):
                    op = BenchmarkContaminationFilter(tokenization=tokenization, ngram_size=size)
                    normalized = op._normalize(text)
                    tokens = list(normalized) if tokenization == "char" else normalized.split()
                    expected = np.array(
                        [op._hash(separator.join(tokens[i : i + size])) for i in range(len(tokens) - size + 1)],
                        dtype=np.uint64,
                    )
                    np.testing.assert_array_equal(op._ngram_hashes(normalized), expected, strict=True)
                    np.testing.assert_array_equal(op._ngram_hashes(""), expected[:0], strict=True)

    def test_benchmark_text_key(self):
        bench_path = os.path.join(self.tmp_dir, "bench_qa.jsonl")
        with open(bench_path, "w", encoding="utf-8") as fout:
            fout.write(json.dumps({"question": BENCH_EN, "answer": "72"}) + "\n")
        op = BenchmarkContaminationFilter(benchmark_path=bench_path, benchmark_text_key="question")
        self.assertEqual(self._run_filter([{"text": BENCH_EN}], op), [])

    def test_json_and_jsonl_gz_formats(self):
        json_path = os.path.join(self.tmp_dir, "bench.json")
        with open(json_path, "w", encoding="utf-8") as fout:
            json.dump([{"text": BENCH_EN}], fout)

        gz_path = os.path.join(self.tmp_dir, "bench.jsonl.gz")
        with gzip.open(gz_path, "wt", encoding="utf-8") as fout:
            fout.write(json.dumps({"text": BENCH_EN}) + "\n")

        txt_path = os.path.join(self.tmp_dir, "bench.txt")
        with open(txt_path, "w", encoding="utf-8") as fout:
            fout.write(BENCH_EN + "\n")

        for path in [json_path, gz_path, txt_path]:
            op = BenchmarkContaminationFilter(benchmark_path=path)
            self.assertEqual(self._run_filter([{"text": BENCH_EN}], op), [])

    def test_missing_benchmark_keeps_every_sample(self):
        # an empty benchmark_path must not break config validation
        op = BenchmarkContaminationFilter(benchmark_path=None)
        ds_list = [{"text": BENCH_EN}, {"text": UNRELATED_EN}]
        self.assertEqual(self._run_filter(ds_list, op), ds_list)

    def test_gzip_cache_hit_preserves_run_output(self):
        path = Path(self.tmp_dir) / "compressed.jsonl.gz"
        with gzip.open(path, "wt", encoding="utf-8") as fout:
            fout.write(json.dumps({"text": BENCH_EN}) + "\n")
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=str(path), auto_op_parallelism=False, num_proc=None)
        uncached = BenchmarkContaminationFilter(**options)
        BenchmarkContaminationFilter(**options, index_cache_dir=str(cache))
        with patch.object(BenchmarkContaminationFilter, "_index_texts", side_effect=AssertionError("cache miss")):
            reused = BenchmarkContaminationFilter(**options, index_cache_dir=str(cache))

        rows = [{"text": BENCH_EN}, {"text": UNRELATED_EN}]
        expected = uncached.run(Dataset.from_list(rows)).to_list()
        self.assertEqual(reused.run(Dataset.from_list(rows)).to_list(), expected)
        self.assertEqual([row["text"] for row in expected], [UNRELATED_EN])

    def test_cache_key_tracks_content_and_indexing_settings(self):
        path = Path(self.tmp_dir) / "benchmark.txt"
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=str(path), index_cache_dir=str(cache), ngram_size=3)
        path.write_text("Alpha Romeo", encoding="utf-8")
        original = path.stat()
        first = BenchmarkContaminationFilter(**options)
        path.write_text("Bravo Oscar", encoding="utf-8")
        os.utime(path, ns=(original.st_atime_ns, original.st_mtime_ns))
        second = BenchmarkContaminationFilter(**options)
        case_sensitive = BenchmarkContaminationFilter(**options, lowercase=False)

        self.assertEqual(first._count_hits(first._ngram_hashes("alpha romeo")), 9)
        self.assertEqual(second._count_hits(second._ngram_hashes("alpha romeo")), 0)
        self.assertEqual(case_sensitive._count_hits(case_sensitive._ngram_hashes("Bravo Oscar")), 9)
        self.assertEqual(case_sensitive._count_hits(case_sensitive._ngram_hashes("bravo oscar")), 5)
        self.assertEqual(len(list(cache.glob("*.bin"))), 3)

    def test_cache_rejects_reference_changed_between_hashing_and_parsing(self):
        for compressed in (False, True):
            with self.subTest(compressed=compressed):
                suffix = ".jsonl.gz" if compressed else ".jsonl"
                path = Path(self.tmp_dir) / f"benchmark{suffix}"
                cache = Path(self.tmp_dir) / f"cache{suffix}"
                original = b'{"text": "Alpha Romeo"}\n'
                changed = b'{"text": "Bravo Oscar"}\n'
                if compressed:
                    original = gzip.compress(original, compresslevel=0, mtime=0)
                    changed = gzip.compress(changed, compresslevel=0, mtime=0)
                self.assertEqual(len(original), len(changed))
                path.write_bytes(original)
                original_stat = path.stat()
                options = dict(benchmark_path=str(path), ngram_size=3)
                expected = BenchmarkContaminationFilter(**options)._index
                read_index = BenchmarkContaminationFilter._read_cached_index
                parse = BenchmarkContaminationFilter._index_texts

                def replace_reference(payload):
                    path.write_bytes(payload)
                    os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))

                def read_cache(cache_path):
                    replace_reference(changed)
                    return read_index(cache_path)

                def parse_and_restore(op, stream, reference_suffix, reference_path):
                    index = parse(op, stream, reference_suffix, reference_path)
                    replace_reference(original)
                    return index

                with (
                    patch.object(BenchmarkContaminationFilter, "_read_cached_index", side_effect=read_cache),
                    patch.object(
                        BenchmarkContaminationFilter, "_index_texts", autospec=True, side_effect=parse_and_restore
                    ),
                    self.assertRaisesRegex(ValueError, "changed while being read"),
                ):
                    BenchmarkContaminationFilter(**options, index_cache_dir=str(cache))

                self.assertEqual(list(cache.glob("*.bin")), [])
                rebuilt = BenchmarkContaminationFilter(**options, index_cache_dir=str(cache))
                with patch.object(
                    BenchmarkContaminationFilter, "_index_texts", side_effect=AssertionError("cache miss")
                ):
                    reused = BenchmarkContaminationFilter(**options, index_cache_dir=str(cache))
                np.testing.assert_array_equal(rebuilt._index, expected)
                np.testing.assert_array_equal(reused._index, expected)

    def test_corrupt_cache_is_rebuilt_and_unusable_cache_falls_back(self):
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=self.bench_path, index_cache_dir=str(cache))
        expected = BenchmarkContaminationFilter(**options)._index
        (entry,) = cache.glob("*.bin")
        original = entry.read_bytes()
        entry.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        rebuilt = BenchmarkContaminationFilter(**options)
        self.assertEqual(entry.read_bytes(), original)
        np.testing.assert_array_equal(rebuilt._index, expected)

        unusable = Path(self.tmp_dir) / "not_a_directory"
        unusable.touch()
        with self.assertLogs(level="WARNING"):
            fallback = BenchmarkContaminationFilter(benchmark_path=self.bench_path, index_cache_dir=str(unusable))
        np.testing.assert_array_equal(fallback._index, expected)

    def test_simultaneous_misses_share_one_build(self):
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=self.bench_path, index_cache_dir=str(cache))
        read = BenchmarkContaminationFilter._read_cached_index
        build = BenchmarkContaminationFilter._index_texts
        barrier = Barrier(3, timeout=10)
        thread = local()

        def synchronized_first_read(path):
            index = read(path)
            if not getattr(thread, "first_read", False):
                thread.first_read = True
                barrier.wait()
            return index

        with (
            patch.object(BenchmarkContaminationFilter, "_read_cached_index", staticmethod(synchronized_first_read)),
            patch.object(BenchmarkContaminationFilter, "_index_texts", autospec=True, side_effect=build) as calls,
        ):
            with ThreadPoolExecutor(max_workers=3) as pool:
                futures = [pool.submit(BenchmarkContaminationFilter, **options) for _ in range(3)]
                indexes = [future.result()._index for future in futures]

        calls.assert_called_once()
        self.assertEqual(len(list(cache.glob("*.bin"))), 1)
        warm = BenchmarkContaminationFilter(**options)._index
        for index in indexes:
            np.testing.assert_array_equal(warm, index)

    def test_recovers_only_a_complete_staged_index_for_the_same_key(self):
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=self.bench_path, index_cache_dir=str(cache), ngram_size=3)
        expected = BenchmarkContaminationFilter(**options)._index
        (entry,) = cache.glob("*.bin")
        staged = entry.with_suffix(".pending")
        complete = entry.read_bytes()
        other = cache / "another-key.pending"
        other.write_bytes(b"another build")

        entry.rename(staged)
        with patch.object(BenchmarkContaminationFilter, "_index_texts", side_effect=AssertionError("redundant build")):
            recovered = BenchmarkContaminationFilter(**options)
        np.testing.assert_array_equal(recovered._index, expected)
        self.assertEqual(entry.read_bytes(), complete)
        self.assertFalse(staged.exists())

        BenchmarkContaminationFilter(**{**options, "ngram_size": 4})
        (other_entry,) = set(cache.glob("*.bin")) - {entry}
        for damaged in (complete[: len(complete) // 2], other_entry.read_bytes()):
            entry.rename(staged)
            staged.write_bytes(damaged)
            rebuilt = BenchmarkContaminationFilter(**options)
            np.testing.assert_array_equal(rebuilt._index, expected)
            self.assertEqual(entry.read_bytes(), complete)
            self.assertFalse(staged.exists())
        self.assertEqual(other.read_bytes(), b"another build")

    def test_lock_timeout_builds_without_publishing(self):
        cache = Path(self.tmp_dir) / "cache"
        expected = BenchmarkContaminationFilter(benchmark_path=self.bench_path)._index
        with (
            patch(
                "data_juicer.ops.filter.benchmark_contamination_filter.FileLock.acquire",
                side_effect=Timeout(str(cache)),
            ),
            self.assertLogs(level="WARNING"),
        ):
            fallback = BenchmarkContaminationFilter(benchmark_path=self.bench_path, index_cache_dir=str(cache))
        np.testing.assert_array_equal(fallback._index, expected)
        self.assertEqual(list(cache.glob("*.bin")), [])

    def test_lock_timeout_leaves_another_builders_staged_bytes_untouched(self):
        cache = Path(self.tmp_dir) / "cache"
        options = dict(benchmark_path=self.bench_path, index_cache_dir=str(cache), ngram_size=3)
        expected = BenchmarkContaminationFilter(**options)._index
        (entry,) = cache.glob("*.bin")
        staged = entry.with_suffix(".pending")
        entry.rename(staged)
        complete = staged.read_bytes()
        with patch(
            "data_juicer.ops.filter.benchmark_contamination_filter.FileLock.acquire", side_effect=Timeout("busy")
        ):
            fallback = BenchmarkContaminationFilter(**options)
        np.testing.assert_array_equal(fallback._index, expected)
        self.assertFalse(entry.exists())
        self.assertEqual(staged.read_bytes(), complete)

    def test_staging_lookup_io_error_still_scores_from_the_reference(self):
        cache = Path(self.tmp_dir) / "cache"
        expected = BenchmarkContaminationFilter(benchmark_path=self.bench_path)._index
        is_file = Path.is_file

        def check_file(path):
            if path.suffix == ".pending":
                raise PermissionError("staging lookup unavailable")
            return is_file(path)

        with patch.object(Path, "is_file", check_file), self.assertLogs(level="WARNING"):
            actual = BenchmarkContaminationFilter(benchmark_path=self.bench_path, index_cache_dir=str(cache))._index
        np.testing.assert_array_equal(actual, expected)

    def test_unsupported_format_raises(self):
        bad_path = os.path.join(self.tmp_dir, "bench.csv")
        with open(bad_path, "w", encoding="utf-8") as fout:
            fout.write("text\nhello\n")
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=bad_path)

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, tokenization="sentence")
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=0)
        with self.assertRaisesRegex(ValueError, "trace_order"):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, trace_order="random")

    def test_second_benchmark_does_not_reuse_stats(self):
        """Two benchmarks in one recipe must not share their stats fields.

        The base filter reuses a stats field that is already present, so a
        second contamination filter would otherwise read the ratio computed
        against the first benchmark and keep a sample that is contaminated
        against its own benchmark.
        """
        bench_a = os.path.join(self.tmp_dir, "bench_a.jsonl")
        bench_b = os.path.join(self.tmp_dir, "bench_b.jsonl")
        with open(bench_a, "w", encoding="utf-8") as fout:
            fout.write(json.dumps({"text": LONG_TAIL}, ensure_ascii=False) + "\n")
        with open(bench_b, "w", encoding="utf-8") as fout:
            fout.write(json.dumps({"text": BENCH_EN}, ensure_ascii=False) + "\n")

        dataset = Dataset.from_list([{"text": BENCH_EN}])
        dataset = dataset.add_column(name=Fields.stats, column=[{}] * dataset.num_rows)

        # benchmark A is unrelated: the sample is kept and its ratio is 0
        op_a = BenchmarkContaminationFilter(benchmark_path=bench_a)
        dataset = dataset.map(op_a.compute_stats, batch_size=1)
        self.assertEqual(dataset[0][Fields.stats]["contamination_ratio"], 0.0)

        # benchmark B contains the sample verbatim: it must be dropped,
        # which only works when B writes to its own stats fields
        op_b = BenchmarkContaminationFilter(
            benchmark_path=bench_b,
            contamination_ratio_key="contamination_ratio_b",
            contamination_ngram_count_key="contamination_ngram_count_b",
        )
        dataset = dataset.map(op_b.compute_stats, batch_size=1)
        stats = dataset[0][Fields.stats]
        self.assertEqual(stats["contamination_ratio_b"], 1.0)
        self.assertGreater(stats["contamination_ngram_count_b"], 0)
        # the first benchmark's stats are left untouched
        self.assertEqual(stats["contamination_ratio"], 0.0)

        filtered = dataset.filter(op_b.process, batch_size=1)
        self.assertEqual(filtered.num_rows, 0)


if __name__ == "__main__":
    unittest.main()
