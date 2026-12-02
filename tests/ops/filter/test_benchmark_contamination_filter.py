import gzip
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.core.exporter import Exporter
from data_juicer.ops.filter.benchmark_contamination_filter import (
    BenchmarkContaminationFilter,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.contamination_provenance import contamination_provenance_key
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

    def test_word_tokenization(self):
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=8, tokenization="word")
        ds_list = [
            {"text": BENCH_EN},
            {"text": UNRELATED_EN},
        ]
        self.assertEqual(self._run_filter(ds_list, op), [{"text": UNRELATED_EN}])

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

    def test_unsupported_format_raises(self):
        bad_path = os.path.join(self.tmp_dir, "bench.csv")
        with open(bad_path, "w", encoding="utf-8") as fout:
            fout.write("text\nhello\n")
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=bad_path)

    def test_provenance_recomputes_scores_after_text_changes(self):
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, record_score_provenance=True)
        key = contamination_provenance_key(op.contamination_ratio_key)
        sample = {"text": BENCH_EN, Fields.stats: {op.contamination_ratio_key: 0.1}}
        scored = op.compute_stats_single(sample)
        self.assertEqual(scored[Fields.stats][op.contamination_ratio_key], 1.0)
        digest = scored[Fields.stats][key]
        self.assertRegex(digest, r"^[0-9a-f]{64}$")

        scored["text"] = "hi"
        rescored = op.compute_stats_single(scored)
        self.assertEqual(rescored[Fields.stats][op.contamination_ratio_key], 0.0)
        self.assertEqual(rescored[Fields.stats][op.contamination_ngram_count_key], 0)
        self.assertEqual(rescored[Fields.stats][key], digest)

    def test_provenance_binds_the_effective_index_and_scoring_settings(self):
        reordered = os.path.join(self.tmp_dir, "reordered.txt")
        different = os.path.join(self.tmp_dir, "different.txt")
        with open(reordered, "w", encoding="utf-8") as stream:
            stream.write(f"{BENCH_ZH}\n{BENCH_EN}\n")
        with open(different, "w", encoding="utf-8") as stream:
            stream.write(f"{BENCH_EN}\n")

        def score_provenance(reference, **settings):
            op = BenchmarkContaminationFilter(benchmark_path=reference, record_score_provenance=True, **settings)
            key = contamination_provenance_key(op.contamination_ratio_key)
            return op.compute_stats_single({"text": BENCH_EN, Fields.stats: {}})[Fields.stats][key]

        digest = score_provenance(self.bench_path)
        self.assertEqual(digest, score_provenance(reordered, threshold=0.3))
        self.assertNotEqual(digest, score_provenance(different))
        self.assertNotEqual(digest, score_provenance(self.bench_path, lowercase=False))

    def test_invalid_arguments_raise(self):
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, tokenization="sentence")
        with self.assertRaises(ValueError):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=0)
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
        dataset = dataset.add_column(
            name=Fields.stats, column=[{}] * dataset.num_rows
        )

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


class ContaminationParquetExportTest(unittest.TestCase):
    def test_writes_typed_scores_and_keeps_overlap_at_threshold(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "benchmark.txt"
            reference.write_text("abc", encoding="utf-8")
            scored_path = str(Path(temp_dir) / "scored.parquet")
            op = BenchmarkContaminationFilter(
                benchmark_path=str(reference),
                ngram_size=1,
                threshold=0.3,
                num_proc=2,
                auto_op_parallelism=False,
                stats_export_path=scored_path,
                record_score_provenance=True,
            )
            dataset = Dataset.from_dict(
                {"id": ["at-threshold", "above-threshold", "clean"], "text": ["abcdefghij", "abxy", "xyz"]}
            )
            with patch("data_juicer.ops.base_op.free_models", new=lambda: None):
                retained = op.run(dataset, exporter=Exporter(str(Path(temp_dir) / "retained.parquet")))

            scored = pq.read_table(scored_path)
            stats = scored[Fields.stats]
            self.assertTrue(pa.types.is_struct(stats.type))
            self.assertEqual(
                [row[op.contamination_ratio_key] for row in stats.to_pylist()],
                [0.3, 0.5, 0.0],
            )
            self.assertEqual([row[op.contamination_ngram_count_key] for row in stats.to_pylist()], [3, 2, 0])
            key = contamination_provenance_key(op.contamination_ratio_key)
            self.assertEqual(stats.type.field(key).type, pa.string())
            self.assertEqual(len({row[key] for row in stats.to_pylist()}), 1)
            self.assertEqual(list(retained["id"]), ["at-threshold", "clean"])

    def test_stats_export_projection_preserves_typed_scores_and_retained_payload(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            reference = Path(temp_dir) / "benchmark.txt"
            reference.write_text("abc", encoding="utf-8")
            scored_path = Path(temp_dir) / "scored.parquet"
            options = dict(
                benchmark_path=str(reference),
                ngram_size=1,
                threshold=0.3,
                num_proc=1,
                auto_op_parallelism=False,
                stats_export_path=str(scored_path),
                record_score_provenance=True,
            )
            dataset = Dataset.from_dict(
                {"id": ["rejected", "retained"], "text": ["abc", "xyz"], "attachment": [b"left", b"right"]}
            )
            exporter = Exporter(str(Path(temp_dir) / "retained.parquet"))
            full = BenchmarkContaminationFilter(**options)
            with patch("data_juicer.ops.base_op.free_models", new=lambda: None):
                expected_retained = full.run(dataset, exporter=exporter).to_list()
                expected_export = pq.read_table(scored_path)
                self.assertIn("attachment", expected_export.column_names)
                for selected in (["id", "text"], []):
                    with self.subTest(columns=selected):
                        op = BenchmarkContaminationFilter(**options, stats_export_columns=selected)
                        self.assertEqual(op._fingerprint_bytes(), full._fingerprint_bytes())
                        self.assertEqual(op.run(dataset, exporter=exporter).to_list(), expected_retained)
                        expected_columns = expected_export.select([*selected, Fields.stats])
                        self.assertTrue(pq.read_table(scored_path).equals(expected_columns))
                previous = scored_path.read_bytes()
                invalid = BenchmarkContaminationFilter(**options, stats_export_columns=["absent"])
                with self.assertRaisesRegex(ValueError, "unknown stats export columns: absent"):
                    invalid.run(dataset, exporter=exporter)
                self.assertEqual(scored_path.read_bytes(), previous)


if __name__ == "__main__":
    unittest.main()
