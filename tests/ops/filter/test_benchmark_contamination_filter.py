import gzip
import json
import os
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.core.preflight import PipelineRuntimeError, post_instantiation_check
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

    def test_suite_scores_match_independent_filters(self):
        other_path = os.path.join(self.tmp_dir, "science.txt")
        with open(other_path, "w", encoding="utf-8") as fout:
            fout.write(LONG_TAIL)

        suites = {"math": self.bench_path, "science": other_path}
        records = [{"text": text} for text in [BENCH_EN, LONG_TAIL, UNRELATED_ZH, ""]]
        op = BenchmarkContaminationFilter(benchmark_suites=suites, threshold=0.5, auto_op_parallelism=False)
        dataset = Dataset.from_list(records)
        scored = op.run(dataset, reduce=False)
        for row in scored:
            stats = row[Fields.stats]
            scores = stats["contamination_breakdown"]["suites"]
            self.assertEqual(set(scores), set(suites))
            for suite, path in suites.items():
                single = BenchmarkContaminationFilter(benchmark_path=path)
                expected = single.compute_stats_single({"text": row["text"], Fields.stats: {}})[Fields.stats]
                self.assertEqual(
                    scores[suite],
                    {
                        "ratio": expected["contamination_ratio"],
                        "ngram_count": expected["contamination_ngram_count"],
                    },
                )
            self.assertEqual(stats["contamination_ratio"], max(score["ratio"] for score in scores.values()))
        self.assertEqual(op.run(dataset).select_columns("text").to_list(), records[2:])

    def test_suite_hashes_once_and_refreshes_when_reference_changes(self):
        opts = {"benchmark_suites": {"a": self.bench_path, "b": self.bench_path}}
        op = BenchmarkContaminationFilter(**opts)
        row = {"text": BENCH_EN, Fields.stats: {"contamination_ratio": 0.0}}
        with patch.object(op, "_ngram_hashes", wraps=op._ngram_hashes) as hashes:
            op.compute_stats_single(row)
            op.compute_stats_single(row)
            hashes.assert_called_once()
        self.assertEqual(row[Fields.stats]["contamination_ratio"], 1.0)

        with open(self.bench_path, "w", encoding="utf-8") as fout:
            fout.write(json.dumps({"text": UNRELATED_ZH}) + "\n")
        revised = BenchmarkContaminationFilter(**opts)
        revised.compute_stats_single(row)
        self.assertEqual(row[Fields.stats]["contamination_ratio"], 0.0)

    def test_rescoring_reuses_suite_scores_with_different_aggregate_keys(self):
        # A previous single-reference filter populated the default aggregate
        # columns. Only the named-suite breakdown belongs to this reference.
        unrelated = os.path.join(self.tmp_dir, "unrelated.txt")
        with open(unrelated, "w", encoding="utf-8") as stream:
            stream.write(UNRELATED_EN)
        options = {"auto_op_parallelism": False, "threshold": 0.5}
        inputs = Dataset.from_list([{"text": BENCH_EN}, {"text": UNRELATED_EN}])
        other = BenchmarkContaminationFilter(benchmark_path=unrelated, **options)
        prior = other.run(inputs, reduce=False)
        suite = {"heldout": self.bench_path}
        aliased = BenchmarkContaminationFilter(
            benchmark_suites=suite,
            contamination_ratio_key="suite_ratio",
            contamination_ngram_count_key="suite_hits",
            **options,
        )
        scored = aliased.run(prior, reduce=False)
        standard = BenchmarkContaminationFilter(benchmark_suites=suite, **options)
        fresh = standard.run(inputs, reduce=False)
        rescored = standard.run(scored, reduce=False)
        for actual, expected in zip(rescored[Fields.stats], fresh[Fields.stats], strict=True):
            self.assertEqual(actual["contamination_ratio"], expected["contamination_ratio"])
            self.assertEqual(actual["contamination_ngram_count"], expected["contamination_ngram_count"])
        self.assertEqual(list(standard.run(scored)["text"]), [UNRELATED_EN])

    def test_cached_breakdown_requires_all_configured_suite_scores(self):
        suites = {"a": self.bench_path, "b": self.bench_path}
        op = BenchmarkContaminationFilter(benchmark_suites=suites)
        row = op.compute_stats_single({"text": BENCH_EN, Fields.stats: {}})
        stats = row[Fields.stats]
        stats["contamination_ratio"] = 0.0
        del stats["contamination_ngram_count"]
        with patch.object(op, "_ngram_hashes", wraps=op._ngram_hashes) as hashes:
            op.compute_stats_single(row)
            hashes.assert_not_called()
            self.assertEqual(stats["contamination_ratio"], 1.0)
            stats["contamination_breakdown"]["suites"]["b"]["ratio"] = None
            op.compute_stats_single(row)
            hashes.assert_called_once()
            self.assertEqual(stats["contamination_breakdown"]["suites"]["b"]["ratio"], 1.0)

    def test_suite_index_merges_shared_hashes_and_empty_suites(self):
        last = np.iinfo(np.uint64).max
        empty = np.empty(0, dtype=np.uint64)
        shared = np.array([0, 13, last], dtype=np.uint64)
        names, hashes, masks = BenchmarkContaminationFilter._merge_suite_indexes(
            [("a", shared), ("empty", empty), ("b", np.array([13, last], dtype=np.uint64)), ("c", shared)]
        )
        self.assertEqual(names, ("a", "empty", "b", "c"))
        np.testing.assert_array_equal(hashes, shared, strict=True)
        np.testing.assert_array_equal(masks, np.array([0b1001, 0b1101, 0b1101], dtype=np.uint8), strict=True)

        names, hashes, masks = BenchmarkContaminationFilter._merge_suite_indexes([("a", empty), ("b", empty)])
        self.assertEqual(names, ("a", "b"))
        self.assertEqual(hashes.size, 0)
        np.testing.assert_array_equal(masks, np.empty(0, dtype=np.uint8), strict=True)

    def test_partitioned_lookup_matches_full_search_at_prefix_boundaries(self):
        edge = 1 << 58
        last = (1 << 64) - 1
        index = np.array([1, edge - 1, edge, 4 * edge + 1, last - 3], dtype=np.uint64)
        queries = np.array(
            [0, 1, edge - 2, edge - 1, edge, edge + 1, 3 * edge, 4 * edge + 1, last - 3, last], dtype=np.uint64
        )
        lookup = BenchmarkContaminationFilter._lookup_hashes
        expected = lookup(index, queries)
        module = BenchmarkContaminationFilter.__module__
        with (
            patch(f"{module}.MIN_PARTITIONED_INDEX_HASHES", 1),
            patch(f"{module}.MIN_PARTITIONED_QUERY_HASHES", 1),
        ):
            positions, hits = lookup(index, queries, sorted_hashes=True)
        np.testing.assert_array_equal(positions, expected[0], strict=True)
        np.testing.assert_array_equal(hits, expected[1], strict=True)

    def test_suite_membership_crosses_uint64_block_boundary(self):
        empty_path = os.path.join(self.tmp_dir, "empty.txt")
        with open(empty_path, "w", encoding="utf-8"):
            pass
        matching = {"suite_00", "suite_07", "suite_31", "suite_63", "suite_64"}
        suites = {f"suite_{idx:02d}": empty_path for idx in range(65)}
        for name in matching:
            suites[name] = self.bench_path
        op = BenchmarkContaminationFilter(benchmark_suites=suites)
        row = op.compute_stats_single({"text": BENCH_EN, Fields.stats: {}})[Fields.stats]
        scores = row["contamination_breakdown"]["suites"]
        self.assertEqual(list(scores), sorted(suites))
        self.assertEqual({name for name, score in scores.items() if score["ratio"] == 1.0}, matching)
        self.assertTrue(all(score["ngram_count"] == 0 for name, score in scores.items() if name not in matching))
        batched = op.compute_stats_batched({"text": [BENCH_EN, "short"], Fields.stats: [{}, {}]})
        self.assertEqual(batched[Fields.stats][0], row)
        self.assertTrue(
            all(
                score["ngram_count"] == 0
                for score in batched[Fields.stats][1]["contamination_breakdown"]["suites"].values()
            )
        )

    def test_single_reference_batches_match_row_scoring_and_reuse(self):
        rows = [
            {"id": 0, "text": BENCH_EN, Fields.stats: {"contamination_ratio": 1.0, "contamination_ngram_count": 30}},
            {"id": 1, "text": LONG_TAIL, Fields.stats: None},
            {"id": 2, "text": "", Fields.stats: {"contamination_ratio": 0.0, "contamination_ngram_count": 0}},
        ]
        options = dict(benchmark_path=self.bench_path, skip_op_error=True, auto_op_parallelism=False)
        scalar = BenchmarkContaminationFilter(**options, batch_mode=False)
        batched = BenchmarkContaminationFilter(**options)
        expected = scalar.run(Dataset.from_list(rows), reduce=False).to_list()
        actual = batched.run(Dataset.from_list(rows), reduce=False).to_list()
        self.assertEqual([row["id"] for row in actual], [0, 2])
        self.assertEqual(actual, expected)

        fresh = Dataset.from_list(
            [
                {"id": index, "text": text}
                for index, text in enumerate([BENCH_EN, BENCH_ZH, "", BENCH_EN + BENCH_ZH + LONG_TAIL])
            ]
        )
        expected = scalar.run(fresh, reduce=False).to_list()
        with (
            patch("data_juicer.ops.filter.benchmark_contamination_filter.MAX_BATCH_HASHES", 160),
            patch.object(batched, "_score_hash_batch", wraps=batched._score_hash_batch) as score_batch,
        ):
            self.assertEqual(batched.run(fresh, reduce=False).to_list(), expected)
            self.assertGreater(score_batch.call_count, 0)

    def test_single_reference_uses_literal_dotted_text_column(self):
        rows = [{"id": 0, "record.body": BENCH_EN}, {"id": 1, "record.body": UNRELATED_EN}]
        op = BenchmarkContaminationFilter(
            benchmark_path=self.bench_path, text_key="record.body", skip_op_error=True, auto_op_parallelism=False
        )
        rows = op.run(Dataset.from_list(rows), reduce=False).to_list()
        stats = [row[Fields.stats] for row in rows]
        stats = [json.loads(value) if isinstance(value, str) else value for value in stats]
        self.assertEqual([value["contamination_ratio"] for value in stats], [1.0, 0.0])

    def test_nested_text_key_scores_and_filters_in_scalar_and_batched_modes(self):
        rows = [
            {"id": 0, "record": {"body": BENCH_EN}},
            {"id": 1, "record": {"body": UNRELATED_EN}},
            {"id": 2, "record": {}},
            {"id": 3, "record": None},
        ]
        for reference in (
            {"benchmark_path": self.bench_path},
            {"benchmark_suites": {"math": self.bench_path, "qa": self.bench_path}},
        ):
            for batch_mode in (False, True):
                with self.subTest(reference=reference, batch_mode=batch_mode):
                    op = BenchmarkContaminationFilter(
                        **reference,
                        text_key="record.body",
                        batch_mode=batch_mode,
                        skip_op_error=True,
                        auto_op_parallelism=False,
                        threshold=0.5,
                    )
                    dataset = Dataset.from_list(rows)
                    post_instantiation_check([op], dataset.schema())
                    scores = op.run(dataset, reduce=False)[Fields.stats][:]
                    scores = [json.loads(value) if isinstance(value, str) else value for value in scores]
                    self.assertEqual([score["contamination_ratio"] for score in scores], [1.0, 0.0, 0.0, 0.0])
                    self.assertEqual(op.run(dataset)["id"][:], [1, 2, 3])

    def test_nested_text_key_preflight_rejects_a_missing_child(self):
        dataset = Dataset.from_list([{"record": {"body": BENCH_EN}}])
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, text_key="record.missing")
        with self.assertRaisesRegex(PipelineRuntimeError, r"text_key 'record\.missing' not found"):
            post_instantiation_check([op], dataset.schema())

    def test_literal_dotted_text_column_takes_precedence_over_nested_field(self):
        rows = [
            {"id": 0, "record.body": UNRELATED_EN, "record": {"body": BENCH_EN}},
            {"id": 1, "record.body": BENCH_EN, "record": {"body": UNRELATED_EN}},
            {"id": 2, "record.body": None, "record": {"body": BENCH_EN}},
        ]
        for batch_mode in (False, True):
            with self.subTest(batch_mode=batch_mode):
                op = BenchmarkContaminationFilter(
                    benchmark_suites={"math": self.bench_path, "qa": self.bench_path},
                    text_key="record.body",
                    batch_mode=batch_mode,
                    skip_op_error=True,
                    auto_op_parallelism=False,
                    threshold=0.5,
                )
                self.assertEqual(op.run(Dataset.from_list(rows))["id"][:], [0, 2])

    def test_multi_suite_run_batches_in_order_with_cached_and_oversized_rows(self):
        options = {
            "benchmark_suites": {"a": self.bench_path, "b": self.bench_path},
            "auto_op_parallelism": False,
            "num_proc": None,
            "batch_size": 8,
            "threshold": 0.5,
        }
        scalar = BenchmarkContaminationFilter(**options, batch_mode=False)
        batched = BenchmarkContaminationFilter(**options)
        self.assertTrue(batched.is_batched_op())
        self.assertFalse(BenchmarkContaminationFilter(**options, skip_op_error=True).is_batched_op())
        short = BENCH_EN[:44]
        records = [
            {"row_id": i, "text": text, Fields.stats: {"other": i}}
            for i, text in enumerate([short, UNRELATED_EN[:42], short + " extra", BENCH_EN, "a", BENCH_ZH[:45], short])
        ]
        scalar.compute_stats_single(records[0])
        records[2][Fields.stats] = dict(records[0][Fields.stats], other=2)
        dataset = Dataset.from_list(records)
        with patch("data_juicer.ops.filter.benchmark_contamination_filter.MAX_BATCH_HASHES", 64):
            self.assertEqual(batched.run(dataset, reduce=False).to_list(), scalar.run(dataset, reduce=False).to_list())
        self.assertEqual(batched.run(dataset).to_list(), scalar.run(dataset).to_list())

    def test_batched_run_adds_missing_stats_without_an_extra_map(self):
        options = {
            "benchmark_suites": {"a": self.bench_path, "b": self.bench_path},
            "auto_op_parallelism": False,
            "num_proc": None,
        }
        records = [
            {"row_id": 1, "text": BENCH_EN},
            {"row_id": 2, "text": UNRELATED_EN},
            {"row_id": 3, "text": BENCH_ZH},
        ]
        dataset = Dataset.from_list(records).select([2, 0, 1])
        scalar = BenchmarkContaminationFilter(**options, batch_mode=False)
        expected = scalar.run(dataset, reduce=False).to_list()
        descriptions = []
        original_map = Dataset.map

        def track_map(instance, *args, **kwargs):
            descriptions.append(kwargs.get("desc"))
            return original_map(instance, *args, **kwargs)

        with patch.object(Dataset, "map", track_map):
            batched = BenchmarkContaminationFilter(**options)
            self.assertEqual(batched.run(dataset, reduce=False).to_list(), expected)
        self.assertEqual(descriptions, ["benchmark_contamination_filter_compute_stats"])

    def test_invalid_suite_settings_fail_early(self):
        for sources in ({}, {"": self.bench_path}, {"broken": ""}):
            with self.subTest(sources=sources), self.assertRaisesRegex(ValueError, "benchmark_suites"):
                BenchmarkContaminationFilter(benchmark_suites=sources)
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            BenchmarkContaminationFilter(benchmark_path=self.bench_path, benchmark_suites={"a": self.bench_path})
        with self.assertRaisesRegex(ValueError, "distinct"):
            BenchmarkContaminationFilter(
                benchmark_suites={"a": self.bench_path},
                contamination_breakdown_key="contamination_ratio",
            )

    def test_tolerant_suite_batches_preserve_scalar_error_handling(self):
        records = [
            {
                "id": i,
                "text": text,
                "payload": f"record-{i}",
                Fields.stats: None if i in {0, 1, 2, 4} else {"existing": i},
            }
            for i, text in enumerate(
                [BENCH_EN, BENCH_ZH, UNRELATED_EN, "x", BENCH_EN, BENCH_EN, UNRELATED_EN, BENCH_ZH]
            )
        ]
        options = {
            "benchmark_suites": {"a": self.bench_path, "b": self.bench_path},
            "threshold": 0.5,
            "skip_op_error": True,
            "auto_op_parallelism": False,
            "num_proc": None,
            "batch_size": 3,
        }
        scalar = BenchmarkContaminationFilter(**options, batch_mode=False)
        expected_scores = scalar.run(Dataset.from_list(records), reduce=False).to_list()
        expected_retained = scalar.run(Dataset.from_list(records)).to_list()
        self.assertEqual([row["id"] for row in expected_scores], [3, 5, 6, 7])
        self.assertEqual([row["id"] for row in expected_retained], [3, 6])

        batched = BenchmarkContaminationFilter(**options)
        with (
            patch.object(batched, "compute_stats_batched", wraps=batched.compute_stats_batched) as score_batch,
            patch.object(batched, "_compute_suite_stats", wraps=batched._compute_suite_stats) as score_row,
        ):
            scores = batched.run(Dataset.from_list(records), reduce=False).to_list()
            self.assertEqual(score_batch.call_count, 3)
            self.assertEqual(score_row.call_count, 4)
        self.assertEqual(scores, expected_scores)
        self.assertEqual(batched.run(Dataset.from_list(records)).to_list(), expected_retained)
        with patch.object(batched, "_score_hash_batch", side_effect=RuntimeError("injected batch-level failure")):
            self.assertEqual(batched.run(Dataset.from_list(records), reduce=False).to_list(), expected_scores)

        indexed = Dataset.from_list(records).select([7, 4, 6, 3, 5, 7])
        self.assertEqual(
            batched.run(indexed, reduce=False).to_list(), scalar.run(indexed, reduce=False).to_list()
        )
        all_invalid = Dataset.from_list(records[:3])
        self.assertEqual(len(batched.run(all_invalid, reduce=False)), 0)

    def test_projected_suite_scoring_reuses_payload_buffers(self):
        op = BenchmarkContaminationFilter(
            benchmark_suites={"math": self.bench_path},
            skip_op_error=True,
            num_proc=None,
            auto_op_parallelism=False,
        )
        rows = Dataset.from_dict({"text": [BENCH_EN, UNRELATED_EN], "payload": [b"left", b"right"]})
        scored = op.run(rows, reduce=False)
        self.assertEqual(scored.column_names, [*rows.column_names, Fields.stats])
        self.assertEqual(scored.data["payload"].to_pylist(), rows.data["payload"].to_pylist())
        self.assertEqual(
            scored.data["payload"].chunk(0).buffers()[-1].address,
            rows.data["payload"].chunk(0).buffers()[-1].address,
        )
        self.assertEqual(
            [row["contamination_ratio"] for row in scored[Fields.stats]], [1.0, 0.0]
        )

        mixed = Dataset.from_dict(
            {"text": [BENCH_EN, "invalid", UNRELATED_EN], "payload": [b"left", b"skip", b"right"]}
        )
        normalize = op._normalize

        def fail_one(text):
            if text == "invalid":
                raise ValueError("injected row failure")
            return normalize(text)

        with patch.object(op, "_normalize", side_effect=fail_one):
            remaining = op.run(mixed, reduce=False)
        self.assertEqual(remaining.to_list(), scored.to_list())
        self.assertEqual(remaining.data.num_rows, 2)

    def test_mapped_suite_scoring_preserves_order_and_row_errors(self):
        options = {
            "benchmark_suites": {"a": self.bench_path, "b": self.bench_path},
            "skip_op_error": True,
            "auto_op_parallelism": False,
            "batch_size": 2,
        }
        rows = [
            {"id": index, "text": text, Fields.stats: None if index in {1, 4} else {"original": index}}
            for index, text in enumerate([BENCH_EN, BENCH_ZH, UNRELATED_EN, BENCH_ZH] * 2)
        ]
        expected = BenchmarkContaminationFilter(**options, num_proc=1).run(Dataset.from_list(rows), reduce=False)
        op = BenchmarkContaminationFilter(**options, num_proc=4)
        with patch("data_juicer.ops.filter.benchmark_contamination_filter.MIN_SHARED_INDEX_BYTES", 1):
            actual = op.run(Dataset.from_list(rows), reduce=False)
            # Also exercise cleanup when the callback runs in the parent process.
            with op._suite_worker(op._score_suite_batch_with_positions, 4) as worker:
                self.assertTrue(worker.path.is_file())
                stats = worker({op.text_key: [BENCH_EN], Fields.stats: [{}]}, [0])[Fields.stats]
                self.assertEqual(stats[0][op.contamination_ratio_key], 1.0)
            self.assertFalse(worker.path.exists())

            with patch(
                "data_juicer.ops.filter.benchmark_contamination_filter.tempfile.TemporaryDirectory",
                side_effect=PermissionError("read-only temporary directory"),
            ):
                with op._suite_worker(op._score_suite_batch_with_positions, 4) as fallback:
                    self.assertEqual(fallback({op.text_key: [BENCH_EN], Fields.stats: [{}]}, [0])[Fields.stats], stats)

        self.assertEqual([row["id"] for row in actual], [0, 2, 3, 5, 6, 7])
        self.assertEqual(actual.to_list(), expected.to_list())

    def test_suite_stats_refresh_after_text_rewrite(self):
        op = BenchmarkContaminationFilter(
            benchmark_suites={"math": self.bench_path},
            threshold=0.5,
            auto_op_parallelism=False,
            num_proc=None,
        )
        clean = Dataset.from_list([{"text": UNRELATED_EN}])
        scored = op.run(clean, reduce=False)
        self.assertEqual(scored[0][Fields.stats]["contamination_ratio"], 0.0)
        rewritten = scored.map(lambda _: {"text": BENCH_EN})
        rescored = op.run(rewritten, reduce=False)
        self.assertEqual(rescored[0][Fields.stats]["contamination_ratio"], 1.0)
        self.assertEqual(len(op.run(rewritten)), 0)

        normalized_equivalent = dict(rescored[0])
        normalized_equivalent["text"] = "  " + BENCH_EN.upper() + "  "
        with patch.object(op, "_ngram_hashes", side_effect=AssertionError("unexpected recomputation")):
            op.compute_stats_single(normalized_equivalent)


if __name__ == "__main__":
    unittest.main()
