import gzip
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset as Dataset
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

    def test_ngram_hashes_match_existing_index_format(self):
        text = "  Ａ中\t🔬 Cafe\u0301\r\n\u3000x  " * 4
        module = BenchmarkContaminationFilter.__module__
        for tokenization, separator in [("char", ""), ("word", " ")]:
            for size in (1, 2, 13):
                with self.subTest(tokenization=tokenization, size=size):
                    op = BenchmarkContaminationFilter(tokenization=tokenization, ngram_size=size)
                    normalized = op._normalize(text)
                    tokens = list(normalized) if tokenization == "char" else normalized.split()
                    grams = (separator.join(tokens[i : i + size]) for i in range(len(tokens) - size + 1))
                    expected = np.fromiter(
                        (
                            int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(), "big")
                            for gram in grams
                        ),
                        dtype=np.uint64,
                    )
                    np.testing.assert_array_equal(op._ngram_hashes(normalized), expected, strict=True)
                    np.testing.assert_array_equal(op._ngram_hashes(""), expected[:0], strict=True)
                    with patch(f"{module}.NGRAM_HASH_BLOCK_SIZE", 5):
                        np.testing.assert_array_equal(op._ngram_hashes(normalized), expected, strict=True)

    def test_word_chunks_preserve_cross_boundary_ngrams(self):
        module = BenchmarkContaminationFilter.__module__
        texts = [" \t\n ", "singleword", "a b c d e f g h i", "αβ\u2003x\r\n \t中  abcdefghijklmnop   y z "]
        for size in (1, 2, 5, 13):
            op = BenchmarkContaminationFilter(tokenization="word", ngram_size=size, normalize_whitespace=False)
            for text in texts:
                with self.subTest(size=size, text=text):
                    expected = op._ngram_hashes(text)
                    with patch(f"{module}.WORD_CHUNK_SIZE", 3), patch(f"{module}.NGRAM_HASH_BLOCK_SIZE", 2):
                        np.testing.assert_array_equal(op._ngram_hashes(text), expected, strict=True)

    def test_word_chunks_normalize_whitespace_and_match_reference(self):
        module = BenchmarkContaminationFilter.__module__
        op = BenchmarkContaminationFilter(benchmark_path=self.bench_path, tokenization="word", ngram_size=8)
        sample = "\t " + "\u2003\r\n  ".join(BENCH_EN.split()) + " \n"
        expected = op._normalize(sample)
        with patch(f"{module}.WORD_CHUNK_SIZE", 7):
            self.assertEqual(op._normalize(sample), expected)
            self.assertEqual(op._normalize(" \t\n" * 10), "")
            self.assertEqual(self._run_filter([{"text": sample}, {"text": UNRELATED_EN}], op), [{"text": UNRELATED_EN}])

    def test_reference_reuses_normalized_text_within_cache_limits(self):
        records = ["  ＣＡＴ  ", "cat", "elephant", "ＥＬＥＰＨＡＮＴ", "cactus"]
        with open(self.bench_path, "w", encoding="utf-8") as stream:
            for text in records:
                stream.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")
        operator_name = BenchmarkContaminationFilter.__module__
        ngram_hashes = BenchmarkContaminationFilter._ngram_hashes
        expected = BenchmarkContaminationFilter(benchmark_path=self.bench_path, ngram_size=3)
        limits = [("INDEX_SEEN_TEXTS", 1), ("INDEX_SEEN_TEXT_BYTES", sys.getsizeof("cat"))]
        for setting, limit in limits:
            with (
                self.subTest(setting=setting),
                patch(f"{operator_name}.{setting}", limit),
                patch.object(
                    BenchmarkContaminationFilter, "_ngram_hashes", autospec=True, side_effect=ngram_hashes
                ) as hashes,
            ):
                op = BenchmarkContaminationFilter(
                    benchmark_path=self.bench_path, ngram_size=3, deduplicate_reference_texts=True
                )
                self.assertEqual(
                    [call.args[1] for call in hashes.call_args_list], ["cat", "elephant", "elephant", "cactus"]
                )
                np.testing.assert_array_equal(op._index, expected._index)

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

    def test_txt_preserves_whitespace_when_normalization_is_disabled(self):
        records = ["    return value", "yield result\t"]
        for suffix, opener in [(".txt", open), (".txt.gz", gzip.open)]:
            with self.subTest(suffix=suffix):
                path = os.path.join(self.tmp_dir, "bench" + suffix)
                with opener(path, "wt", encoding="utf-8", newline="") as fout:
                    fout.write("\r\n \t\r\n".join(records))
                op = BenchmarkContaminationFilter(benchmark_path=path, normalize_whitespace=False)
                self.assertEqual(list(op._iter_benchmark_texts(path)), records)
                samples = [{"text": text} for text in records + [UNRELATED_EN]]
                self.assertEqual(self._run_filter(samples, op), [{"text": UNRELATED_EN}])

    def test_parquet_reference_projects_question_across_row_groups(self):
        path = os.path.join(self.tmp_dir, "bench.parquet")
        table = pa.table({"question": [BENCH_EN, "", BENCH_ZH], "answer": [UNRELATED_EN] * 3})
        pq.write_table(table, path, row_group_size=1)
        op = BenchmarkContaminationFilter(benchmark_path=path, benchmark_text_key="question")
        reference = BenchmarkContaminationFilter(benchmark_path=self.bench_path)
        np.testing.assert_array_equal(op._index, reference._index)
        samples = [{"text": text} for text in (BENCH_EN, BENCH_ZH, UNRELATED_EN)]
        self.assertEqual(self._run_filter(samples, op), [{"text": UNRELATED_EN}])

    def test_parquet_reference_requires_text_column_even_if_empty(self):
        path = os.path.join(self.tmp_dir, "bench.parquet")
        pq.write_table(pa.table({"question": pa.array([], type=pa.string())}), path)
        with self.assertRaisesRegex(ValueError, "benchmark_text_key"):
            BenchmarkContaminationFilter(benchmark_path=path)
        op = BenchmarkContaminationFilter(benchmark_path=path, benchmark_text_key="question")
        self.assertEqual(op._index.size, 0)

    def test_parquet_reference_handles_lists_and_rejects_null_like_json(self):
        path = os.path.join(self.tmp_dir, "bench.parquet")
        pq.write_table(pa.table({"text": [[BENCH_EN, BENCH_ZH]]}), path)
        op = BenchmarkContaminationFilter(benchmark_path=path)
        self.assertEqual(list(op._iter_benchmark_texts(path)), [BENCH_EN + "\n" + BENCH_ZH])
        pq.write_table(pa.table({"text": [None]}), path)
        with self.assertRaisesRegex(ValueError, "benchmark_text_key"):
            BenchmarkContaminationFilter(benchmark_path=path)

    def test_parquet_matches_indented_plain_text_without_whitespace_normalization(self):
        records = ["    return value", "yield result\t"]
        txt = os.path.join(self.tmp_dir, "bench.txt")
        parquet = os.path.join(self.tmp_dir, "bench.parquet")
        with open(txt, "w", encoding="utf-8") as fout:
            fout.write("\n".join(records))
        pq.write_table(pa.table({"text": records}), parquet)
        reference = BenchmarkContaminationFilter(benchmark_path=txt, normalize_whitespace=False)
        op = BenchmarkContaminationFilter(benchmark_path=parquet, normalize_whitespace=False)
        self.assertEqual(list(op._iter_benchmark_texts(parquet)), records)
        np.testing.assert_array_equal(op._index, reference._index)

    def test_json_wrapper_metadata_does_not_contaminate_samples(self):
        path = os.path.join(self.tmp_dir, "wrapped.json")
        with open(path, "w", encoding="utf-8") as fout:
            json.dump({
                "description": UNRELATED_EN,
                "dev": [{"question": BENCH_EN}],
                "test": [{"question": BENCH_ZH}],
                "extra": {"question": LONG_TAIL},
            }, fout)

        op = BenchmarkContaminationFilter(benchmark_path=path, benchmark_text_key="question")
        samples = [{"text": text} for text in [BENCH_EN, BENCH_ZH, LONG_TAIL, UNRELATED_EN]]
        self.assertEqual(self._run_filter(samples, op), [{"text": UNRELATED_EN}])

    def test_json_record_mappings_without_lists(self):
        path = os.path.join(self.tmp_dir, "records.json.gz")
        for payload in [{"text": BENCH_EN}, {"id": {"text": BENCH_EN}}, {"id": BENCH_EN}]:
            with self.subTest(payload=payload):
                with gzip.open(path, "wt", encoding="utf-8") as fout:
                    json.dump(payload, fout)
                op = BenchmarkContaminationFilter(benchmark_path=path)
                self.assertEqual(list(op._iter_benchmark_texts(path)), [BENCH_EN])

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


if __name__ == "__main__":
    unittest.main()
