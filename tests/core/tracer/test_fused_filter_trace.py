import os
import shutil
import tempfile
import unittest

import jsonlines as jl

from data_juicer.core import NestedDataset
from data_juicer.core.tracer import Tracer
from data_juicer.ops.load import load_ops
from data_juicer.ops.op_fusion import fuse_operators
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class FusedFilterTraceTest(DataJuicerTestCaseBase):
    ROWS = [
        {"id": 0, "text": "the quick brown fox jumps over the lazy dog"},
        {"id": 1, "text": "too short"},
        {"id": 2, "text": "spam spam spam spam spam spam spam"},
        {"id": 3, "text": "spam spam"},
        {"id": 4, "text": "a calm sentence with enough distinct words"},
    ]
    RECIPE = [
        {"words_num_filter": {"min_num": 5, "num_proc": 1}},
        {"word_repetition_filter": {"rep_len": 1, "max_ratio": 0.5, "num_proc": 1}},
    ]

    def setUp(self):
        super().setUp()
        self.work_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.work_dir, ignore_errors=True)
        super().tearDown()

    def _run(self, ops, work_dir, op_list_to_trace=None):
        tracer = Tracer(work_dir, op_list_to_trace=op_list_to_trace) if work_dir else None
        dataset = NestedDataset.from_list(self.ROWS)
        for op in ops:
            dataset = op.run(dataset, tracer=tracer)
        traces = {}
        if tracer:
            for name in sorted(os.listdir(tracer.work_dir)):
                with jl.open(os.path.join(tracer.work_dir, name)) as reader:
                    traces[name] = [row["id"] for row in reader]
        return dataset, traces

    def test_rejected_rows_are_traced_under_each_fused_filter(self):
        fused_ops = fuse_operators(load_ops(self.RECIPE))
        self.assertEqual(len(fused_ops), 1)
        self.assertTrue(fused_ops[0]._name.startswith("OpFusion:"))

        fused, fused_traces = self._run(fused_ops, self.work_dir)
        sequential, sequential_traces = self._run(load_ops(self.RECIPE), os.path.join(self.work_dir, "sequential"))

        self.assertEqual([row["id"] for row in fused], [0, 4])
        self.assertEqual(fused.to_list(), sequential.to_list())
        # Row 3 is rejected by both filters and traced once, by the first one.
        expected = {
            "sample_trace-words_num_filter.jsonl": [1, 3],
            "sample_trace-word_repetition_filter.jsonl": [2],
        }
        self.assertEqual(fused_traces, expected)
        self.assertEqual(sequential_traces, expected)

    def test_traced_rows_keep_all_fields_and_stats(self):
        _, traces = self._run(fuse_operators(load_ops(self.RECIPE)), self.work_dir)
        with jl.open(os.path.join(self.work_dir, "trace", "sample_trace-word_repetition_filter.jsonl")) as reader:
            (row,) = list(reader)
        self.assertEqual({key: row[key] for key in ("id", "text")}, self.ROWS[2])
        self.assertEqual(row["__dj__stats__"]["num_words"], 7)
        self.assertGreater(row["__dj__stats__"]["word_rep_ratio"], 0.5)

    def test_op_list_to_trace_selects_fused_filters(self):
        fused_ops = fuse_operators(load_ops(self.RECIPE))
        _, traces = self._run(fused_ops, self.work_dir, op_list_to_trace=["word_repetition_filter"])
        self.assertEqual(traces, {"sample_trace-word_repetition_filter.jsonl": [2]})

    def test_trace_num_limits_each_fused_filter(self):
        tracer = Tracer(self.work_dir, show_num=2)
        dataset = NestedDataset.from_list([{"id": i, "text": "too short"} for i in range(5)])
        result = fuse_operators(load_ops(self.RECIPE))[0].run(dataset, tracer=tracer)
        self.assertEqual(len(result), 0)
        with jl.open(tracer.get_trace_file_path("words_num_filter")) as reader:
            self.assertEqual([row["id"] for row in reader], [0, 1])

    def test_tracing_keeps_the_fused_filter_fingerprint(self):
        traced, _ = self._run(fuse_operators(load_ops(self.RECIPE)), self.work_dir)
        untraced, _ = self._run(fuse_operators(load_ops(self.RECIPE)), None)
        self.assertEqual(traced._fingerprint, untraced._fingerprint)


if __name__ == "__main__":
    unittest.main()
