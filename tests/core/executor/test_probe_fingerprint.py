import unittest

import numpy as np

from data_juicer.core.executor.probe_fingerprint import (
    cache_contexts,
    input_fingerprint,
)

from .test_gpu_memory_probe import FakeDataset, FakeOp


class ProbeFingerprintTest(unittest.TestCase):
    def test_full_array_contents_are_not_truncated_by_repr(self):
        array = np.zeros(2000)
        dataset = FakeDataset([{"array": array}])
        before = input_fingerprint(dataset)
        array[1000] = 1
        self.assertNotEqual(input_fingerprint(dataset), before)

    def test_row_order_matters_but_mapping_key_order_does_not(self):
        rows = [{"id": 1, "text": "a"}, {"id": 2, "text": "b"}]
        expected = input_fingerprint(FakeDataset(rows))
        reordered = [{"text": "a", "id": 1}, {"text": "b", "id": 2}]
        self.assertEqual(input_fingerprint(FakeDataset(reordered)), expected)
        self.assertNotEqual(input_fingerprint(FakeDataset(rows[::-1])), expected)

    def test_config_changes_invalidate_only_the_affected_stage_and_its_successors(self):
        rows = [{"id": 1}]
        dataset = FakeDataset(rows)
        ops = [FakeOp("first"), FakeOp("second")]
        initial = cache_contexts(dataset, ops, rows)

        ops[1]._op_cfg["second"]["batch_size"] = 4
        changed = cache_contexts(dataset, ops, rows)
        self.assertEqual(changed[0], initial[0])
        self.assertNotEqual(changed[1], initial[1])

        ops[0]._op_cfg["first"]["batch_size"] = 2
        upstream = cache_contexts(dataset, ops, rows)
        self.assertNotEqual(upstream[0], changed[0])
        self.assertNotEqual(upstream[1], changed[1])
