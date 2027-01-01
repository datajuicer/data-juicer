# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper.agent_trace_coherence_mapper import (
    AgentTraceCoherenceMapper,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_M = "data_juicer.ops.mapper.dialog_quality_llm_base"


class TestDialogQualityLLMMapperBase(DataJuicerTestCaseBase):
    @patch(_M + ".prepare_model")
    @patch(_M + ".get_model")
    def test_resume_partially_scored_rows(self, mock_get, mock_prepare):
        key = MetaKeys.agent_trace_coherence
        rows = NestedDataset.from_list(
            [
                {"text": "first", Fields.meta: {key: {"score": 2.0}}},
                {"text": "second", Fields.meta: {"source": "log"}},
                {"text": "third", Fields.meta: None},
            ]
        )
        mock_get.return_value.return_value = '{"score": 4, "reason": "ok"}'
        op = AgentTraceCoherenceMapper()
        self.assertEqual(op.process_single(rows[0])[Fields.meta][key]["score"], 2.0)
        for i in (1, 2):
            with self.subTest(row=i):
                meta = op.process_single(rows[i])[Fields.meta]
                self.assertEqual(meta[key]["score"], 4.0)
                if i == 1:
                    self.assertEqual(meta["source"], "log")
        self.assertEqual(mock_get.return_value.call_count, 2)

    @patch(_M + ".prepare_model")
    @patch(_M + ".get_model")
    def test_overwrite_rescores_existing_row(self, mock_get, mock_prepare):
        key = MetaKeys.agent_trace_coherence
        sample = {"text": "first", Fields.meta: {key: {"score": 2.0}}}
        mock_get.return_value.return_value = '{"score": 5, "reason": "updated"}'
        op = AgentTraceCoherenceMapper(overwrite=True)
        meta = op.process_single(sample)[Fields.meta]
        self.assertEqual(meta[key]["score"], 5.0)
        self.assertEqual(mock_get.return_value.call_count, 1)


if __name__ == "__main__":
    unittest.main()
