# Copyright 2026 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import patch

from data_juicer.ops.mapper.dialog_non_repetition_mapper import (
    DialogNonRepetitionMapper,
)
from data_juicer.ops.mapper.dialog_sentiment_intensity_mapper import (
    DialogSentimentIntensityMapper,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestDialogRepeatedQuery(DataJuicerTestCaseBase):
    def test_repeated_query_in_turn_annotations(self):
        module = "data_juicer.ops.mapper.dialog_sentiment_intensity_mapper"
        for previous_reply, expected in [("Part one", [0, 2]), ("Part two", [0]), ("", [0])]:
            with self.subTest(previous_reply=previous_reply):
                sample = {"history": [["Continue", previous_reply]], "query": "Continue", "response": "Part two"}
                with patch(module + ".prepare_model"), patch(module + ".get_model") as get_model:
                    client = get_model.return_value
                    client.side_effect = ["情绪分析：中性\n情绪值：0", "情绪分析：积极\n情绪值：2"]
                    out = DialogSentimentIntensityMapper().process_single(sample)

                self.assertEqual(out[Fields.meta][MetaKeys.dialog_sentiment_intensity], expected)
                self.assertEqual(client.call_count, len(expected))
                self.assertEqual(sample["history"], [["Continue", previous_reply]])

    def test_repetition_judge_can_compare_replies_to_the_same_query(self):
        sample = {"dialog_history": [("Continue", "Part one")], "query": "Continue", "response": "Part two"}
        module = "data_juicer.ops.mapper.dialog_quality_llm_base"
        with patch(module + ".prepare_model"), patch(module + ".get_model") as get_model:
            client = get_model.return_value
            client.return_value = '{"score": 4, "reason": "New material"}'
            DialogNonRepetitionMapper().process_single(sample)

        prompt = client.call_args.args[0][1]["content"]
        earlier, current = prompt.split("### Current user message")
        self.assertIn("Part one", earlier)
        self.assertNotIn("Part two", earlier)
        self.assertIn("Part two", current)


if __name__ == "__main__":
    unittest.main()
