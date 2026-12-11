import unittest
from unittest.mock import patch

from data_juicer.ops.mapper import agent_rewrite_hint_mapper as mapper
from data_juicer.utils.constant import Fields, MetaKeys


class TestAgentRewriteHintMapper(unittest.TestCase):
    def test_only_eligible_rows_receive_parsed_hints(self):
        op = mapper.AgentRewriteHintMapper()
        sample = {"query": "Summarize this", Fields.meta: {MetaKeys.agent_training_dataset_tier: "gold"}}
        with patch.object(mapper, "get_model") as load, patch.object(mapper, "call_llm_sync") as infer:
            self.assertNotIn(MetaKeys.agent_rewrite_hints, op.process_single(sample)[Fields.meta])
            load.assert_not_called()
            sample[Fields.meta][MetaKeys.agent_training_dataset_tier] = "bronze"
            infer.return_value = ('{"hints": ["Add the main finding"], "risk_flags": []}', None)
            result = op.process_single(sample)[Fields.meta][MetaKeys.agent_rewrite_hints]

        self.assertTrue(result["parse_ok"])
        self.assertEqual(result["hints"], ["Add the main finding"])
        self.assertEqual(result["risk_flags"], [])
