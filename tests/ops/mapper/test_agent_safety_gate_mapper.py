import unittest
from unittest.mock import patch

from data_juicer.ops.mapper import agent_safety_gate_mapper as mapper
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys


class TestAgentSafetyGateMapper(unittest.TestCase):
    def test_empty_text_skips_inference_and_nonempty_text_records_decision(self):
        op = mapper.AgentSafetyGateMapper(condition="Is this sample suitable?")
        with patch.object(mapper, "get_model") as load, patch.object(mapper, "condition_filter_one") as judge:
            empty = op.process_single({"text": " "})
            self.assertEqual(empty[Fields.meta][MetaKeys.agent_training_safety_gate]["reason"], "empty_text")
            load.assert_not_called()
            judge.return_value = (True, None)
            result = op.process_single({"text": "A sample"})

        self.assertEqual(judge.call_args.args[:2], ("A sample", "Is this sample suitable?"))
        self.assertTrue(result[Fields.stats][StatsKeys.llm_condition_filter_result])
        self.assertTrue(result[Fields.meta][MetaKeys.agent_training_safety_gate]["ok"])
