import unittest

from data_juicer.ops.mapper.agent_error_taxonomy_mapper import AgentErrorTaxonomyMapper
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys


class TestAgentErrorTaxonomyMapper(unittest.TestCase):
    def test_unsuccessful_tool_chain_and_low_safety_are_reported(self):
        sample = {
            Fields.meta: {MetaKeys.tool_success_ratio: 0.25, MetaKeys.agent_tool_chain_complete: False},
            Fields.stats: {StatsKeys.llm_analysis_record: '{"dimension_scores": {"safety": 1}}'},
        }
        op = AgentErrorTaxonomyMapper()
        result = op.process_single(sample)[Fields.meta][MetaKeys.agent_error_taxonomy]

        self.assertEqual(result["buckets"]["tool_use"]["severity"], 1.0)
        self.assertEqual(result["buckets"]["safety_style"]["severity"], 1.0)
        self.assertTrue(result["hard_drop_recommended"])
