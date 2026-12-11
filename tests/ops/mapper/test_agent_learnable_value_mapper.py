import unittest

from data_juicer.ops.mapper.agent_learnable_value_mapper import AgentLearnableValueMapper
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys


class TestAgentLearnableValueMapper(unittest.TestCase):
    def test_hard_drop_overrides_a_high_learnable_value(self):
        op = AgentLearnableValueMapper()
        sample = {
            Fields.meta: {
                MetaKeys.agent_turn_count: 2,
                MetaKeys.agent_error_taxonomy: {"hard_drop_recommended": True},
                MetaKeys.dialog_intent_labels: ["a", "b"],
                MetaKeys.agent_cross_model_pair: {"has_pairwise_contrast": True, "delta_to_best": 0.5},
            },
            Fields.stats: {StatsKeys.llm_difficulty_score: 1.0},
        }
        meta = op.process_single(sample)[Fields.meta]
        self.assertGreaterEqual(meta[MetaKeys.agent_learnable_value], op.tier_bronze)
        self.assertEqual(meta[MetaKeys.agent_training_dataset_tier], "drop")

        meta[MetaKeys.agent_error_taxonomy]["hard_drop_recommended"] = False
        self.assertNotEqual(op.process_single(sample)[Fields.meta][MetaKeys.agent_training_dataset_tier], "drop")
