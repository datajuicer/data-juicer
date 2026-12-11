import unittest

from data_juicer.ops.mapper.agent_harness_noise_mapper import AgentHarnessNoiseMapper
from data_juicer.utils.constant import Fields, MetaKeys


class TestAgentHarnessNoiseMapper(unittest.TestCase):
    def test_flags_runner_output_and_preserves_existing_metadata(self):
        op = AgentHarnessNoiseMapper()
        sample = {"messages": [{"role": "tool", "content": "<eval_output> score: 2/3"}], Fields.meta: '{"id": 7}'}
        meta = op.process_single(sample)[Fields.meta]

        self.assertEqual(meta["id"], 7)
        self.assertEqual(meta[MetaKeys.agent_harness_noise]["flags"], ["pattern[1]", "pattern[5]"])
        self.assertEqual(meta[MetaKeys.agent_harness_noise]["severity"], 0.8)
        clean = op.process_single({"messages": [{"role": "user", "content": "Hello"}]})
        self.assertFalse(clean[Fields.meta][MetaKeys.agent_harness_noise]["is_likely_noise"])
