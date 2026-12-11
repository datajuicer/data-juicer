import unittest

from data_juicer.ops.mapper.agent_sys_log_noise_mapper import AgentSysLogNoiseMapper
from data_juicer.utils.constant import Fields, MetaKeys


class TestAgentSysLogNoiseMapper(unittest.TestCase):
    def test_distinguishes_trailing_tool_from_completed_dialogue(self):
        op = AgentSysLogNoiseMapper()
        messages = [{"role": "assistant", "tool_calls": [{"id": "1"}]}, {"role": "tool", "content": "result"}]
        trailing = op.process_single({"messages": messages})[Fields.meta][MetaKeys.agent_sys_log_noise]
        complete = op.process_single({"messages": messages + [{"role": "assistant", "content": "Done"}]})
        self.assertEqual(trailing["flags"], ["trailing_tool_without_assistant"])
        self.assertTrue(trailing["is_likely_noise"])
        self.assertFalse(complete[Fields.meta][MetaKeys.agent_sys_log_noise]["is_likely_noise"])
