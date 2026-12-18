import unittest
from unittest.mock import patch

from data_juicer.ops.mapper import agent_distill_trajectory_mapper as mapper
from data_juicer.utils.constant import Fields, MetaKeys


class TestAgentDistillTrajectoryMapper(unittest.TestCase):
    def test_gate_and_teacher_output(self):
        op = mapper.AgentDistillTrajectoryMapper(api_model="teacher")
        sample = {"query": "What is 2+2?", Fields.meta: {MetaKeys.agent_training_dataset_tier: "gold"}}
        with patch.object(mapper, "get_model") as load, patch.object(mapper, "call_llm_sync") as infer:
            meta = op.process_single(sample)[Fields.meta]
            self.assertEqual(meta[MetaKeys.agent_distilled_trajectory]["reason"], "missing_safety_gate")
            load.assert_not_called()
            meta[MetaKeys.agent_training_safety_gate] = {"ok": True}
            infer.return_value = ('{"answer": "4"}', None)
            result = op.process_single(sample)[Fields.meta][MetaKeys.agent_distilled_trajectory]

        self.assertEqual(result["answer"], "4")
        self.assertEqual(result["teacher_model"], "teacher")
        self.assertIn("What is 2+2?", infer.call_args.args[1][1]["content"])
