import unittest

from data_juicer.ops.filter.llm_task_relevance_filter import LLMTaskRelevanceFilter
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class LLMTaskRelevanceFilterInitTest(DataJuicerTestCaseBase):
    """Construction tests that do not call any model API."""

    def test_only_task_desc(self):
        op = LLMTaskRelevanceFilter(api_or_hf_model="gpt-4o", task_desc="Solve math problems.")
        self.assertTrue(op.valid_feature_ready)
        self.assertIn("# Task Description\nSolve math problems.", op.valid_feature["valid_info"])
        self.assertNotIn("# Validation Data", op.valid_feature["valid_info"])

    def test_only_valid_dataset(self):
        op = LLMTaskRelevanceFilter(api_or_hf_model="gpt-4o", valid_dataset=[{"text": "1+1=2"}])
        self.assertTrue(op.valid_feature_ready)
        self.assertIn("# Validation Data", op.valid_feature["valid_info"])
        self.assertNotIn("# Task Description", op.valid_feature["valid_info"])

    def test_backend_selection(self):
        for is_hf_model, loader in [(False, "prepare_api_model"), (True, "prepare_huggingface_model")]:
            with self.subTest(is_hf_model=is_hf_model):
                op = LLMTaskRelevanceFilter(
                    api_or_hf_model="fake", is_hf_model=is_hf_model, task_desc="Solve math problems."
                )
                self.assertEqual(op.is_hf_model, is_hf_model)
                self.assertEqual(op.max_score, 1.0)
                self.assertEqual(op.model_key.func.__name__, loader)


if __name__ == "__main__":
    unittest.main()
