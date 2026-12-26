import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from loguru import logger

from data_juicer.ops.mapper.generate_qa_from_examples_mapper import \
    GenerateQAFromExamplesMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

# @unittest.skip('unknown vllm connection error')
class GenerateQAFromExamplesMapperTest(DataJuicerTestCaseBase):
    text_key = 'text'
    root_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..')

    def _run_op(self, enable_vllm=False, sampling_params=None, num_proc=1):
        op = GenerateQAFromExamplesMapper(
            seed_file=os.path.join(self.root_path, 'demos/data/demo-dataset-chatml.jsonl'),
            example_num=3,
            enable_vllm=enable_vllm,
            sampling_params=sampling_params,
        )

        from data_juicer.format.empty_formatter import EmptyFormatter
        dataset = EmptyFormatter(3, [self.text_key]).load_dataset()

        results = dataset.map(op.process, num_proc=num_proc, with_rank=True)

        for row in results:
            logger.info(row)
            self.assertIn(op.query_key, row)
            self.assertIn(op.response_key, row)

    def test(self):
        sampling_params = {'max_new_tokens': 200}
        self._run_op(sampling_params=sampling_params)

    # def test_multi_process(self):
    #     sampling_params = {'max_new_tokens': 200}
    #     self._run_op(sampling_params=sampling_params, num_proc=2)

    # def test_vllm(self):
    #     sampling_params = {'max_tokens': 200}
    #     self._run_op(enable_vllm=True, sampling_params=sampling_params)


class GeneratedTurnsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        seed = Path(directory.name, "seed.jsonl")
        seed.write_text(
            '{"messages":[{"role":"user","content":"Seed?"},{"role":"assistant","content":"Seed."}]}\n',
            encoding="utf-8",
        )
        self.op = GenerateQAFromExamplesMapper(hf_model="test-model", seed_file=str(seed), example_num=1)

    def generate(self, output):
        model = Mock(return_value=[{"generated_text": output}])
        with (
            patch("data_juicer.ops.mapper.generate_qa_from_examples_mapper.get_model", return_value=(model, None)),
            patch.object(self.op, "_max_rouge_l_score", return_value=0.1) as score,
        ):
            result = self.op.process({"id": 7})
        return result, score

    def test_only_complete_turns_reach_scoring_and_history(self):
        result, score = self.generate(
            "【问题】First?【回答】One.\n【问题】Abandoned?\n"
            "【问题】Second?【回答】Two.\n【问题】Truncated?【回答】   "
        )
        self.assertEqual(result, {"id": 7, "query": "Second?", "response": "Two.", "history": [("First?", "One.")]})
        score.assert_called_once_with([("First?", "One."), ("Second?", "Two.")], self.op.seed_qa_samples)

    def test_no_complete_turn_uses_the_existing_empty_fallback(self):
        result, score = self.generate("【问题】   【回答】No question.\n【问题】No answer?【回答】")
        self.assertEqual((result["query"], result["response"]), ("", ""))
        self.assertEqual(len(result["history"]), 0)
        score.assert_not_called()

    def test_valid_custom_pattern_keeps_both_turns(self):
        self.op.output_pattern = r"Q:(.*?)A:(.*?)(?=Q:|$)"
        result, score = self.generate("Q: First? A: One. Q: Second? A: Two.")
        self.assertEqual(result, {"id": 7, "query": "Second?", "response": "Two.", "history": [("First?", "One.")]})
        score.assert_called_once()


if __name__ == '__main__':
    unittest.main()
