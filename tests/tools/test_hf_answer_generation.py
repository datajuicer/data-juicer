from unittest.mock import Mock

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class HuggingfaceAnswerTest(DataJuicerTestCaseBase):
    def test_temperature_controls_sampling(self):
        try:
            from tools.evaluator.gpt_eval.answer_generator import HuggingfaceGenerator
        except ImportError as exc:
            self.skipTest(f"Answer generation dependencies are not installed: {exc}")

        generator = object.__new__(HuggingfaceGenerator)
        generator.tokenizer = Mock()
        generator.tokenizer.return_value.to.return_value = {}
        generator.model = Mock()
        generator.model.generate.return_value = []

        generator.generate(["Question"], max_tokens=8, temperature=0.0)
        generator.model.generate.assert_called_once_with(max_new_tokens=8, do_sample=False)

        generator.model.reset_mock()
        generator.generate(["Question"], max_tokens=8, temperature=0.7)
        generator.model.generate.assert_called_once_with(max_new_tokens=8, do_sample=True, temperature=0.7)
