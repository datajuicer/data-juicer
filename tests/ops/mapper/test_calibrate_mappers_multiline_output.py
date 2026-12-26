import unittest
from unittest.mock import MagicMock, patch

from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops

MODULE = "data_juicer.ops.mapper.calibrate_qa_mapper"
QUESTION = "How do I install it?\nPlease list the steps."
ANSWER = "Follow these steps:\n\n1. Download the archive.\n2. Unpack it.\n\n```bash\nmake install\n```"


class CalibrateMappersMultilineOutputTest(unittest.TestCase):

    def calibrate(self, op_name, *outputs, **kwargs):
        client = MagicMock(side_effect=outputs)
        rows = [{"text": "Installation guide", "query": "install?", "response": "Use make."}]
        with patch(f"{MODULE}.prepare_model", return_value="key"), patch(f"{MODULE}.get_model", return_value=client):
            [op] = load_ops([{op_name: kwargs}])
            [row] = NestedDataset.from_list(rows).map(op.process, batched=True, batch_size=1).to_list()
        return row["query"], row["response"], client.call_count

    def test_multiline_question_and_answer_are_kept(self):
        outputs = {
            "answer": f"【问题】\nHow do I install it?\n【回答】\n{ANSWER}\n",
            "question": f"【问题】\n{QUESTION}\n【回答】\nRun make install.",
            "both": f"【问题】\n{QUESTION}\n\n【回答】\n{ANSWER}",
        }
        expected = {
            "answer": ("How do I install it?", ANSWER, 1),
            "question": (QUESTION, "Run make install.", 1),
            "both": (QUESTION, ANSWER, 1),
        }
        for name, output in outputs.items():
            with self.subTest(name):
                self.assertEqual(self.calibrate("calibrate_qa_mapper", output), expected[name])

    def test_custom_pattern_keeps_multiline_answer(self):
        self.assertEqual(
            self.calibrate("calibrate_qa_mapper", f"Q: {QUESTION}\nA: {ANSWER}", output_pattern=r"Q: (.*?)\nA: (.*)"),
            (QUESTION, ANSWER, 1),
        )
        self.assertEqual(
            self.calibrate("calibrate_response_mapper", f"【回答】\n{ANSWER}", output_pattern=r"【回答】\s*(.*)"),
            ("install?", ANSWER, 1),
        )

    def test_single_line_output(self):
        output = "【问题】\nHow do I install it?\n【回答】\nRun make install."
        self.assertEqual(
            self.calibrate("calibrate_qa_mapper", output), ("How do I install it?", "Run make install.", 1)
        )

    def test_unparsable_output_is_retried_and_keeps_the_sample(self):
        output = "【问题】\nHow do I install it?\n【回答】\nRun make install."
        self.assertEqual(
            self.calibrate("calibrate_qa_mapper", "Sorry,\nI cannot help.", output),
            ("How do I install it?", "Run make install.", 2),
        )
        self.assertEqual(
            self.calibrate("calibrate_qa_mapper", *["Sorry,\nI cannot help."] * 3), ("install?", "Use make.", 3)
        )


if __name__ == "__main__":
    unittest.main()
