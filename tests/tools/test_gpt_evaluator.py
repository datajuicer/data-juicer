import contextlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

ROOT = Path(__file__).resolve().parents[2]

OK_A = "review\n8,6"
OK_B = "review\n4,10"
OK_C = "review\n6,6"
ZERO = "review\n0,0"


class FakeWriter:
    def __init__(self):
        self.rows = []
        self.closed = False

    def write(self, row):
        self.rows.append(row)

    def close(self):
        self.closed = True


class GPTEvaluatorTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        spec = importlib.util.spec_from_file_location(
            "gpt_evaluator", ROOT / "tools/evaluator/gpt_eval/gpt_evaluator.py"
        )
        self.module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(self.module)
        except ImportError as e:
            self.skipTest(f"gpt_evaluator dependencies are not installed: {e}")

    def make_evaluator(self, answer_ids, baseline_ids, questions=(9, 3), result_file=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = {
            "openai_organization": None,
            "openai_api_key": "unused",
            "result_file": str(result_file or Path(tmp.name) / "out"),
        }

        def answers(ids):
            return [dict(text=str(qid), **({"question_id": qid} if qid is not None else {})) for qid in ids]

        rows = {
            "question": [{"question_id": qid} for qid in questions],
            "answer": answers(answer_ids), "baseline": answers(baseline_ids), "reviewer": [], "prompt": [],
        }
        for name, records in rows.items():
            path = Path(tmp.name) / name
            path.write_text("".join(json.dumps(record) + "\n" for record in records), encoding="utf-8")
            config[f"{name}_file"] = str(path)
        with patch.object(self.module, "openai"):
            evaluator = self.module.GPTEvaluator(config)
        self.addCleanup(evaluator.result_writer.close)
        return evaluator

    def test_large_integer_question_ids_stay_distinct(self):
        ids = [2**64, 2**64 + 1]
        ev = self.make_evaluator(ids[::-1], ids, questions=ids)
        for rows in (ev.questions, ev.answers, ev.baseline):
            self.assertEqual([row["question_id"] for row in rows], ids)

    def test_align_each_answer_set_to_question_order(self):
        ev = self.make_evaluator([3, 9], [9, 3])
        self.assertEqual([a["text"] for a in ev.answers], ["9", "3"])
        self.assertEqual([a["text"] for a in ev.baseline], ["9", "3"])
        ev = self.make_evaluator([None, None], [3, 9])
        self.assertEqual([a["text"] for a in ev.baseline], ["9", "3"])

    def test_empty_questions_fail_before_opening_the_writer(self):
        with tempfile.TemporaryDirectory() as tmp:
            result = Path(tmp) / "scores.jsonl"
            result.write_bytes(b'{"score": 8}\n')
            with self.assertRaisesRegex(ValueError, "question_file"):
                self.make_evaluator([], [], questions=[], result_file=result)
            self.assertEqual(result.read_bytes(), b'{"score": 8}\n')

    def test_ambiguous_ids_fail_before_opening_the_writer(self):
        for ids in [[9, 9], [9], [9, 2], [9, None], [None], [9, 3, 4]]:
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.make_evaluator(ids, [9, 3])
        with self.assertRaises(ValueError):
            self.make_evaluator([9, 3], [9, 9])
        with self.assertRaises(ValueError):
            self.make_evaluator([9, 3], [9, 3], questions=[9, 9])

    def run_evaluator(self, reviews):
        """Runs GPTEvaluator.run over len(reviews) // 2 questions with the judge replies given in ``reviews``."""
        n = len(reviews) // 2
        evaluator = object.__new__(self.module.GPTEvaluator)
        evaluator.questions = [{"question_id": i, "category": "general", "text": f"q{i}"} for i in range(n)]
        evaluator.answers = [{"model_id": "target", "text": f"a{i}"} for i in range(n)]
        evaluator.baseline = [{"model_id": "baseline", "text": f"b{i}"} for i in range(n)]
        evaluator.prompt_templates = {
            "general": {"system_prompt": "s", "prompt_template": "{question} {answer_1} {answer_2}", "defaults": {}}
        }
        evaluator.reviewers = {"general": {"metadata": {"temperature": 0, "max_tokens": 8, "model": "m"}}}
        evaluator.worker_num = 1
        evaluator.max_retry = 1
        evaluator.debug = False
        evaluator.result_writer = FakeWriter()

        out = io.StringIO()
        with patch.object(self.module, "Pool") as pool, contextlib.redirect_stdout(out):
            worker = pool.return_value.__enter__.return_value
            worker.map.return_value = list(reviews)
            evaluator.run()
        pool.assert_called_once_with(processes=1)
        self.assertEqual(len(worker.map.call_args.args[1]), len(reviews))
        rows = evaluator.result_writer.rows
        per_question = [r for r in rows if "question_id" in r]
        summary = [r for r in rows if "question_id" not in r]
        return per_question, summary, out.getvalue()

    def test_scored_comparisons_are_averaged(self):
        _, summary, _ = self.run_evaluator([OK_A, OK_B, OK_C, OK_C])
        self.assertEqual(summary, [{"target": 7.5, "baseline": 5.5}])

    def test_failed_comparison_count_is_printed(self):
        _, _, out = self.run_evaluator([OK_A, OK_B, OK_C, OK_C])
        self.assertIn("Failed comparisons (left out of the averages): 0/2", out)

    def test_genuine_zero_scores_are_still_counted(self):
        _, summary, _ = self.run_evaluator([OK_A, OK_B, ZERO, ZERO])
        self.assertEqual(summary, [{"target": 4.5, "baseline": 2.5}])

    def test_failed_judge_call_is_left_out_and_counted(self):
        _, summary, out = self.run_evaluator([OK_A, OK_B, "error", OK_C])
        self.assertEqual(summary, [{"target": 9.0, "baseline": 5.0}])
        self.assertIn("1/2", out)

    def test_unparseable_reply_is_left_out_and_counted(self):
        _, summary, out = self.run_evaluator([OK_A, OK_B, "no scores here", OK_C])
        self.assertEqual(summary, [{"target": 9.0, "baseline": 5.0}])
        self.assertIn("1/2", out)

    def test_failed_comparison_keeps_a_null_score_in_the_rows(self):
        rows, _, _ = self.run_evaluator([OK_A, OK_B, "error", OK_C])
        self.assertEqual(rows[0]["score1"], [8.0, 6.0])
        self.assertIsNone(rows[1]["score1"])
        self.assertEqual(rows[1]["score2"], [6.0, 6.0])

    def test_all_comparisons_failed_reports_no_averages(self):
        rows, summary, out = self.run_evaluator(["error", "error", "error", "error"])
        self.assertEqual(summary, [])
        self.assertEqual(len(rows), 2)
        self.assertIn("2/2", out)


if __name__ == "__main__":
    unittest.main()
