"""Unit tests for llm_semantic_ops (RecordRow, RecordBatch, LLMCallUsage, prompts)."""

import json
import unittest

from data_juicer.ops.filter.llm_condition_filter import LLMConditionFilter
from data_juicer.ops.mapper.llm_extract_mapper import LLMExtractMapper
from data_juicer.utils.llm_semantic_ops import (
    LLMCallUsage,
    RecordRow,
    condition_filter_one,
    extract_one,
    get_condition_prompt,
    get_extract_prompt,
    record_batch_from_dicts,
    record_batch_to_dicts,
    InferenceStrategy,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestLLMCallUsage(DataJuicerTestCaseBase):
    def test_to_dict(self):
        u = LLMCallUsage(
            prompt_tokens=10, completion_tokens=5, total_tokens=15
        )
        d = u.to_dict()
        self.assertEqual(d["prompt_tokens"], 10)
        self.assertEqual(d["completion_tokens"], 5)
        self.assertEqual(d["total_tokens"], 15)
        self.assertNotIn("cost_estimate", d)

    def test_to_dict_with_cost(self):
        u = LLMCallUsage(
            prompt_tokens=10, completion_tokens=5, cost_estimate=0.001
        )
        d = u.to_dict()
        self.assertEqual(d["cost_estimate"], 0.001)

    def test_from_dict(self):
        d = {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": 28}
        u = LLMCallUsage.from_dict(d)
        self.assertEqual(u.prompt_tokens, 20)
        self.assertEqual(u.completion_tokens, 8)
        self.assertEqual(u.total_tokens, 28)

    def test_from_dict_partial(self):
        u = LLMCallUsage.from_dict({})
        self.assertEqual(u.prompt_tokens, 0)
        self.assertEqual(u.completion_tokens, 0)
        self.assertEqual(u.total_tokens, 0)


class TestRecordRowAndBatch(DataJuicerTestCaseBase):
    def test_record_row_from_dict(self):
        d = {"topic": "sports", "sentiment": "positive"}
        row = RecordRow.from_schema_dict(d)
        self.assertEqual(row.topic, "sports")
        self.assertEqual(row.sentiment, "positive")
        self.assertEqual(row.to_dict(), d)

    def test_record_row_from_schema_dict_restricts_keys(self):
        d = {"topic": "tech", "sentiment": "neutral", "extra": "ignored"}
        row = RecordRow.from_schema_dict(
            d, schema_keys=["topic", "sentiment"]
        )
        out = row.to_dict()
        self.assertIn("topic", out)
        self.assertIn("sentiment", out)
        self.assertNotIn("extra", out)

    def test_record_batch_roundtrip(self):
        items = [
            {"topic": "a", "sentiment": "pos"},
            {"topic": "b", "sentiment": "neg"},
        ]
        batch = record_batch_from_dicts(
            items, schema_keys=["topic", "sentiment"]
        )
        self.assertEqual(len(batch), 2)
        self.assertIsInstance(batch[0], RecordRow)
        back = record_batch_to_dicts(batch)
        self.assertEqual(back, items)


class TestPrompts(DataJuicerTestCaseBase):
    def test_get_extract_prompt_direct(self):
        text = "Hello world."
        schema = {"topic": "Main topic.", "label": "One label."}
        prompt = get_extract_prompt(
            text, schema, strategy=InferenceStrategy.DIRECT
        )
        self.assertIn("Hello world.", prompt)
        self.assertIn("topic", prompt)
        self.assertIn("label", prompt)
        self.assertIn("Main topic.", prompt)

    def test_get_extract_prompt_with_grounding(self):
        text = "Content."
        schema = {"k": "Instruction."}
        prompt = get_extract_prompt(
            text,
            schema,
            knowledge_grounding="Background info.",
        )
        self.assertIn("Background", prompt)
        self.assertIn("Content.", prompt)

    def test_get_condition_prompt(self):
        prompt = get_condition_prompt("Some text.", "Contains a question.")
        self.assertIn("Some text.", prompt)
        self.assertIn("Contains a question.", prompt)
        self.assertIn("yes or no", prompt.lower())

    def test_prompt_strategy_variants_include_examples_and_reasoning(self):
        schema = {"answer": "Extract the answer."}
        examples = "Input: A\nOutput: {\"answer\": \"A\"}"

        cot = get_extract_prompt("B", schema, strategy=InferenceStrategy.COT)
        few = get_extract_prompt("B", schema, strategy=InferenceStrategy.FEW_SHOT, examples=examples)
        cot_shot = get_condition_prompt(
            "B",
            "is a letter",
            strategy=InferenceStrategy.COT_SHOT,
            examples="B -> yes",
            knowledge_grounding="Only uppercase letters count.",
        )

        self.assertIn("think step by step", cot.lower())
        self.assertIn(examples, few)
        self.assertIn("Background", cot_shot)
        self.assertIn("B -> yes", cot_shot)

    def test_string_strategies_match_enum(self):
        for strategy in InferenceStrategy:
            for value in (strategy.value, strategy.name):
                with self.subTest(value=value):
                    self.assertEqual(
                        get_extract_prompt("t", {"k": "i"}, strategy=value, examples="ex"),
                        get_extract_prompt("t", {"k": "i"}, strategy=strategy, examples="ex"),
                    )
                    self.assertEqual(
                        get_condition_prompt("t", "c", strategy=value, examples="ex"),
                        get_condition_prompt("t", "c", strategy=strategy, examples="ex"),
                    )

    def test_ops_convert_string_strategy(self):
        extract_args = {"input_keys": ["text"], "output_schema": {"k": "i"}}
        for op_cls, args in [(LLMConditionFilter, {}), (LLMExtractMapper, extract_args)]:
            with self.subTest(op=op_cls.__name__):
                op = op_cls(strategy="cot_shot", **args)
                self.assertIs(op.strategy, InferenceStrategy.COT_SHOT)
                self.assertIsNone(op_cls(**args).strategy)
                with self.assertRaises(ValueError):
                    op_cls(strategy="unknown", **args)


class TestConditionAnswer(DataJuicerTestCaseBase):
    def _run(self, reply, strategy):
        messages = []

        def model(msgs, **kwargs):
            messages.extend(msgs)
            return reply

        result, _ = condition_filter_one("t", "c", model, strategy=strategy)
        return result, messages

    def test_reasoning_before_final_answer(self):
        cases = [
            ("It asks for help, so it is a question.\nAnswer: yes", True),
            ("It asks for help. **Answer:** Yes.", True),
            ("Yes, it looks like a question at first, but it is not.\nAnswer: no", False),
            ("Answer: yes would need a question. There is none.\nAnswer: no", False),
            ("yes", True),
            ("no", False),
        ]
        for strategy in ("cot", "cot_shot"):
            for reply, expected in cases:
                with self.subTest(strategy=strategy, reply=reply):
                    result, messages = self._run(reply, strategy)
                    self.assertIs(result, expected)
                    for message in messages:
                        self.assertIn("Answer: yes", message["content"])
                        self.assertNotIn("nothing else", message["content"])

    def test_direct_answers_are_unchanged(self):
        for strategy in (None, "direct", "few_shot"):
            for reply, expected in [("Yes.", True), ("y", True), ("no", False), ("Answer: yes", False)]:
                with self.subTest(strategy=strategy, reply=reply):
                    result, messages = self._run(reply, strategy)
                    self.assertIs(result, expected)
                    self.assertIn("nothing else", messages[0]["content"])


class TestExtractAnswer(DataJuicerTestCaseBase):
    def _extract(self, reply, keys, strategy):
        result, _ = extract_one("t", {k: "i" for k in keys}, lambda msgs, **kwargs: reply, strategy=strategy)
        return result

    def test_reasoning_before_result(self):
        expected = {"name": "Tom", "langs": ["py", "go"]}
        result = json.dumps(expected)
        replies = [
            result,
            f"The name is Tom.\n```json\n{result}\n```",
            f'The languages are ["py", "go"].\n{result}',
            f"As stated in [1], {{name}} is Tom.\n{result}",
            f'Draft: {{"name": "To", "langs": []}}\nFinal: {result}',
            f"{result}\nThe braces {{}} are not part of it.",
        ]
        for strategy in ("cot", "cot_shot"):
            for reply in replies:
                with self.subTest(strategy=strategy, reply=reply):
                    self.assertEqual(self._extract(reply, ["name", "langs"], strategy), expected)

    def test_single_key(self):
        cases = [
            ('As stated in [1], the name is Tom.\n{"name": "Tom"}', "Tom"),
            ('["Tom", "Ann"]', ["Tom", "Ann"]),
            ('[{"name": "Tom"}, {"name": "Ann"}]', [{"name": "Tom"}, {"name": "Ann"}]),
        ]
        for reply, expected in cases:
            with self.subTest(reply=reply):
                self.assertEqual(self._extract(reply, ["name"], "cot"), {"name": expected})

    def test_incomplete_results(self):
        keys = ["name", "langs"]
        for reply, name in [('The name is Tom.\n{"name": "Tom"}', "Tom"), ("I cannot tell.", None)]:
            with self.subTest(reply=reply):
                self.assertEqual(self._extract(reply, keys, "cot"), {"name": name, "langs": None})


if __name__ == "__main__":
    unittest.main()
