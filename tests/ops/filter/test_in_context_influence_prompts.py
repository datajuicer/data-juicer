# Copyright 2026 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest
from copy import deepcopy
from functools import partialmethod
from unittest.mock import Mock, patch

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.in_context_influence_filter import InContextInfluenceFilter
from data_juicer.utils.constant import Fields, StatsKeys


def _messages(query, answer):
    return [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]


class TestInContextInfluencePrompts(unittest.TestCase):
    def setUp(self):
        prepare_model = patch("data_juicer.ops.filter.llm_perplexity_filter.prepare_model")
        prepare_model.start()
        self.addCleanup(prepare_model.stop)

    def _check_task_description(self, valid_as_demo, preformatted, task_desc):
        if preformatted:
            validation = {"messages": _messages("VQ", "VA")}
            sample = {"messages": _messages("Q", "A"), Fields.stats: {}}
        else:
            validation = {"question": "VQ", "answer": "VA"}
            sample = {"question": "Q", "answer": "A", Fields.stats: {}}

        baselines, conditioned = [], []

        def loss(example, pre_example=None, rank=None):
            if pre_example is None:
                baselines.append(example["messages"])
                return 2.0
            conditioned.append((pre_example["messages"], example["messages"]))
            return 1.0

        with patch.object(InContextInfluenceFilter, "_loss", side_effect=loss):
            op = InContextInfluenceFilter(
                valid_dataset=[validation],
                task_desc=task_desc,
                valid_as_demo=valid_as_demo,
                query_template="{question}",
                response_template="{answer}",
            )
            out = op.compute_stats_single(sample)

        demo, target = _messages("VQ", "VA"), _messages("Q", "A")
        if not valid_as_demo:
            demo, target = target, demo
        prefix = [{"role": "system", "content": task_desc}] if task_desc else []
        self.assertEqual(conditioned, [(prefix + demo, target)])
        self.assertIn(target, baselines)
        self.assertEqual(out[Fields.stats][StatsKeys.in_context_influence], 2.0)
        if preformatted:
            self.assertEqual(sample["messages"], _messages("Q", "A"))
            self.assertEqual(validation["messages"], _messages("VQ", "VA"))

    test_task_templates_train_demo = partialmethod(_check_task_description, False, False, "Classify the question")
    test_task_templates_validation_demo = partialmethod(_check_task_description, True, False, "Classify the question")
    test_task_messages_train_demo = partialmethod(_check_task_description, False, True, "Classify the question")
    test_task_messages_validation_demo = partialmethod(_check_task_description, True, True, "Classify the question")
    test_no_task_templates_train_demo = partialmethod(_check_task_description, False, False, None)
    test_no_task_templates_validation_demo = partialmethod(_check_task_description, True, False, None)
    test_no_task_messages_train_demo = partialmethod(_check_task_description, False, True, None)
    test_no_task_messages_validation_demo = partialmethod(_check_task_description, True, True, None)

    def test_manual_validation_uses_the_configured_task_unless_overridden(self):
        validation = [{"messages": _messages("VQ", "VA")}]
        with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
            op = InContextInfluenceFilter(task_desc="Default", valid_as_demo=True)
            for override, expected in [(None, "Default"), ("Second", "Second")]:
                op.prepare_valid_feature(validation, task_desc=override)
                op.compute_stats_single({"text": "answer", Fields.stats: {}})
                demo = loss.call_args.kwargs["pre_example"]["messages"]
                self.assertEqual(demo, [{"role": "system", "content": expected}] + _messages("VQ", "VA"))

        self.assertEqual(validation[0]["messages"], _messages("VQ", "VA"))

    def test_existing_task_prefix_is_not_repeated(self):
        system = {"role": "system", "content": "Classify", "name": "task"}
        messages = [system] + _messages("Q", "A")
        with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
            op = InContextInfluenceFilter(task_desc="Classify", valid_dataset=[{"text": "validation"}])
            op.compute_stats_single({"messages": messages, Fields.stats: {}})
            self.assertEqual(loss.call_args.kwargs["pre_example"]["messages"], [system] + _messages("Q", "A"))
            self.assertEqual(loss.call_args.args[0]["messages"], _messages("", "validation"))

    def _check_conditioned_prompt(self, valid_as_demo, demo_systems, target_systems, expected):
        import torch

        def row(systems, query, answer):
            prefix = [{"role": "system", "content": text} for text in systems]
            return {"messages": prefix + _messages(query, answer)}

        demo = row(demo_systems, "D", "DA")
        target = row(target_systems, "Q", "A")
        valid, train = (demo, target) if valid_as_demo else (target, demo)
        before = deepcopy([valid, train])
        dataset = NestedDataset.from_list([train])

        # Exercise the real _loss concatenation, response selection and CPU masking.
        def tokenize(text, **kwargs):
            return {"input_ids": torch.arange(len(text.split())).unsqueeze(0)}

        tokenizer = Mock(side_effect=tokenize, pad_token="PAD", bos_token_id=None)
        model = Mock(device="cpu")
        model.return_value.loss = torch.tensor(1.0)
        with patch("data_juicer.ops.filter.llm_perplexity_filter.get_model", return_value=(model, tokenizer)):
            op = InContextInfluenceFilter(
                valid_dataset=[valid], task_desc="TASK", valid_as_demo=valid_as_demo, accelerator="cpu", num_proc=1
            )
            kept = op.run(dataset)

        texts = [call.args[0] for call in tokenizer.call_args_list]
        self.assertEqual(texts[-4:], [" ".join([*target_systems, "Q", "A"]), "A", expected, "A"])
        last = len(expected.split()) - 1
        self.assertEqual(model.call_args.kwargs["labels"].tolist(), [[-100] * last + [last]])
        self.assertEqual(kept[0][Fields.stats][StatsKeys.in_context_influence], 1.0)
        self.assertEqual(op.valid_feature["valid_samples"][0]["messages"], before[0]["messages"])
        self.assertEqual(dataset.to_list(), before[1:])
        self.assertEqual([valid, train], before)

    test_target_task_train_demo = partialmethod(_check_conditioned_prompt, False, [], ["TASK"], "TASK D DA Q A")
    test_target_task_validation_demo = partialmethod(_check_conditioned_prompt, True, [], ["TASK"], "TASK D DA Q A")
    test_both_tasks_train_demo = partialmethod(_check_conditioned_prompt, False, ["TASK"], ["TASK"], "TASK D DA Q A")
    test_both_tasks_validation_demo = partialmethod(
        _check_conditioned_prompt, True, ["TASK"], ["TASK"], "TASK D DA Q A"
    )
    test_other_systems_train_demo = partialmethod(
        _check_conditioned_prompt, False, ["DEMO"], ["TARGET"], "TASK DEMO D DA TARGET Q A"
    )
    test_other_systems_validation_demo = partialmethod(
        _check_conditioned_prompt, True, ["DEMO"], ["TARGET"], "TASK DEMO D DA TARGET Q A"
    )
    test_mixed_systems_train_demo = partialmethod(
        _check_conditioned_prompt, False, ["DEMO", "TASK"], ["TASK", "TARGET"], "TASK DEMO D DA TARGET Q A"
    )
    test_mixed_systems_validation_demo = partialmethod(
        _check_conditioned_prompt, True, ["DEMO", "TASK"], ["TASK", "TARGET"], "TASK DEMO D DA TARGET Q A"
    )

    def _check_null_messages(self, valid_as_demo):
        train = {"q": "Q", "a": "A", "messages": None, Fields.stats: {}}
        valid = {"q": "V", "a": "VA", "messages": None}
        with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
            op = InContextInfluenceFilter(
                valid_dataset=[valid],
                task_desc="TASK",
                query_template="{q}",
                response_template="{a}",
                valid_as_demo=valid_as_demo,
            )
            op.compute_stats_single(train)
            example = loss.call_args.kwargs["pre_example"]["messages"]
            target = loss.call_args.args[0]["messages"]
            demo, query = _messages("V", "VA"), _messages("Q", "A")
            messages = demo + query if valid_as_demo else query + demo
            self.assertEqual(example + target, [{"role": "system", "content": "TASK"}] + messages)
        self.assertIsNone(train["messages"])
        self.assertIsNone(valid["messages"])

    test_null_messages_train_demo = partialmethod(_check_null_messages, False)
    test_null_messages_validation_demo = partialmethod(_check_null_messages, True)

    def test_only_exact_leading_system_instructions_are_merged(self):
        policy = {"role": "system", "content": "TASK with extra rules"}
        task = {"role": "system", "content": "TASK", "name": "original"}
        target = [policy, task, *_messages("TASK", "A"), task, *_messages("Q2", "A2")]
        original = deepcopy(target)
        with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
            op = InContextInfluenceFilter(
                valid_dataset=[{"messages": _messages("D", "DA")}], valid_as_demo=True, task_desc="TASK"
            )
            op.compute_stats_single({"messages": target, Fields.stats: {}}, rank=2)

        self.assertEqual(loss.call_args.kwargs["pre_example"]["messages"], [task] + _messages("D", "DA"))
        self.assertEqual(loss.call_args.args[0]["messages"], [policy, *original[2:]])
        self.assertEqual(loss.call_args.kwargs["rank"], 2)
        self.assertEqual(target, original)


if __name__ == "__main__":
    unittest.main()
