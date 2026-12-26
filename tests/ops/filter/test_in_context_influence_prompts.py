# Copyright 2026 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from copy import deepcopy
from unittest.mock import Mock, patch

import pytest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.in_context_influence_filter import InContextInfluenceFilter
from data_juicer.utils.constant import Fields, StatsKeys


@pytest.fixture(autouse=True)
def no_model():
    with patch("data_juicer.ops.filter.llm_perplexity_filter.prepare_model"):
        yield


def _messages(query, answer):
    return [{"role": "user", "content": query}, {"role": "assistant", "content": answer}]


@pytest.mark.parametrize("valid_as_demo", [False, True])
@pytest.mark.parametrize("preformatted", [False, True])
@pytest.mark.parametrize("task_desc", ["Classify the question", None])
def test_task_description_precedes_the_demo_only(valid_as_demo, preformatted, task_desc):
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
    assert conditioned == [(prefix + demo, target)]
    assert target in baselines
    assert out[Fields.stats][StatsKeys.in_context_influence] == 2.0
    if preformatted:
        assert sample["messages"] == _messages("Q", "A")
        assert validation["messages"] == _messages("VQ", "VA")


def test_manual_validation_uses_the_configured_task_unless_overridden():
    validation = [{"messages": _messages("VQ", "VA")}]
    with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
        op = InContextInfluenceFilter(task_desc="Default", valid_as_demo=True)
        for override, expected in [(None, "Default"), ("Second", "Second")]:
            op.prepare_valid_feature(validation, task_desc=override)
            op.compute_stats_single({"text": "answer", Fields.stats: {}})
            demo = loss.call_args.kwargs["pre_example"]["messages"]
            assert demo == [{"role": "system", "content": expected}] + _messages("VQ", "VA")

    assert validation[0]["messages"] == _messages("VQ", "VA")


def test_existing_task_prefix_is_not_repeated():
    system = {"role": "system", "content": "Classify", "name": "task"}
    messages = [system] + _messages("Q", "A")
    with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
        op = InContextInfluenceFilter(task_desc="Classify", valid_dataset=[{"text": "validation"}])
        op.compute_stats_single({"messages": messages, Fields.stats: {}})
        assert loss.call_args.kwargs["pre_example"]["messages"] == [system] + _messages("Q", "A")
        assert loss.call_args.args[0]["messages"] == _messages("", "validation")


@pytest.mark.parametrize("valid_as_demo", [False, True])
@pytest.mark.parametrize(
    "demo_systems,target_systems,expected",
    [
        ([], ["TASK"], "TASK D DA Q A"),
        (["TASK"], ["TASK"], "TASK D DA Q A"),
        (["DEMO"], ["TARGET"], "TASK DEMO D DA TARGET Q A"),
        (["DEMO", "TASK"], ["TASK", "TARGET"], "TASK DEMO D DA TARGET Q A"),
    ],
)
def test_conditioned_prompt_and_unmodified_baseline(valid_as_demo, demo_systems, target_systems, expected):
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
    assert texts[-4:] == [" ".join([*target_systems, "Q", "A"]), "A", expected, "A"]
    last = len(expected.split()) - 1
    assert model.call_args.kwargs["labels"].tolist() == [[-100] * last + [last]]
    assert kept[0][Fields.stats][StatsKeys.in_context_influence] == 1.0
    assert op.valid_feature["valid_samples"][0]["messages"] == before[0]["messages"]
    assert dataset.to_list() == before[1:]
    assert [valid, train] == before


@pytest.mark.parametrize("valid_as_demo", [False, True])
def test_null_messages_use_template_fields_without_changing_the_row(valid_as_demo):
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
        assert example + target == [{"role": "system", "content": "TASK"}] + messages
    assert train["messages"] is None and valid["messages"] is None


def test_only_exact_leading_system_instructions_are_merged():
    policy = {"role": "system", "content": "TASK with extra rules"}
    task = {"role": "system", "content": "TASK", "name": "original"}
    target = [policy, task, *_messages("TASK", "A"), task, *_messages("Q2", "A2")]
    original = deepcopy(target)
    with patch.object(InContextInfluenceFilter, "_loss", return_value=1.0) as loss:
        op = InContextInfluenceFilter(
            valid_dataset=[{"messages": _messages("D", "DA")}], valid_as_demo=True, task_desc="TASK"
        )
        op.compute_stats_single({"messages": target, Fields.stats: {}}, rank=2)

    assert loss.call_args.kwargs["pre_example"]["messages"] == [task] + _messages("D", "DA")
    assert loss.call_args.args[0]["messages"] == [policy, *original[2:]]
    assert loss.call_args.kwargs["rank"] == 2
    assert target == original
