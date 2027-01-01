from unittest.mock import Mock, patch

import pytest

from data_juicer.ops.filter.llm_condition_filter import LLMConditionFilter
from data_juicer.ops.mapper.llm_extract_mapper import LLMExtractMapper
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys
from data_juicer.utils.llm_semantic_ops import condition_filter_one, extract_one


def reply(content):
    return content, {"usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3}}


@pytest.mark.parametrize("failure", [RuntimeError("offline"), reply(""), reply("undecided")])
@pytest.mark.parametrize("strategy", ["direct", "cot", "few_shot", "cot_shot"])
def test_retry_recovers_a_valid_answer(strategy, failure):
    for cls, kwargs, good in (
        (LLMConditionFilter, {"condition": "is a question"}, "Answer: yes" if "cot" in strategy else "yes"),
        (LLMExtractMapper, {"output_schema": {"name": "name"}}, '{"name":"Tom"}'),
    ):
        op = cls(try_num=2, strategy=strategy, **kwargs)
        model = Mock(side_effect=[failure, reply(good)])
        sample = {"text": "Who is Tom?"}
        with patch(cls.__module__ + ".get_model", return_value=model):
            if cls is LLMConditionFilter:
                output = op.compute_stats_single(sample)[Fields.stats]
                assert output[StatsKeys.llm_condition_filter_result] is True
                usage = output[StatsKeys.llm_semantic_usage]
            else:
                output = op.process_single(sample)[Fields.meta]
                assert output[MetaKeys.llm_extract] == {"name": "Tom"}
                usage = output[MetaKeys.llm_semantic_usage]
        assert model.call_count == 2
        assert usage["total_tokens"] == (3 if isinstance(failure, Exception) else 6)


@pytest.mark.parametrize("first,expected", [("no", 1), ("N.", 1), ("maybe", 2), ("", 2)])
def test_condition_retries_only_invalid_responses(first, expected):
    op = LLMConditionFilter(condition="question", try_num=2)
    model = Mock(return_value=reply(first))
    with patch(LLMConditionFilter.__module__ + ".get_model", return_value=model):
        sample = op.compute_stats_single({"text": "Hello"})
    assert not op.process_single(sample)
    assert model.call_count == expected
    assert sample[Fields.stats][StatsKeys.llm_semantic_usage]["total_tokens"] == expected * 3


@pytest.mark.parametrize("first,expected", [('{"name":null}', 1), ('{"other":1}', 2), ("{", 2), ("", 2)])
def test_extract_distinguishes_explicit_null_from_failure(first, expected):
    op = LLMExtractMapper(output_schema={"name": "Name"}, try_num=2)
    model = Mock(return_value=reply(first))
    with patch(LLMExtractMapper.__module__ + ".get_model", return_value=model):
        meta = op.process_single({"text": "Hello"})[Fields.meta]
    assert meta[MetaKeys.llm_extract] == {"name": None}
    assert model.call_count == expected
    assert meta[MetaKeys.llm_semantic_usage]["total_tokens"] == expected * 3


def test_single_call_helpers_keep_their_fallbacks():
    for response in ("", "maybe"):
        model = Mock(return_value=response)
        assert condition_filter_one("t", "c", model)[0] is False
        assert extract_one("t", {"name": "Name"}, model)[0] == {"name": None}
        assert extract_one("t", {"name": "Name"}, model, return_record_row=True)[0].name is None


@pytest.mark.parametrize("response,expected", [('{"name":"Tom"}', "Tom"), ('["Tom"]', ["Tom"])])
def test_partial_objects_and_arrays_are_valid(response, expected):
    schema = {"name": "Name"}
    if response.startswith("{"):
        schema["age"] = "Age"
    model = Mock(return_value=reply(response))
    op = LLMExtractMapper(output_schema=schema, try_num=2)
    with patch(LLMExtractMapper.__module__ + ".get_model", return_value=model):
        meta = op.process_single({"text": "Hello"})[Fields.meta]
    assert meta[MetaKeys.llm_extract]["name"] == expected
    assert model.call_count == 1
