from types import SimpleNamespace

import pytest

from data_juicer.utils.llm_semantic_ops import call_llm_sync


@pytest.mark.parametrize(
    "fields", [{"input_tokens": 7, "output_tokens": 3}, {"prompt_tokens": 7, "completion_tokens": 3}]
)
@pytest.mark.parametrize("extra,expected", [({}, 10), ({"total_tokens": None}, 10), ({"total_tokens": 15}, 15)])
def test_chat_usage_totals_match_for_json_and_object_responses(fields, extra, expected):
    usage = {**fields, **extra}
    for response in ({"usage": usage}, usage, SimpleNamespace(usage=SimpleNamespace(**usage))):
        _, counts = call_llm_sync(lambda messages: ("yes", response), [])
        assert (counts.prompt_tokens, counts.completion_tokens, counts.total_tokens) == (7, 3, expected)


def test_missing_usage_counts_and_explicit_zero():
    for fields, expected in (
        ({}, 0),
        ({"input_tokens": 7, "output_tokens": None}, 7),
        ({"input_tokens": 7, "output_tokens": 3, "total_tokens": 0}, 0),
    ):
        _, counts = call_llm_sync(lambda messages: ("yes", {"usage": fields}), [])
        assert counts.total_tokens == expected
