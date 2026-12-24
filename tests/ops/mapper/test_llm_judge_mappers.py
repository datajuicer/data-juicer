import json
from unittest.mock import patch

import pytest
import yaml

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.filter import LLMDifficultyScoreFilter, LLMQualityScoreFilter
from data_juicer.ops.mapper import LLMJudgeAggregateMapper, LLMJudgeArbitrationMapper
from data_juicer.utils.constant import Fields, MetaKeys

MODULE = "data_juicer.ops.filter.llm_analysis_filter."
KEYS = ["score_a", "score_b", "score_c"]


def make_sample(*scores):
    return {"text": "hello", Fields.stats: dict(zip(KEYS, scores)), Fields.meta: {}}


def aggregate(*scores, **kwargs):
    op = LLMJudgeAggregateMapper(score_keys=KEYS[: len(scores)], **kwargs)
    return op.process_single(make_sample(*scores))[Fields.meta][MetaKeys.llm_judge_verdict]


@pytest.fixture
def judge():
    """A fake third judge. Set reply to a 1-5 score or a raw string."""
    state = {"reply": 5, "calls": []}

    def get_model(model_key, *args):
        def call(messages, **kwargs):
            state["calls"].append((model_key, messages, kwargs))
            if isinstance(state["reply"], str):
                return state["reply"]
            dims = LLMQualityScoreFilter.DEFAULT_DIM_REQUIRED_KEYS + LLMDifficultyScoreFilter.DEFAULT_DIM_REQUIRED_KEYS
            return json.dumps({"dimension_scores": {dim: state["reply"] for dim in dims}})

        return call

    with patch(MODULE + "prepare_model", side_effect=lambda **kwargs: kwargs["model"]), patch(
        MODULE + "get_model", side_effect=get_model
    ):
        yield state


@pytest.mark.parametrize(
    "scores, status, score, spread",
    [
        ((1.0, 0.8), "agreed", 0.9, 0.2),
        ((1.0, 0.2), "disagreed", 0.0, 0.8),
        # 0.6 - 0.2 is slightly below 0.4 in floating point
        ((0.6, 0.2), "disagreed", 0.0, 0.4),
    ],
)
def test_mean(scores, status, score, spread):
    verdict = aggregate(*scores)
    assert verdict["status"] == status
    assert verdict["score"] == pytest.approx(score)
    assert verdict["spread"] == pytest.approx(spread)
    assert verdict["num_valid"] == 2


def test_median():
    assert aggregate(0.8, 0.6, 0.6, strategy="median")["score"] == pytest.approx(0.6)


@pytest.mark.parametrize(
    "scores, status, score",
    [
        ((0.8, 1.0, 0.2), "agreed", 0.9),
        ((0.2, 0.4, 1.0), "agreed", 0.3),
        ((0.8, 0.6), "disagreed", 0.0),
        ((0.6, 0.2), "agreed", 0.4),
    ],
)
def test_majority(scores, status, score):
    verdict = aggregate(*scores, strategy="majority", pass_score=0.8)
    assert verdict["status"] == status
    assert verdict["score"] == pytest.approx(score)


@pytest.mark.parametrize("failed", [0.0, None, 2.0])
def test_failed_judge_is_left_out(failed):
    verdict = aggregate(failed, 0.8)
    assert verdict == {"score": 0.0, "status": "insufficient", "num_valid": 1, "spread": 0.0}

    verdict = aggregate(failed, 0.8, 1.0)
    assert verdict["status"] == "agreed"
    assert verdict["score"] == pytest.approx(0.9)
    assert verdict["num_valid"] == 2


def test_all_judges_failed():
    assert aggregate(0.0, 0.0) == {"score": 0.0, "status": "insufficient", "num_valid": 0, "spread": 0.0}


def test_missing_score_key():
    op = LLMJudgeAggregateMapper(score_keys=["score_a", "typo"])
    with pytest.raises(KeyError, match="typo"):
        op.process_single(make_sample(1.0, 1.0))


@pytest.mark.parametrize("overwrite, status", [(False, "arbitrated"), (True, "agreed")])
def test_existing_verdict(overwrite, status):
    sample = make_sample(1.0, 1.0)
    sample[Fields.meta][MetaKeys.llm_judge_verdict] = {"status": "arbitrated"}
    op = LLMJudgeAggregateMapper(score_keys=KEYS[:2], overwrite=overwrite)
    assert op.process_single(sample)[Fields.meta][MetaKeys.llm_judge_verdict]["status"] == status


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"score_keys": ["a"]},
        {"score_keys": ["a", "a"]},
        {"score_keys": ["a", "b"], "strategy": "max"},
        {"score_keys": ["a", "b"], "strategy": "majority"},
        {"score_keys": ["a", "b"], "disagreement_threshold": 0},
        {"score_keys": ["a", "b"], "min_valid": 1},
        {"score_keys": ["a", "b"], "min_valid": 3},
    ],
)
def test_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        LLMJudgeAggregateMapper(**kwargs)


def arbitrate(scores, **kwargs):
    sample = LLMJudgeAggregateMapper(score_keys=KEYS[:2]).process_single(make_sample(*scores))
    before = dict(sample[Fields.meta][MetaKeys.llm_judge_verdict])
    op = LLMJudgeArbitrationMapper(api_model="model-c", **kwargs)
    return before, op.process_single(sample)[Fields.meta][MetaKeys.llm_judge_verdict]


@pytest.mark.parametrize("scores", [(1.0, 0.8), (0.0, 0.8)])
def test_no_call_without_disagreement(judge, scores):
    before, after = arbitrate(scores)
    assert after == before
    assert judge["calls"] == []


@pytest.mark.parametrize(
    "score_filter, op_cls",
    [("llm_quality_score_filter", LLMQualityScoreFilter), ("llm_difficulty_score_filter", LLMDifficultyScoreFilter)],
)
def test_arbitration(judge, score_filter, op_cls):
    judge["reply"] = 4
    before, after = arbitrate(
        (1.0, 0.2), score_filter=score_filter, sampling_params={"reasoning_effort": "high"}
    )
    assert after == {**before, "score": pytest.approx(0.8), "status": "arbitrated"}
    ((model, messages, kwargs),) = judge["calls"]
    assert model == "model-c"
    assert kwargs == {"reasoning_effort": "high"}
    assert messages[0]["content"] == op_cls.DEFAULT_SYSTEM_PROMPT
    # the judge sees only the sample, not the earlier scores
    assert messages[1]["content"] == op_cls.DEFAULT_INPUT_TEMPLATE.format(data="**Text**\nhello")


def test_failed_arbitration_keeps_disagreement(judge):
    judge["reply"] = "not json"
    before, after = arbitrate((1.0, 0.2), try_num=2)
    assert after == before
    assert len(judge["calls"]) == 2


def test_arbitration_errors(judge):
    with pytest.raises(ValueError, match="score_filter"):
        LLMJudgeArbitrationMapper(score_filter="llm_task_relevance_filter")
    with pytest.raises(KeyError, match="llm_judge_aggregate_mapper"):
        LLMJudgeArbitrationMapper().process_single(make_sample(1.0, 0.2))


def test_from_yaml(judge, tmp_path):
    rows = [(1.0, 0.8), (1.0, 0.2), (0.0, 0.8)]
    data_path = tmp_path / "data.jsonl"
    data_path.write_text(json.dumps({"text": "hello"}) + "\n")
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "dataset_path": str(data_path),
                "export_path": str(tmp_path / "out" / "out.jsonl"),
                "process": [
                    {"llm_judge_aggregate_mapper": {"score_keys": KEYS[:2], "num_proc": 1}},
                    {"llm_judge_arbitration_mapper": {"api_model": "model-c", "num_proc": 1}},
                    {
                        "general_field_filter": {
                            "filter_condition": "__dj__meta__.llm_judge_verdict.status != 'insufficient'",
                            "num_proc": 1,
                        }
                    },
                ],
            }
        )
    )
    ops = load_ops(init_configs(["--config", str(config_path)]).process)
    dataset = NestedDataset.from_list([{"text": "hello", Fields.stats: dict(zip(KEYS, row))} for row in rows])

    verdicts = [row[Fields.meta][MetaKeys.llm_judge_verdict] for row in dataset.process(ops).to_list()]

    assert [v["status"] for v in verdicts] == ["agreed", "arbitrated"]
    assert [v["score"] for v in verdicts] == pytest.approx([0.9, 1.0])
