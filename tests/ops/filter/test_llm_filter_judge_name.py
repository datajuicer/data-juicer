import json
from unittest.mock import patch

import pytest
import yaml

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.filter import (
    LLMAnalysisFilter,
    LLMDifficultyScoreFilter,
    LLMQualityScoreFilter,
    LLMTaskRelevanceFilter,
)
from data_juicer.utils.constant import Fields

MODULE = "data_juicer.ops.filter.llm_analysis_filter."
FILTERS = [
    (LLMAnalysisFilter, "llm_analysis_score", "llm_analysis_record", "llm_analysis_tags"),
    (LLMQualityScoreFilter, "llm_quality_score", "llm_quality_record", "llm_quality_tags"),
    (LLMDifficultyScoreFilter, "llm_difficulty_score", "llm_difficulty_record", "llm_difficulty_tags"),
    (LLMTaskRelevanceFilter, "llm_task_relevance", "llm_task_relevance_record", "llm_task_relevance_tags"),
]


@pytest.fixture
def judges():
    """Fake judges. Each maps a model name to a 1-5 score, or to None for an unusable reply."""
    scores, calls = {}, []

    def get_model(model_key, *args):
        def call(messages, **kwargs):
            calls.append(model_key)
            if scores[model_key] is None:
                return "not json"
            dims = {
                dim: scores[model_key] for op_cls, *_ in FILTERS for dim in op_cls.DEFAULT_DIM_REQUIRED_KEYS
            }
            return json.dumps({"dimension_scores": dims, "rationale": model_key, "tags": {"judge": model_key}})

        return call

    with patch(MODULE + "prepare_model", side_effect=lambda **kwargs: kwargs["model"]), patch(
        MODULE + "get_model", side_effect=get_model
    ):
        yield scores, calls


def make_op(op_cls, model, **kwargs):
    if op_cls is LLMTaskRelevanceFilter:
        kwargs["task_desc"] = "a task"
    return op_cls(api_or_hf_model=model, **kwargs)


def new_sample():
    return {"text": "hello", Fields.stats: {}}


@pytest.mark.parametrize("op_cls, score_key, record_key, tags_key", FILTERS)
def test_named_judges_keep_separate_results(judges, op_cls, score_key, record_key, tags_key):
    scores, calls = judges
    scores.update({"model-a": 5, "model-b": 1})
    op_a = make_op(op_cls, "model-a", judge_name="a")
    op_b = make_op(op_cls, "model-b", judge_name="b")

    sample = op_b.compute_stats_single(op_a.compute_stats_single(new_sample()))
    stats = sample[Fields.stats]

    assert set(stats) == {f"{key}__{name}" for key in (score_key, record_key, tags_key) for name in "ab"}
    assert stats[f"{score_key}__a"] == pytest.approx(1.0)
    assert stats[f"{score_key}__b"] == pytest.approx(0.2)
    assert json.loads(stats[f"{record_key}__b"])["rationale"] == "model-b"
    assert json.loads(stats[f"{tags_key}__a"]) == {"judge": "model-a"}
    # each judge filters by its own score
    assert op_a.process_single(sample)
    assert not op_b.process_single(sample)
    # results of the same judge are still reused
    op_b.compute_stats_single(sample)
    assert calls == ["model-a", "model-b"]


@pytest.mark.parametrize("op_cls, score_key, record_key, tags_key", FILTERS)
def test_default_keys_are_unchanged(judges, op_cls, score_key, record_key, tags_key):
    scores, calls = judges
    scores.update({"model-a": 5, "model-b": 1})
    sample = make_op(op_cls, "model-a").compute_stats_single(new_sample())
    sample = make_op(op_cls, "model-b").compute_stats_single(sample)

    assert set(sample[Fields.stats]) == {score_key, record_key, tags_key}
    assert sample[Fields.stats][score_key] == pytest.approx(1.0)
    assert calls == ["model-a"]


def test_failed_judge_does_not_affect_the_other(judges):
    scores, _ = judges
    scores.update({"model-a": None, "model-b": 4})
    sample = make_op(LLMQualityScoreFilter, "model-a", judge_name="a").compute_stats_single(new_sample())
    sample = make_op(LLMQualityScoreFilter, "model-b", judge_name="b").compute_stats_single(sample)

    assert sample[Fields.stats]["llm_quality_score__a"] == 0.0
    assert sample[Fields.stats]["llm_quality_score__b"] == pytest.approx(0.8)


@pytest.mark.parametrize("judge_name", ["", "a b", "a-b", "a.b", "a\n"])
def test_invalid_judge_name(judges, judge_name):
    with pytest.raises(ValueError, match="judge_name"):
        make_op(LLMQualityScoreFilter, "model-a", judge_name=judge_name)


def test_two_judges_from_yaml(judges, tmp_path):
    scores, _ = judges
    scores.update({"model-a": 5, "model-b": 1})
    data_path = tmp_path / "data.jsonl"
    data_path.write_text(json.dumps({"text": "hello"}) + "\n")
    names = ["llm_analysis_filter", "llm_quality_score_filter", "llm_difficulty_score_filter", "llm_task_relevance_filter"]
    process = []
    for name in names:
        for judge in "ab":
            args = {"api_or_hf_model": f"model-{judge}", "judge_name": judge, "min_score": 0, "num_proc": 1}
            if name == "llm_task_relevance_filter":
                args["task_desc"] = "a task"
            process.append({name: args})
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {"dataset_path": str(data_path), "export_path": str(tmp_path / "out" / "out.jsonl"), "process": process}
        )
    )

    ops = load_ops(init_configs(["--config", str(config_path)]).process)
    stats = NestedDataset.from_list([{"text": "hello"}]).process(ops).to_list()[0][Fields.stats]

    for _, score_key, *_ in FILTERS:
        assert stats[f"{score_key}__a"] == pytest.approx(1.0)
        assert stats[f"{score_key}__b"] == pytest.approx(0.2)
