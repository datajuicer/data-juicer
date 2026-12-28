import json
from copy import deepcopy
from io import StringIO
from unittest.mock import Mock, patch

import pyarrow as pa
import pytest
from loguru import logger

from data_juicer.config import init_configs
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import ScaffoldQuestionMapper
from data_juicer.ops.mapper.scaffold_question_mapper import _create_client

SAMPLE = {
    "question": "There are 3 boxes of 4 beads. After giving away 5 beads, how many remain?",
    "options": ["7", "12", "17"],
    "answer": 0,
}
STEPS = [
    {
        "level": 1,
        "kind": "retrieve",
        "question": "How many boxes are there?",
        "options": ["4", "3"],
        "answer": 1,
        "evidence": "3 boxes",
    },
    {
        "level": 2,
        "kind": "local_operation",
        "question": "How many beads were there initially?",
        "options": ["12", "7"],
        "answer": 0,
        "evidence": "3 boxes of 4 beads",
    },
]
CHECKS = dict(unique=True, grounded=True, simpler=True, prerequisite=True, independent=True, no_hints=True)
REVIEW = {
    "answer": 0,
    "unique": True,
    "progressive": True,
    "steps": [dict(CHECKS, level=1, answer=1), dict(CHECKS, level=2, answer=0)],
}
PROPOSAL = json.dumps({"steps": STEPS})


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    client = Mock(side_effect=[PROPOSAL, json.dumps(REVIEW)])
    with patch("data_juicer.ops.mapper.scaffold_question_mapper.get_model", return_value=client):
        yield client


def payloads(chat):
    return [json.loads(call.args[0][-1]["content"]) for call in chat.call_args_list]


def test_registered_mapper_and_blind_review(chat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "input.jsonl").write_text(json.dumps(SAMPLE) + "\n")
    path = tmp_path / "recipe.yaml"
    path.write_text(
        "dataset_path: ./input.jsonl\ntext_keys: question\n"
        "process:\n  - scaffold_question_mapper:\n      api_model: writer\n      review_model: judge\n"
    )
    (op,) = load_ops(init_configs(["--config", str(path)], load_configs_only=True).process)
    assert op.generator != op.reviewer
    row = dict(deepcopy(SAMPLE), internal="not shared", context="not selected")
    result = op.process(row)
    assert result["scaffold_status"] == "accepted"
    assert result["scaffold_steps"] == [{k: v for k, v in s.items() if k != "evidence"} for s in STEPS]
    assert result["question"] == row["question"] and "scaffold_steps" not in row
    generation, review = payloads(chat)
    assert generation == {"question": SAMPLE["question"], "options": SAMPLE["options"]}
    assert review == {
        **generation,
        "steps": [{k: s[k] for k in ("level", "kind", "question", "options")} for s in STEPS],
    }
    assert all(len(call.args[0]) == 2 for call in chat.call_args_list)


def test_custom_keys_and_context(chat):
    op = ScaffoldQuestionMapper(
        "writer", question_key="q", options_key="o", answer_key="a", context_key="passage", output_key="steps"
    )
    row = {"q": "How many remain?", "o": {"id1": "7", "id2": "12"}, "a": "id1", "passage": SAMPLE["question"]}
    assert len(op.process(row)["steps"]) == 2
    assert payloads(chat)[0] == {"question": row["q"], "options": ["7", "12"], "context": row["passage"]}


def test_four_levels_and_no_extra_fields(chat):
    steps = [
        STEPS[0],
        dict(STEPS[0], level=2, question="How many beads are given away?", options=["3", "5"], evidence="5 beads"),
        dict(STEPS[0], level=3, kind="interpret", question="What does 4 count?", options=["Boxes", "Beads per box"]),
        dict(STEPS[1], level=4, comment="discard this field"),
    ]
    checks = [dict(CHECKS, level=s["level"], answer=s["answer"]) for s in steps]
    chat.side_effect = [json.dumps({"steps": steps}), json.dumps(dict(REVIEW, steps=checks))]
    result = ScaffoldQuestionMapper("writer").process(SAMPLE)
    assert [s["level"] for s in result["scaffold_steps"]] == [1, 2, 3, 4]
    assert "discard this field" not in str(payloads(chat)) + str(result)


@pytest.mark.parametrize(
    "change",
    [
        {"level": True},
        {"kind": "interpret"},
        {"answer": False},
        {"answer": 2},
        {"question": SAMPLE["question"]},
        {"question": STEPS[1]["question"]},
        {"options": ["50%", "0.5"]},
        {"options": ["A", None]},
        {"evidence": "not in the question"},
    ],
)
def test_invalid_proposal_never_reaches_reviewer(chat, change):
    chat.side_effect = [json.dumps({"steps": [{**STEPS[0], **change}, STEPS[1]]})]
    result = ScaffoldQuestionMapper("writer", max_attempts=1).process(SAMPLE)
    assert result["scaffold_status"] == "rejected" and result["scaffold_steps"] == []
    assert chat.call_count == 1


@pytest.mark.parametrize("steps", [[], [STEPS[0]], STEPS * 3, "bad"])
def test_step_count(chat, steps):
    chat.side_effect = [json.dumps({"steps": steps})]
    assert ScaffoldQuestionMapper("writer", max_attempts=1).process(SAMPLE)["scaffold_status"] == "rejected"
    assert chat.call_count == 1


@pytest.mark.parametrize(
    "change", [{"answer": 1}, {"answer": False}, {"unique": False}, {"steps": []}, {"progressive": False}]
)
def test_incomplete_or_conflicting_review(chat, change):
    chat.side_effect = [PROPOSAL, json.dumps({**REVIEW, **change})]
    result = ScaffoldQuestionMapper("writer", max_attempts=1).process(SAMPLE)
    assert result["scaffold_steps"] == [] and result["scaffold_status"] == "rejected"


@pytest.mark.parametrize("field", [*CHECKS, "answer", "level"])
def test_failed_step_triggers_sanitized_repair(chat, field):
    bad = deepcopy(REVIEW)
    bad["steps"][0][field] = False
    bad["details"] = "untrusted reviewer text"
    chat.side_effect = [PROPOSAL, json.dumps(bad), PROPOSAL, json.dumps(REVIEW)]
    result = ScaffoldQuestionMapper("writer").process(SAMPLE)
    assert result["scaffold_status"] == "accepted"
    first, _, repair, _ = payloads(chat)
    assert repair.pop("feedback").startswith("Step 1:" if field != "level" else "Review steps")
    assert first == repair
    assert "untrusted reviewer text" not in str(chat.call_args_list)


def test_retries_are_bounded_and_original_mismatch_stops_early(chat):
    chat.side_effect = ["{}"] * 3
    assert ScaffoldQuestionMapper("writer").process(SAMPLE)["scaffold_status"] == "rejected"
    assert chat.call_count == 3
    chat.reset_mock()
    chat.side_effect = [PROPOSAL, json.dumps({**REVIEW, "answer": 1})]
    assert ScaffoldQuestionMapper("writer").process(SAMPLE)["scaffold_status"] == "rejected"
    assert chat.call_count == 2


def test_arrow_empty_and_accepted_steps_have_same_schema(chat):
    op = ScaffoldQuestionMapper("writer")
    empty = op.process(pa.Table.from_pylist([{**SAMPLE, "answer": -1}]))
    valid = op.process(pa.Table.from_pylist([SAMPLE]))
    combined = pa.concat_tables([empty, valid]).to_pylist()
    assert [row["scaffold_status"] for row in combined] == ["skipped", "accepted"]
    assert combined[0]["scaffold_steps"] == []
    assert len(combined[1]["scaffold_steps"]) == 2


def test_input_and_column_guards(chat):
    with pytest.raises(ValueError, match="distinct"):
        ScaffoldQuestionMapper("writer", context_key="answer")
    with pytest.raises(ValueError, match="already exist"):
        ScaffoldQuestionMapper("writer").process({**SAMPLE, "scaffold_steps": []})
    with pytest.raises(ValueError, match="max_attempts"):
        ScaffoldQuestionMapper("writer", max_attempts=4)
    for change in ({"question": ""}, {"answer": True}, {"answer": -1}, {"options": ["x", "x"]}):
        assert ScaffoldQuestionMapper("writer").process({**SAMPLE, **change})["scaffold_status"] == "skipped"
    chat.assert_not_called()


@pytest.mark.parametrize(
    "url,allow",
    [("", False), ("https://example.invalid", False), ("http://example.invalid", True), ("https://u@host", True)],
)
def test_unapproved_endpoints_blocked(chat, monkeypatch, url, allow):
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        ScaffoldQuestionMapper("writer", allow_remote=allow).process(SAMPLE)
    chat.assert_not_called()


def test_remote_requires_opt_in(chat, monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    assert ScaffoldQuestionMapper("writer", allow_remote=True).process(SAMPLE)["scaffold_status"] == "accepted"


def test_http_client_blocks_redirects_and_environment_proxies():
    factory = Mock()
    _create_client(factory, device="cpu")
    with factory.call_args.kwargs["http_client"] as client:
        assert not client.trust_env and not client.follow_redirects


def test_client_initialization_failure_is_redacted(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    with patch("data_juicer.ops.mapper.scaffold_question_mapper.get_model", side_effect=RuntimeError("private detail")):
        result = ScaffoldQuestionMapper("writer").process(SAMPLE)
    assert result == {**SAMPLE, "scaffold_steps": [], "scaffold_status": "error"}


@pytest.mark.parametrize("responses", [["invalid JSON"], [PROPOSAL, RuntimeError("private detail")]])
def test_failure_does_not_log_or_export_private_errors(chat, responses):
    chat.side_effect = responses
    logs = StringIO()
    sink = logger.add(logs)
    try:
        result = ScaffoldQuestionMapper("writer", skip_op_error=True).process(SAMPLE)
    finally:
        logger.remove(sink)
    assert "private detail" not in logs.getvalue()
    assert result == {**SAMPLE, "scaffold_steps": [], "scaffold_status": "error"}
