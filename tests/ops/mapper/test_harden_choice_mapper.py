import json
from copy import deepcopy
from io import StringIO
from unittest.mock import Mock, patch

import pytest
from loguru import logger

from data_juicer.config import init_configs
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import HardenChoiceMapper

QUESTION = {
    "question": "How many marbles are left from 12 after giving away 5?",
    "options": ["3", "7", "20"],
    "answer": 1,
}
EDIT = {"index": 2, "before": "20", "after": "17", "mistake": "Added instead of subtracting."}
PROPOSAL = json.dumps({"edits": [EDIT]})
REVIEW = {"answer": 1, "valid": True, "verdicts": ["wrong", "correct", "wrong"]}


@pytest.fixture
def chat(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    client = Mock(side_effect=[PROPOSAL, json.dumps(REVIEW)])
    with patch("data_juicer.ops.mapper.harden_choice_mapper.get_model", return_value=client):
        yield client


def test_registered_mapper_keeps_original_and_reviews_blindly(chat, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "questions.jsonl").write_text(json.dumps(QUESTION) + "\n")
    config = tmp_path / "recipe.yaml"
    config.write_text(
        "dataset_path: ./questions.jsonl\ntext_keys: question\n"
        "process:\n  - harden_choice_mapper:\n      api_model: generator\n"
    )
    cfg = init_configs(["--config", str(config)], load_configs_only=True)
    (op,) = load_ops(cfg.process)
    sample = {**deepcopy(QUESTION), "private": "not part of the question", "context": "unselected"}
    result = op.process(sample)
    assert result["hardening_status"] == "accepted"
    assert result["hardened_options"] == ["3", "7", "17"]
    assert result["options"] == sample["options"] == QUESTION["options"]
    assert result["answer"] == sample["answer"] == 1
    generation, review = [call.args[0] for call in chat.call_args_list]
    assert json.loads(generation[-1]["content"]) == QUESTION
    assert len(review) == 2
    assert json.loads(review[-1]["content"]) == {"question": QUESTION["question"], "options": ["3", "7", "17"]}
    assert "not part of the question" not in json.dumps(chat.call_args_list, default=str)


def test_custom_columns_and_option_ids(chat):
    op = HardenChoiceMapper(
        "writer",
        review_model="judge",
        question_key="q",
        context_key="passage",
        options_key="choices",
        answer_key="label",
        output_key="new",
        status_key="status",
    )
    sample = {
        "passage": "盒里有12颗珠子。",
        "q": "送出5颗后还剩几颗？",
        "choices": {"C": "3", "A": "7", "B": "20"},
        "label": "A",
    }
    result = op.process(sample)
    assert result["status"] == "accepted"
    assert list(result["new"].items()) == [("C", "3"), ("A", "7"), ("B", "17")]
    assert result["label"] == "A"
    assert json.loads(chat.call_args.args[0][-1]["content"])["context"] == sample["passage"]


@pytest.mark.parametrize(
    "changes",
    [
        {"index": 1, "before": "7"},
        {"index": -1},
        {"index": False},
        {"before": "stale"},
        {"after": " "},
        {"after": "20"},
        {"after": "3.0"},
        {"after": "700%"},
        {"after": "an explanation instead of a short numeric answer"},
        {"mistake": ""},
    ],
)
def test_bad_edit_rejects_entire_proposal(chat, changes):
    chat.side_effect = [json.dumps({"edits": [{**EDIT, **changes}]})]
    result = HardenChoiceMapper("writer").process(QUESTION)
    assert result["hardening_status"] == "rejected"
    assert result["hardened_options"] == QUESTION["options"]
    assert chat.call_count == 1


def test_equivalent_units_and_partial_failure(chat):
    sample = {**QUESTION, "options": ["2 m", "0.5 m", "1 m"]}
    edits = [{**EDIT, "before": "1 m", "after": "3 m"}, {**EDIT, "index": 0, "before": "2 m", "after": "50 cm"}]
    chat.side_effect = [json.dumps({"edits": edits})]
    result = HardenChoiceMapper("writer").process(sample)
    assert result["hardening_status"] == "rejected"
    assert result["hardened_options"] == sample["options"]
    assert chat.call_count == 1


@pytest.mark.parametrize("edits", [[], [EDIT, {**EDIT, "after": "6"}]])
def test_skip_or_repeated_edit_returns_original_options(chat, edits):
    chat.side_effect = [json.dumps({"edits": edits})]
    result = HardenChoiceMapper("writer").process(QUESTION)
    assert result["hardening_status"] == "rejected"
    assert result["hardened_options"] == QUESTION["options"]
    assert chat.call_count == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"valid": False},
        {"answer": 0},
        {"answer": True},
        {"verdicts": ["wrong", "correct"]},
        {"verdicts": ["wrong", "correct", "correct"]},
        {"verdicts": ["wrong", "correct", "uncertain"]},
    ],
)
def test_blind_review_must_confirm_exactly_one_answer(chat, changes):
    chat.side_effect = [PROPOSAL, json.dumps({**REVIEW, **changes})]
    result = HardenChoiceMapper("writer").process(QUESTION)
    assert result["hardening_status"] == "rejected"
    assert result["hardened_options"] == QUESTION["options"]


@pytest.mark.parametrize(
    "changes",
    [
        {"options": ["0.5", "1/2"]},
        {"answer": True},
        {"answer": [0, 1]},
        {"question": ""},
        {"answer": -1},
        {"options": ["yes", None]},
        {"options": {"A": "yes", "B": "no"}, "answer": "C"},
    ],
)
def test_invalid_input_never_calls_model(chat, changes):
    result = HardenChoiceMapper("writer").process({**QUESTION, **changes})
    assert result["hardening_status"] == "skipped"
    chat.assert_not_called()


def test_no_implicit_server_or_overwrite(chat, monkeypatch):
    monkeypatch.delenv("OPENAI_BASE_URL")
    op = HardenChoiceMapper("writer")
    with pytest.raises(ValueError, match="OPENAI_BASE_URL"):
        op.process(QUESTION)
    with pytest.raises(ValueError, match="already exist"):
        op.process({**QUESTION, "hardened_options": ["do not replace"]})
    chat.assert_not_called()


@pytest.mark.parametrize("responses", [["invalid JSON"], [PROPOSAL, RuntimeError("sensitive response")]])
def test_failure_does_not_export_or_log_raw_output(chat, responses, capsys):
    chat.side_effect = responses
    result = HardenChoiceMapper("writer").process(QUESTION)
    assert result == {**QUESTION, "hardened_options": QUESTION["options"], "hardening_status": "error"}
    assert "sensitive response" not in str(capsys.readouterr())


def test_client_setup_error_stays_out_of_batch_logs(chat):
    op = HardenChoiceMapper("writer", skip_op_error=True)
    batch = {key: [value] for key, value in QUESTION.items()}
    logs = StringIO()
    sink = logger.add(logs)
    try:
        with patch("data_juicer.ops.mapper.harden_choice_mapper.get_model", side_effect=RuntimeError("private detail")):
            result = op.process(batch)
    finally:
        logger.remove(sink)
    assert "private detail" not in logs.getvalue()
    assert "private detail" not in json.dumps(result)
    assert result["hardening_status"] == ["error"]
    assert result["hardened_options"] == [QUESTION["options"]]
    chat.assert_not_called()
