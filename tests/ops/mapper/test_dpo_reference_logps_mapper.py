"""Offline tests with small causal models and independent unpadded oracles."""

import json
import random
import subprocess
import sys
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pyarrow as pa
import pytest
import torch
import yaml
from datasets import Dataset
from torch import nn

from data_juicer.config import init_configs
from data_juicer.core.data.dj_dataset import NestedDataset
from data_juicer.core.preflight import process_issues
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import DpoReferenceLogpsMapper
from data_juicer.ops.mapper import _dpo_reference_logps_utils as utils
from data_juicer.ops.mapper import dpo_reference_logps_mapper as mapper

VOCAB = 37
EXPECTED = dict(expected_model_name_or_path="tiny", expected_model_revision="abc123")
PAIR = dict(
    chosen_input_ids=[3, 4, 1],
    rejected_input_ids=[3, 5, 6, 1],
    chosen_completion_mask=[0, 1, 1],
    rejected_completion_mask=[0, 1, 0, 1],
)


@pytest.fixture(scope="module", autouse=True)
def small_cpu_models():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(101)
        yield
    torch.set_num_threads(threads)


class TinyLM(nn.Module):
    """Single-head causal attention with learned positions or rotary queries and keys."""

    def __init__(self, rope=False):
        super().__init__()
        self.config = SimpleNamespace(vocab_size=VOCAB, pad_token_id=0, _commit_hash="abc123")
        self.embedding = nn.Embedding(VOCAB, 16)
        self.position = None if rope else nn.Embedding(64, 16)
        self.qkv = nn.Linear(16, 48)
        self.head = nn.Linear(16, VOCAB)

    def forward(self, input_ids, attention_mask=None, position_ids=None, use_cache=False):
        assert not use_cache
        x = self.embedding(input_ids)
        length = x.size(1)
        if position_ids is None:
            position_ids = torch.arange(length)[None, :]
        if self.position is not None:
            x = x + self.position(position_ids)
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        if self.position is None:
            angle = position_ids.unsqueeze(-1) * 10000 ** (-torch.arange(8) / 8)

            def rotate(t):
                a, b = t.chunk(2, dim=-1)
                return torch.cat([a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()], dim=-1)

            q, k = rotate(q), rotate(k)
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        if attention_mask is not None:
            causal = causal & attention_mask[:, None, :].bool()
        weights = (q @ k.transpose(1, 2) / 4).masked_fill(~causal, -1e9).softmax(dim=-1)
        return SimpleNamespace(logits=self.head(x + weights @ v))


def make_rows():
    rng = random.Random(701)
    for i in range(1024):
        prompt = rng.choices(range(2, VOCAB), k=rng.randint(1, 24))
        row = {}
        for side in ("chosen", "rejected"):
            n = rng.randint(1, 40)
            row[side + "_input_ids"] = prompt + rng.choices(range(2, VOCAB), k=n - 1) + [1]
            mask = [0] * len(prompt) + [1] * n
            if i % 3 == 0 and n >= 7:
                mask[len(prompt) + 2 : len(prompt) + 5] = [0] * 3
            if i % 31 == 0:
                mask[0] = 1
            row[side + "_completion_mask"] = mask
        yield row


def columns(rows):
    return {key: [row[key] for row in rows] for key in rows[0]}


def operator(monkeypatch, model, **kwargs):
    monkeypatch.setattr(mapper, "get_model", lambda *args: (model, None))
    return DpoReferenceLogpsMapper(hf_model="tiny", accelerator="cpu", micro_batch_size=16, **kwargs)


def oracle(model, row, side):
    ids = torch.tensor(row[side + "_input_ids"])
    mask = torch.tensor(row[side + "_completion_mask"][1:], dtype=torch.bool)
    logits = model(ids[None, :]).logits[0, :-1].float()
    return -nn.functional.cross_entropy(logits, ids[1:], reduction="none")[mask].sum()


@pytest.mark.parametrize("rope", [False, True], ids=["absolute", "rope"])
def test_1024_pairs_and_replay(rope, monkeypatch):
    torch.manual_seed(88)
    ref = TinyLM(rope).eval()
    rows = list(make_rows())
    with torch.no_grad():
        truth = {side: torch.stack([oracle(ref, row, side) for row in rows]) for side in ("chosen", "rejected")}
    errors = {}
    scores = {}
    for padding in ("right", "left"):
        op = operator(monkeypatch, ref, padding_side=padding, logit_chunk_size=13)
        output = op.process_batched(columns(rows))
        assert not ref.training and all(not p.requires_grad for p in ref.parameters())
        for side in ("chosen", "rejected"):
            counts = [sum(row[side + "_completion_mask"][1:]) for row in rows]
            assert output[f"ref_{side}_target_tokens"] == counts
            actual = torch.tensor(output[f"ref_{side}_logps"])
            errors[padding + "_" + side] = (actual - truth[side]).abs().max().item()
            torch.testing.assert_close(actual, truth[side], rtol=0, atol=1e-4)
            if side in scores:
                torch.testing.assert_close(actual, scores[side], rtol=0, atol=1e-4)
            scores[side] = actual
        assert output["ref_length_asymmetry"] == [
            (c - r) / (c + r) for c, r in zip(output["ref_chosen_target_tokens"], output["ref_rejected_target_tokens"])
        ]
    exported = [dict(zip(output, values)) for values in zip(*output.values())]
    # Policy starts near the reference. Compute the online objective independently
    # with no padding and no scoring or loss helpers shared with replay.
    policy = deepcopy(ref).train().requires_grad_()
    with torch.no_grad():
        policy.head.weight.add_(0.01 * torch.randn_like(policy.head.weight))
    for loss_type, smoothing in (("sigmoid", 0.0), ("sigmoid", 0.1), ("ipo", 0.0)):
        online_loss = offline_loss = 0.0
        policy.zero_grad()
        for i in range(0, len(rows), 16):
            batch = rows[i : i + 16]
            pc, pr = (torch.stack([oracle(policy, row, side) for row in batch]) for side in ("chosen", "rejected"))
            delta = (pc - pr) - (truth["chosen"][i : i + 16] - truth["rejected"][i : i + 16])
            if loss_type == "ipo":
                losses = (delta - 5) ** 2
            else:
                losses = (1 - smoothing) * nn.functional.softplus(-0.1 * delta) + smoothing * nn.functional.softplus(
                    0.1 * delta
                )
            loss = losses.sum() / len(rows)
            loss.backward()
            online_loss += loss.item()
        gradients = [p.grad.clone() for p in policy.parameters()]
        policy.zero_grad()
        for i in range(0, len(rows), 16):
            loss, metrics = utils.replay_dpo_loss_on_batch(
                policy,
                exported[i : i + 16],
                padding_side="left",
                loss_type=loss_type,
                label_smoothing=smoothing,
                **EXPECTED,
            )
            assert all(not tensor.requires_grad for tensor in metrics.values())
            loss = loss * 16 / len(rows)
            loss.backward()
            offline_loss += loss.item()
        key = f"{loss_type}_{smoothing}"
        errors[key + "_loss"] = abs(offline_loss - online_loss)
        errors[key + "_grad"] = max((p.grad - g).abs().max().item() for p, g in zip(policy.parameters(), gradients))
    print("L0", "rope" if rope else "absolute", json.dumps(errors, sort_keys=True))
    assert max(errors.values()) <= 1e-4


@pytest.mark.parametrize(
    "bad",
    [
        None,
        "12",
        b"12",
        {0: 1},
        [1],
        [-1, 2],
        [1.5, 2],
        [True, 1],
        [np.bool_(False), 2],
        [[1], [2]],
        np.ones((2, 2), dtype=int),
    ],
)
def test_bad_ids(bad):
    with pytest.raises(ValueError, match="ids"):
        utils.normalize_token_id_sequence(bad, field_name="ids")


@pytest.mark.parametrize("bad", [None, "01", b"01", [0, 2], [0, -1], [0, 0.5], [0, 1.0], [None, 1], ["0", 1], [[0], 1]])
def test_bad_masks(bad):
    with pytest.raises(ValueError, match="mask"):
        utils.normalize_completion_mask(bad, expected_len=2, field_name="mask")


@pytest.mark.parametrize("wrap", [tuple, np.array, pa.scalar, pa.array, lambda x: pa.chunked_array([x])])
def test_normalize_and_canonicalize(wrap):
    raw = {k: wrap(v) for k, v in PAIR.items()}
    assert utils.validate_dpo_pair(**raw) == utils.validate_dpo_pair(**PAIR)
    assert utils.normalize_completion_mask(wrap([False, True]), expected_len=2, field_name="mask") == [0, 1]
    meta = dict(model_name_or_path="tiny", model_revision="abc123")
    first = utils.compute_dpo_provenance_key(**raw, **meta, tokenization_settings={"a": {"x": 1, "y": 2}})
    second = utils.compute_dpo_provenance_key(**PAIR, **meta, tokenization_settings={"a": {"y": 2, "x": 1}})
    assert first == second and len(first) == 64


@pytest.mark.parametrize(
    "field,values",
    [
        ("chosen_input_ids", [3, 4, True]),
        ("rejected_input_ids", [3, False, 6, 1]),
        ("rejected_input_ids", [3, -1, 6, 1]),
        ("chosen_completion_mask", [0, 2, 1]),
        ("rejected_completion_mask", [0, 1, -1, 1]),
    ],
)
def test_provenance_rejects_invalid_values(field, values):
    metadata = dict(model_name_or_path="tiny", model_revision="abc123")
    digest = utils.compute_dpo_provenance_key(**PAIR, **metadata)
    invalid = {**PAIR, field: values}
    with pytest.raises(ValueError, match=field):
        utils.compute_dpo_provenance_key(**invalid, **metadata)
    with pytest.raises(ValueError, match=field):
        utils.verify_dpo_reference_provenance({**invalid, "ref_logps_provenance_key": digest}, **EXPECTED)


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(chosen_input_ids=[9, 4, 1]), "prompt token"),
        (dict(chosen_completion_mask=[0, 0, 1]), "prompt length"),
        (dict(chosen_completion_mask=[0, 0, 0]), "after index 0"),
        (dict(rejected_completion_mask=[1, 0, 0, 0]), "after index 0"),
        (dict(chosen_completion_mask=[0, 1]), "match"),
        (dict(vocab_size=6), "vocab_size"),
        (dict(max_length=3), "max_length"),
    ],
)
def test_pair_contract(change, reason):
    with pytest.raises(ValueError, match=reason):
        utils.validate_dpo_pair(**{**PAIR, **change})


def test_length_asymmetry():
    assert utils.compute_length_asymmetry(1, 3) == -0.5
    assert utils.compute_length_asymmetry(3, 1) == 0.5
    with pytest.raises(ValueError):
        utils.compute_length_asymmetry(1, 0)


@pytest.mark.parametrize(
    "params",
    [
        dict(padding_side="middle"),
        dict(micro_batch_size=0),
        dict(micro_batch_size=True),
        dict(logit_chunk_size=0),
        dict(max_length=1),
        dict(vocab_size=0),
        dict(pad_token_id=-1),
        dict(torch_dtype="int8"),
        dict(chosen_input_ids_key=" "),
        dict(ref_chosen_logps_key="ref_rejected_logps"),
        dict(ref_length_asymmetry_key="chosen_input_ids"),
    ],
)
def test_constructor(params):
    with pytest.raises(ValueError):
        DpoReferenceLogpsMapper(**params)


def test_batch_validation_precedes_forward(monkeypatch):
    ref = TinyLM()
    forward = Mock()
    ref.register_forward_pre_hook(forward)
    op = operator(monkeypatch, ref)
    empty = op.process_batched({k: [] for k in PAIR})
    assert all(empty[k] == [] for k in op.output_keys)
    with pytest.raises(KeyError):
        op.process_batched({"chosen_input_ids": []})
    with pytest.raises(ValueError, match="same number"):
        op.process_batched({**columns([PAIR]), "chosen_input_ids": []})
    with pytest.raises(ValueError, match="prompt"):
        op.process_batched(columns([PAIR] * 16 + [dict(PAIR, chosen_input_ids=[9, 1, 2])]))
    forward.assert_not_called()


def test_chunking_and_left_boundary():
    batch = utils.collate_causal_lm_sequences(
        [[4, 2], [1, 2, 3, 4]], [[1, 1], [0, 1, 0, 1]], pad_token_id=0, padding_side="left"
    )
    assert batch["position_ids"].tolist() == [[0, 0, 0, 1], [0, 1, 2, 3]]
    assert batch["shift_target_mask"].tolist() == [[False, False, True], [True, False, True]]
    logits = torch.randn(2, 4, 5).bfloat16()
    logits[0, :2, :] = -torch.inf
    batch["input_ids"][0, 1] = -100
    for size in (None, 1, 2, 8):
        logps, counts = utils.compute_shifted_logps_fp32(
            logits, batch["input_ids"], batch["shift_target_mask"], chunk_tokens=size
        )
        assert logps.dtype == torch.float32 and counts.dtype == torch.int64
        assert counts.tolist() == [1, 2] and torch.isfinite(logps).all()
        torch.testing.assert_close(logps[0], logits[0, 2].float().log_softmax(-1)[2])


@pytest.mark.parametrize("as_tuple", [True, False])
def test_right_padding_minimal_model(as_tuple):
    class NoPositions(nn.Module):
        def forward(self, input_ids, attention_mask):
            assert not self.training and torch.is_inference_mode_enabled()
            logits = torch.zeros((*input_ids.shape, 4))
            return (logits,) if as_tuple else logits

    args = (NoPositions(), [[2, 1]], [[0, 1]])
    assert utils.score_causal_lm_sequences(*args, pad_token_id=0)[1] == [1]
    with pytest.raises(ValueError, match="position_ids"):
        utils.score_causal_lm_sequences(*args, pad_token_id=0, padding_side="left")


def test_empty_checkpoint_directory(tmp_path):
    with pytest.raises(ValueError, match="No checkpoint config or weight files"):
        utils.fingerprint_local_checkpoint_dir(str(tmp_path))


def test_revisions(tmp_path):
    resolve = utils.resolve_immutable_model_revision
    model = TinyLM()
    assert resolve("tiny", model=model, model_revision=" MAIN ") == "abc123"
    assert resolve("tiny", model=model, model_revision=" pinned ") == "pinned"
    model.config._commit_hash = None
    for name in ("main", "Master", "HEAD", "latest"):
        with pytest.raises(ValueError, match="commit SHA"):
            resolve("tiny", model=model, model_revision=name)
    with pytest.raises(ValueError):
        resolve("tiny")
    assert resolve("tiny", model_revision="main", strict=False) == "main"
    model.bfloat16()
    model.register_buffer("step", torch.tensor(0))
    first = resolve("tiny", model=model)
    assert first.startswith("weights-sha256:") and first == resolve("tiny", model=deepcopy(model))
    model.step.add_(1)
    assert resolve("tiny", model=model) != first
    (tmp_path / "config.json").write_text("{}")
    weights = tmp_path / "weights.safetensors"
    weights.write_bytes(b"a")
    before = resolve(str(tmp_path))
    (tmp_path / ".ignored.bin").write_bytes(b"test")
    assert before.startswith("local-sha256:") and resolve(str(tmp_path), model_revision="main") == before
    weights.write_bytes(b"b")
    assert resolve(str(tmp_path)) != before


@pytest.mark.parametrize(
    "change",
    [
        {"chosen_input_ids": [3, 7, 1]},
        {"rejected_completion_mask": [0, 1, 1, 1]},
        {"expected_tokenization_settings": {"eos_token_id": 2}},
        {"expected_model_revision": "changed"},
        {"expected_model_name_or_path": "other"},
        {"expected_model_dtype": "float16"},
        {"padding_side": "left"},
        {"pad_token_id": 1},
        {"ref_logps_provenance_key": ""},
    ],
)
def test_reject_stale_cache_before_policy_forward(change, monkeypatch):
    op = operator(monkeypatch, TinyLM())
    output = op.process_batched(columns([PAIR]))
    row = {key: values[0] for key, values in output.items()}
    assert utils.verify_dpo_reference_provenance(row, **EXPECTED) == row["ref_logps_provenance_key"]
    altered = {**row, **{k: v for k, v in change.items() if k in row}}
    kwargs = {**EXPECTED, **{k: v for k, v in change.items() if k not in row}}
    metadata = {("expected_" + k if k in ("padding_side", "pad_token_id") else k): v for k, v in kwargs.items()}
    with pytest.raises(ValueError, match="Stale|Missing"):
        utils.verify_dpo_reference_provenance(altered, **metadata)
    policy = Mock()
    with pytest.raises(ValueError, match="Stale|Missing"):
        utils.replay_dpo_loss_on_batch(policy, [row, altered], **kwargs)
    policy.assert_not_called()


@pytest.mark.parametrize(
    "bad", [dict(beta=0), dict(label_smoothing=-0.1), dict(label_smoothing=0.5), dict(loss_type="other")]
)
def test_loss_contract(bad):
    a = torch.ones(2)
    with pytest.raises(ValueError):
        utils.compute_dpo_loss_from_ref_logps(a, a, a, a, **bad)
    with pytest.raises(ValueError, match="shapes"):
        utils.compute_dpo_loss_from_ref_logps(a, a, a, a[:1])


def test_replay_rejects_empty_batch():
    with pytest.raises(ValueError, match="batch_samples must not be empty"):
        utils.replay_dpo_loss_on_batch(TinyLM(), [], **EXPECTED)


def test_replay_with_parameterless_policy():
    class UniformPolicy(nn.Module):
        def forward(self, input_ids, attention_mask):
            return torch.zeros((*input_ids.shape, VOCAB), device=input_ids.device)

    digest = utils.compute_dpo_provenance_key(**PAIR, model_name_or_path="tiny", model_revision="abc123")
    row = dict(PAIR, ref_logps_provenance_key=digest, ref_chosen_logps=-2.0, ref_rejected_logps=-2.0)
    loss, _ = utils.replay_dpo_loss_on_batch(UniformPolicy(), [row], **EXPECTED)
    assert loss.item() == pytest.approx(np.log(2))


@pytest.mark.parametrize(
    "error,dtype,expected_params",
    [
        (OSError("Cannot load tokenizer"), None, {}),
        (ValueError("No processor"), "auto", {"torch_dtype": "auto"}),
        (ImportError("Requires accelerate"), "bfloat16", {"torch_dtype": torch.bfloat16}),
    ],
)
def test_processor_free_fallback(monkeypatch, error, dtype, expected_params):
    model = TinyLM()
    model.config.pad_token_id = None
    model.config.eos_token_id = [1, 2]
    loader = Mock(return_value=model)
    monkeypatch.setattr(
        mapper, "transformers", SimpleNamespace(AutoModelForCausalLM=SimpleNamespace(from_pretrained=loader))
    )
    monkeypatch.setattr(mapper, "get_model", Mock(side_effect=error))
    monkeypatch.setattr(mapper, "MODEL_ZOO", {})
    op = DpoReferenceLogpsMapper(
        hf_model="tiny",
        accelerator="cpu",
        model_revision="abc123",
        model_params={"device_map": "auto"},
        torch_dtype=dtype,
    )
    loaded, pad, _, _, _, _ = op._get_frozen_model()
    loader.assert_called_once_with("tiny", revision="abc123", **expected_params)
    assert loaded is model and pad == 1 and mapper.MODEL_ZOO[op.model_key] == (model, None)


def test_recipe_and_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pairs.jsonl").write_text(json.dumps(PAIR) + "\n")
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "dataset_path: ./pairs.jsonl\nnp: 1\nprocess:\n  - dpo_reference_logps_mapper:\n"
        "      hf_model: tiny\n      micro_batch_size: 2\n      accelerator: cpu\n      num_proc: 1\n"
    )
    steps = yaml.safe_load(recipe.read_text())["process"]
    cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
    (op,) = load_ops(cfg.process)
    assert isinstance(op, DpoReferenceLogpsMapper) and op.micro_batch_size == 2
    assert op._supported_exec_modes == ("default",)
    for mode in ("ray", "ray_partitioned"):
        assert any(issue.code == "unsupported_executor" for issue in process_issues(steps, executor_type=mode))
    monkeypatch.setattr(mapper, "get_model", Mock(return_value=(TinyLM(), None)))
    result = op.run(NestedDataset(Dataset.from_list([PAIR])))
    assert [result.features[k].dtype for k in op.output_keys] == [
        "float64",
        "float64",
        "int64",
        "int64",
        "float64",
        "string",
    ]
    assert result[0]["ref_chosen_target_tokens"] == 2
    utils.verify_dpo_reference_provenance(result[0], **EXPECTED)


def test_lazy_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import data_juicer.ops.mapper.dpo_reference_logps_mapper; "
            "import data_juicer.ops.mapper._dpo_reference_logps_utils; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        check=True,
    )


def test_ray_dataset_rejects_mapper_before_scheduling():
    pytest.importorskip("ray")
    from data_juicer.core.data.ray_dataset import RayDataset

    op = DpoReferenceLogpsMapper(accelerator="cpu")
    with pytest.raises(NotImplementedError, match="does not support Ray"):
        RayDataset._run_single_op(SimpleNamespace(), op, cached_columns=set())


def test_custom_columns_and_revision_reuse(monkeypatch):
    model = TinyLM()
    keys = {key + "_key": "custom_" + key for key in PAIR}
    op = operator(
        monkeypatch,
        model,
        **keys,
        ref_chosen_logps_key="good",
        ref_rejected_logps_key="bad",
        ref_logps_provenance_key="digest",
    )
    revision = Mock(wraps=utils.resolve_immutable_model_revision)
    monkeypatch.setattr(mapper, "resolve_immutable_model_revision", revision)
    inputs = {"custom_" + key: [value] for key, value in PAIR.items()}
    assert op.process_batched({}) == {key: [] for key in op.output_keys}
    first = op.process_batched(inputs.copy())
    assert first == op.process_batched(inputs.copy())
    revision.assert_called_once()
    sample = {key: values[0] for key, values in first.items()}
    sample["custom_chosen_completion_mask"] = [np.bool_(v) for v in PAIR["chosen_completion_mask"]]
    loss, _ = utils.replay_dpo_loss_on_batch(
        TinyLM(),
        [sample],
        **EXPECTED,
        **keys,
        ref_chosen_logps_key="good",
        ref_rejected_logps_key="bad",
        provenance_key="digest",
    )
    assert loss.requires_grad and torch.isfinite(loss)
    for field, values in (("chosen_input_ids", [3, 4.5, 1]), ("chosen_completion_mask", [0, "1", 1])):
        with pytest.raises(ValueError):
            utils.verify_dpo_reference_provenance(
                {**sample, "custom_" + field: values}, **EXPECTED, **keys, provenance_key="digest"
            )


def test_mutable_revision_fails_in_mapper(monkeypatch):
    model = TinyLM()
    model.config._commit_hash = None
    op = operator(monkeypatch, model, model_revision="main")
    with pytest.raises(ValueError, match="commit SHA"):
        op.process_batched(columns([PAIR]))


def test_model_load_errors_are_not_silently_retried(monkeypatch):
    monkeypatch.setattr(mapper, "get_model", Mock(side_effect=OSError("broken weight file")))
    op = DpoReferenceLogpsMapper(hf_model="tiny", accelerator="cpu")
    with pytest.raises(OSError, match="broken weight file"):
        op.process_batched(columns([PAIR]))


def test_reward_metrics_and_mixed_precision():
    pc = torch.tensor([-3.0, -4.0], dtype=torch.float16, requires_grad=True)
    pr = torch.tensor([-5.0, -2.0], dtype=torch.bfloat16, requires_grad=True)
    loss, metrics = utils.compute_dpo_loss_from_ref_logps(pc, pr, [-4.0, -3.0], [-4.0, -3.0], beta=0.5)
    assert loss.dtype == torch.float32
    torch.testing.assert_close(metrics["chosen_rewards"], torch.tensor([0.5, -0.5]))
    torch.testing.assert_close(metrics["rejected_rewards"], torch.tensor([-0.5, 0.5]))
    torch.testing.assert_close(metrics["reward_margins"], torch.tensor([1.0, -1.0]))
    torch.testing.assert_close(metrics["reward_accuracies"], torch.tensor([1.0, 0.0]))
    loss.backward()
    assert pc.grad is not None and pr.grad is not None
