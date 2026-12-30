"""Pair validation, causal scoring and verified DPO replay shared by execution backends."""

import hashlib
import inspect
import json
import os
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

from data_juicer.utils.lazy_loader import LazyLoader

torch = LazyLoader("torch")
MUTABLE_MODEL_REVISIONS = frozenset({"main", "master", "head", "latest"})


def _sequence(values, field_name):
    # Arrow list scalars, arrays and NumPy arrays have different conversion APIs.
    if hasattr(values, "as_py"):
        values = values.as_py()
    elif hasattr(values, "to_pylist"):
        values = values.to_pylist()
    elif hasattr(values, "tolist"):
        values = values.tolist()
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes, bytearray)):
        raise ValueError(f"{field_name} must be a one-dimensional sequence")
    return values


def normalize_token_id_sequence(seq, *, field_name, max_length=None, vocab_size=None) -> list[int]:
    """Check token IDs without coercing floats or booleans to integers."""
    seq = _sequence(seq, field_name)
    if len(seq) < 2:
        raise ValueError(f"{field_name} must contain at least two tokens")
    if max_length is not None and len(seq) > max_length:
        raise ValueError(f"{field_name} exceeds max_length={max_length}")
    result = []
    for value in seq:
        if not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0:
            raise ValueError(f"{field_name} must contain non-negative integer token IDs")
        if vocab_size is not None and value >= vocab_size:
            raise ValueError(f"{field_name} token ID {value} exceeds vocabulary bounds (vocab_size={vocab_size})")
        result.append(int(value))
    return result


def normalize_completion_mask(mask, *, expected_len, field_name) -> list[int]:
    """Return a binary mask aligned to the original, unpadded sequence."""
    mask = _sequence(mask, field_name)
    if len(mask) != expected_len:
        raise ValueError(f"{field_name} length must match input length {expected_len}")
    result = []
    for value in mask:
        if not isinstance(value, (int, np.integer, np.bool_)) or value not in (0, 1):
            raise ValueError(f"{field_name} must contain only booleans or integers 0 and 1")
        result.append(int(value))
    return result


@dataclass(frozen=True)
class ValidatedDpoPair:
    chosen_ids: list[int]
    rejected_ids: list[int]
    chosen_mask: list[int]
    rejected_mask: list[int]
    prompt_length: int
    chosen_target_tokens: int
    rejected_target_tokens: int


def validate_dpo_pair(
    chosen_input_ids,
    rejected_input_ids,
    chosen_completion_mask,
    rejected_completion_mask,
    *,
    max_length=None,
    vocab_size=None,
) -> ValidatedDpoPair:
    """Require a shared prompt and at least one predictable target on each side."""
    bounds = dict(max_length=max_length, vocab_size=vocab_size)
    chosen = normalize_token_id_sequence(chosen_input_ids, field_name="chosen_input_ids", **bounds)
    rejected = normalize_token_id_sequence(rejected_input_ids, field_name="rejected_input_ids", **bounds)
    cm = normalize_completion_mask(
        chosen_completion_mask, expected_len=len(chosen), field_name="chosen_completion_mask"
    )
    rm = normalize_completion_mask(
        rejected_completion_mask, expected_len=len(rejected), field_name="rejected_completion_mask"
    )
    nc, nr = sum(cm[1:]), sum(rm[1:])
    if not nc or not nr:
        raise ValueError("Both completions need a target token after index 0")
    length = cm.index(1)
    if length != rm.index(1):
        raise ValueError("Shared prompt length mismatch between chosen and rejected sequences")
    if chosen[:length] != rejected[:length]:
        raise ValueError("Shared prompt token mismatch between chosen and rejected sequences")
    return ValidatedDpoPair(chosen, rejected, cm, rm, length, nc, nr)


def compute_length_asymmetry(chosen_target_tokens: int, rejected_target_tokens: int) -> float:
    if min(chosen_target_tokens, rejected_target_tokens) < 1:
        raise ValueError("Both target counts must be positive")
    return (chosen_target_tokens - rejected_target_tokens) / (chosen_target_tokens + rejected_target_tokens)


def _canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def _provenance_values(values, field_name):
    if field_name.endswith("_mask"):
        values = _sequence(values, field_name)
        return normalize_completion_mask(values, expected_len=len(values), field_name=field_name)
    return normalize_token_id_sequence(values, field_name=field_name)


def fingerprint_local_checkpoint_dir(model_dir: str) -> str:
    """Hash relative filenames, sizes and file content without loading whole shards."""
    root = Path(model_dir)
    digest = hashlib.sha256()
    matched_files = 0
    for path in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        relative = path.relative_to(root)
        if any(
            part.startswith(".") or part in {"cache", "__pycache__"} or part.endswith(".lock")
            for part in relative.parts
        ):
            continue
        if path.name != "config.json" and not path.name.endswith(
            (".safetensors", ".bin", ".pt", ".pth", ".index.json")
        ):
            continue
        if not path.is_file():
            continue
        content = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(8 * 1024 * 1024):
                content.update(chunk)
        digest.update(_canonical_json([relative.as_posix(), path.stat().st_size, content.hexdigest()]))
        matched_files += 1
    if not matched_files:
        raise ValueError(f"No checkpoint config or weight files found in {model_dir!r}")
    return "local-sha256:" + digest.hexdigest()


def fingerprint_module_state_dict(model) -> str:
    """Include persistent buffers and scalar tensors, including BF16 values."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(_canonical_json([name, list(tensor.shape), str(tensor.dtype)]))
        raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
        digest.update(raw.numpy().tobytes())
    return "weights-sha256:" + digest.hexdigest()


def resolve_immutable_model_revision(
    model_name_or_path: str, *, model=None, model_revision: Optional[str] = None, strict: bool = True
) -> str:
    """Resolve floating refs to loaded commits and fingerprint unpinned local checkpoints."""
    commit = getattr(getattr(model, "config", None), "_commit_hash", None)
    commit = commit.strip() if isinstance(commit, str) else ""
    revision = str(model_revision).strip() if model_revision is not None else ""
    if revision and revision.lower() not in MUTABLE_MODEL_REVISIONS:
        return revision
    if revision and commit:
        return commit
    if os.path.isdir(model_name_or_path):
        return fingerprint_local_checkpoint_dir(model_name_or_path)
    if commit:
        return commit
    if revision:
        if strict:
            raise ValueError(f"Mutable revision {revision!r} requires a resolved commit SHA")
        return revision
    if model is not None:
        return fingerprint_module_state_dict(model)
    if strict:
        raise ValueError("Cannot resolve an immutable model revision without a model or pinned revision")
    return "unknown"


def compute_dpo_provenance_key(
    *,
    chosen_input_ids,
    rejected_input_ids,
    chosen_completion_mask,
    rejected_completion_mask,
    model_name_or_path: str,
    model_revision: str,
    tokenization_settings: Optional[Dict] = None,
    padding_side: str = "right",
    pad_token_id: int = 0,
    model_dtype: str = "float32",
    logp_dtype: str = "float32",
) -> str:
    """Bind canonical token and mask values to the model and scoring settings."""
    payload = {
        "schema_version": 1,
        "model_name_or_path": str(model_name_or_path),
        "model_revision": str(model_revision),
        "tokenization_settings": tokenization_settings or {},
        "scoring_config": {
            "padding_side": padding_side,
            "pad_token_id": int(pad_token_id),
            "torch_dtype": str(model_dtype),
            "logp_dtype": str(logp_dtype),
        },
        "chosen_input_ids": _provenance_values(chosen_input_ids, "chosen_input_ids"),
        "rejected_input_ids": _provenance_values(rejected_input_ids, "rejected_input_ids"),
        "chosen_completion_mask": _provenance_values(chosen_completion_mask, "chosen_completion_mask"),
        "rejected_completion_mask": _provenance_values(rejected_completion_mask, "rejected_completion_mask"),
    }
    return hashlib.sha256(_canonical_json(payload)).hexdigest()


def verify_dpo_reference_provenance(
    sample: Dict,
    *,
    expected_model_name_or_path: str,
    expected_model_revision: str,
    expected_tokenization_settings: Optional[Dict] = None,
    expected_padding_side: str = "right",
    expected_pad_token_id: int = 0,
    expected_model_dtype: str = "float32",
    expected_logp_dtype: str = "float32",
    chosen_input_ids_key: str = "chosen_input_ids",
    rejected_input_ids_key: str = "rejected_input_ids",
    chosen_completion_mask_key: str = "chosen_completion_mask",
    rejected_completion_mask_key: str = "rejected_completion_mask",
    provenance_key: str = "ref_logps_provenance_key",
) -> str:
    """Reject missing or stale reference metadata before training."""
    stored = sample.get(provenance_key)
    if not isinstance(stored, str) or not stored.strip():
        raise ValueError(f"Missing DPO reference provenance key {provenance_key!r}")
    expected = compute_dpo_provenance_key(
        chosen_input_ids=sample[chosen_input_ids_key],
        rejected_input_ids=sample[rejected_input_ids_key],
        chosen_completion_mask=sample[chosen_completion_mask_key],
        rejected_completion_mask=sample[rejected_completion_mask_key],
        model_name_or_path=expected_model_name_or_path,
        model_revision=expected_model_revision,
        tokenization_settings=expected_tokenization_settings,
        padding_side=expected_padding_side,
        pad_token_id=expected_pad_token_id,
        model_dtype=expected_model_dtype,
        logp_dtype=expected_logp_dtype,
    )
    if stored != expected:
        raise ValueError("Stale DPO reference cache: inputs or scoring metadata changed. Recompute reference logps.")
    return expected


def collate_causal_lm_sequences(
    sequences: Sequence[Sequence[int]],
    completion_masks: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
    padding_side: str = "right",
    device=None,
) -> Dict[str, Any]:
    """Pad validated rows and align each prediction with its next real token."""
    if padding_side not in ("left", "right"):
        raise ValueError("padding_side must be left or right")
    if not len(sequences) or len(sequences) != len(completion_masks):
        raise ValueError("Expected equally many nonempty sequences and completion masks")
    if not isinstance(pad_token_id, (int, np.integer)) or isinstance(pad_token_id, bool) or pad_token_id < 0:
        raise ValueError("pad_token_id must be a non-negative integer")
    size, width = len(sequences), max(map(len, sequences))
    if width < 2:
        raise ValueError("Sequences must have at least two tokens")
    ids = torch.full((size, width), int(pad_token_id), dtype=torch.long)
    attention = torch.zeros_like(ids)
    targets = torch.zeros((size, width - 1), dtype=torch.bool)
    for row, (seq, mask) in enumerate(zip(sequences, completion_masks)):
        length = len(seq)
        if length < 2 or length != len(mask):
            raise ValueError("Each sequence and mask must have matching length of at least two")
        start = 0 if padding_side == "right" else width - length
        end = start + length
        ids[row, start:end] = torch.as_tensor(seq, dtype=torch.long)
        attention[row, start:end] = 1
        # Shift before padding. A preceding pad must never predict the first real token.
        targets[row, start : end - 1] = torch.as_tensor(mask[1:], dtype=torch.bool)
    positions = attention.cumsum(dim=-1) - 1
    positions.masked_fill_(attention == 0, 0)
    batch = dict(input_ids=ids, attention_mask=attention, shift_target_mask=targets, position_ids=positions)
    return {key: value.to(device) for key, value in batch.items()} if device is not None else batch


def compute_shifted_logps_fp32(logits, input_ids, shift_target_mask, *, chunk_tokens: Optional[int] = None):
    """Sum exact next-token log probabilities with bounded FP32 conversion per sequence."""
    if chunk_tokens is not None and chunk_tokens < 1:
        raise ValueError("chunk_tokens must be positive")
    labels = input_ids[:, 1:]
    safe_labels = torch.where(shift_target_mask, labels, torch.zeros_like(labels))
    width = labels.size(1)
    step = chunk_tokens or width
    parts = []
    for start in range(0, width, step):
        end = min(start + step, width)
        chunk = logits[:, start:end, :].float()
        selected = chunk.gather(-1, safe_labels[:, start:end].unsqueeze(-1)).squeeze(-1)
        parts.append(selected - torch.logsumexp(chunk, dim=-1))
    token_logps = torch.cat(parts, dim=1)
    masked = torch.where(shift_target_mask, token_logps, torch.zeros_like(token_logps))
    return masked.sum(dim=-1, dtype=torch.float32), shift_target_mask.sum(dim=-1, dtype=torch.int64)


@lru_cache(maxsize=128)
def _forward_options(forward):
    # Cache the unbound function so the cache cannot retain a GPU model.
    params = inspect.signature(forward).parameters
    variadic = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    return variadic or "position_ids" in params, variadic or "use_cache" in params


def _forward_logps(model, batch, padding_side, logit_chunk_size):
    forward = model.forward
    positions, cache = _forward_options(getattr(forward, "__func__", forward))
    kwargs = dict(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
    if positions:
        kwargs["position_ids"] = batch["position_ids"]
    elif padding_side == "left":
        raise ValueError("Left padding requires a model that accepts position_ids")
    if cache:
        kwargs["use_cache"] = False
    outputs = model(**kwargs)
    if isinstance(outputs, torch.Tensor):
        logits = outputs
    elif hasattr(outputs, "logits"):
        logits = outputs.logits
    else:
        logits = outputs[0]
    return compute_shifted_logps_fp32(
        logits, batch["input_ids"], batch["shift_target_mask"], chunk_tokens=logit_chunk_size
    )


def score_causal_lm_sequences(
    model,
    sequences,
    completion_masks,
    *,
    pad_token_id: int,
    padding_side: str = "right",
    device=None,
    logit_chunk_size: int = 1024,
) -> tuple[list[float], list[int]]:
    """Score unpadded sequences under a frozen reference model."""
    model.eval()
    with torch.inference_mode():
        batch = collate_causal_lm_sequences(
            sequences, completion_masks, pad_token_id=pad_token_id, padding_side=padding_side, device=device
        )
        logps, counts = _forward_logps(model, batch, padding_side, logit_chunk_size)
        return logps.cpu().tolist(), counts.cpu().tolist()


def compute_dpo_loss_from_ref_logps(
    policy_chosen_logps,
    policy_rejected_logps,
    ref_chosen_logps,
    ref_rejected_logps,
    *,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
):
    """Compute a differentiable mean DPO or IPO loss and detached per-pair metrics."""
    if not beta > 0:
        raise ValueError("beta must be positive")
    if not 0 <= label_smoothing < 0.5:
        raise ValueError("label_smoothing must be in [0, 0.5)")
    if loss_type not in ("sigmoid", "ipo"):
        raise ValueError("loss_type must be sigmoid or ipo")
    pc, pr = policy_chosen_logps.float(), policy_rejected_logps.float()
    rc = torch.as_tensor(ref_chosen_logps, dtype=torch.float32, device=pc.device)
    rr = torch.as_tensor(ref_rejected_logps, dtype=torch.float32, device=pc.device)
    if not pc.shape == pr.shape == rc.shape == rr.shape:
        raise ValueError("Policy and reference logps must have matching shapes")
    logits = (pc - pr) - (rc - rr)
    margins = beta * logits
    if loss_type == "sigmoid":
        logsigmoid = torch.nn.functional.logsigmoid
        losses = -(1.0 - label_smoothing) * logsigmoid(margins) - label_smoothing * logsigmoid(-margins)
    else:
        losses = (logits - 1.0 / (2.0 * beta)) ** 2
    return losses.mean(), {
        "losses": losses.detach(),
        "chosen_rewards": (beta * (pc - rc)).detach(),
        "rejected_rewards": (beta * (pr - rr)).detach(),
        "reward_margins": margins.detach(),
        "reward_accuracies": (logits > 0).float().detach(),
    }


def replay_dpo_loss_on_batch(
    policy_model,
    batch_samples: Sequence[Dict],
    *,
    expected_model_name_or_path: str,
    expected_model_revision: str,
    expected_tokenization_settings: Optional[Dict] = None,
    beta: float = 0.1,
    label_smoothing: float = 0.0,
    loss_type: str = "sigmoid",
    pad_token_id: int = 0,
    padding_side: str = "right",
    expected_model_dtype: str = "float32",
    verify_provenance: bool = True,
    logit_chunk_size: int = 1024,
    chosen_input_ids_key: str = "chosen_input_ids",
    rejected_input_ids_key: str = "rejected_input_ids",
    chosen_completion_mask_key: str = "chosen_completion_mask",
    rejected_completion_mask_key: str = "rejected_completion_mask",
    ref_chosen_logps_key: str = "ref_chosen_logps",
    ref_rejected_logps_key: str = "ref_rejected_logps",
    provenance_key: str = "ref_logps_provenance_key",
    device=None,
):
    """Verify the entire batch before a trainable policy pass in the caller's model mode."""
    if not batch_samples:
        raise ValueError("batch_samples must not be empty")
    sequences, masks = [], []
    for sample in batch_samples:
        if verify_provenance:
            verify_dpo_reference_provenance(
                sample,
                expected_model_name_or_path=expected_model_name_or_path,
                expected_model_revision=expected_model_revision,
                expected_tokenization_settings=expected_tokenization_settings,
                expected_padding_side=padding_side,
                expected_pad_token_id=pad_token_id,
                expected_model_dtype=expected_model_dtype,
                chosen_input_ids_key=chosen_input_ids_key,
                rejected_input_ids_key=rejected_input_ids_key,
                chosen_completion_mask_key=chosen_completion_mask_key,
                rejected_completion_mask_key=rejected_completion_mask_key,
                provenance_key=provenance_key,
            )
        pair = validate_dpo_pair(
            sample[chosen_input_ids_key],
            sample[rejected_input_ids_key],
            sample[chosen_completion_mask_key],
            sample[rejected_completion_mask_key],
        )
        sequences.extend((pair.chosen_ids, pair.rejected_ids))
        masks.extend((pair.chosen_mask, pair.rejected_mask))
    if device is None:
        parameter = next(policy_model.parameters(), None)
        device = parameter.device if parameter is not None else None
    batch = collate_causal_lm_sequences(
        sequences, masks, pad_token_id=pad_token_id, padding_side=padding_side, device=device
    )
    chosen = [sample[ref_chosen_logps_key] for sample in batch_samples]
    rejected = [sample[ref_rejected_logps_key] for sample in batch_samples]
    with torch.enable_grad():
        logps, _ = _forward_logps(policy_model, batch, padding_side, logit_chunk_size)
        return compute_dpo_loss_from_ref_logps(
            logps[::2], logps[1::2], chosen, rejected, beta=beta, label_smoothing=label_smoothing, loss_type=loss_type
        )
