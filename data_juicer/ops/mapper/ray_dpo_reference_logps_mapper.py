"""Length-aware packing for pretokenized DPO pairs on Ray workers."""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from ..base_op import OPERATORS
from ._dpo_reference_logps_utils import (
    compute_dpo_provenance_key,
    compute_length_asymmetry,
    score_causal_lm_sequences,
    validate_dpo_pair,
)
from .dpo_reference_logps_mapper import DpoReferenceLogpsMapper

OP_NAME = "ray_dpo_reference_logps_mapper"
DEFAULT_RAY_BATCH_SIZE = 256
DEFAULT_MAX_PADDED_TOKENS = 16384


@dataclass(frozen=True)
class LengthBucketPlan:
    """Forward groups indexed into interleaved chosen and rejected sequences."""

    microbatches: tuple[tuple[int, ...], ...]
    total_sequences: int
    real_tokens: int
    bucketed_padded_tokens: int
    unbucketed_padded_tokens: int
    oversized_singletons: int

    @property
    def padding_waste_tokens(self):
        return self.bucketed_padded_tokens - self.real_tokens

    @property
    def unbucketed_padding_waste_tokens(self):
        return self.unbucketed_padded_tokens - self.real_tokens

    @property
    def padded_token_reduction_ratio(self):
        baseline = self.unbucketed_padded_tokens
        return (baseline - self.bucketed_padded_tokens) / baseline if baseline else 0.0

    @property
    def valid_token_ratio(self):
        return self.real_tokens / self.bucketed_padded_tokens if self.bucketed_padded_tokens else 1.0

    @property
    def unbucketed_valid_token_ratio(self):
        return self.real_tokens / self.unbucketed_padded_tokens if self.unbucketed_padded_tokens else 1.0


def _validate_controls(max_padded_tokens, max_microbatch_size, bucket_by_length, strict_token_budget):
    if not isinstance(bucket_by_length, bool):
        raise ValueError("bucket_by_length must be a boolean")
    if not isinstance(strict_token_budget, bool):
        raise ValueError("strict_token_budget must be a boolean")
    if max_padded_tokens is not None and (type(max_padded_tokens) is not int or max_padded_tokens < 2):
        raise ValueError("max_padded_tokens must be None or an integer >= 2")
    if type(max_microbatch_size) is not int or max_microbatch_size < 1:
        raise ValueError("max_microbatch_size must be an integer >= 1")
    if strict_token_budget and max_padded_tokens is None:
        raise ValueError("strict_token_budget requires max_padded_tokens to be set")


def _pack_sequence_order(ordered_indices, lengths, max_padded_tokens, max_microbatch_size, strict_token_budget):
    microbatches = []
    padded = oversized = 0
    current = []
    width = 0
    for idx in ordered_indices:
        length = lengths[idx]
        next_width = max(width, length)
        over_budget = max_padded_tokens is not None and (len(current) + 1) * next_width > max_padded_tokens
        if current and (len(current) == max_microbatch_size or over_budget):
            microbatches.append(tuple(current))
            padded += len(current) * width
            current = []
            next_width = length
        if max_padded_tokens is not None and length > max_padded_tokens:
            if strict_token_budget:
                raise ValueError(
                    f"Sequence at index {idx} has length {length} exceeding max_padded_tokens={max_padded_tokens}"
                )
            microbatches.append((idx,))
            padded += length
            oversized += 1
            width = 0
        else:
            current.append(idx)
            width = next_width
    if current:
        microbatches.append(tuple(current))
        padded += len(current) * width
    return microbatches, padded, oversized


def plan_length_bucketed_microbatches(
    lengths: Sequence[int],
    *,
    max_padded_tokens: Optional[int],
    max_microbatch_size: int,
    bucket_by_length: bool = True,
    strict_token_budget: bool = False,
) -> LengthBucketPlan:
    """Pack by sequence length and compare with sequential packing under the same limits."""
    _validate_controls(max_padded_tokens, max_microbatch_size, bucket_by_length, strict_token_budget)
    for idx, length in enumerate(lengths):
        if type(length) is not int or length < 1:
            raise ValueError(f"Length at index {idx} must be an integer >= 1")

    indices = range(len(lengths))
    limits = (max_padded_tokens, max_microbatch_size, strict_token_budget)
    groups, baseline, oversized = _pack_sequence_order(indices, lengths, *limits)
    padded = baseline
    if bucket_by_length:
        ordered = sorted(indices, key=lambda i: (lengths[i], i))
        groups, padded, oversized = _pack_sequence_order(ordered, lengths, *limits)
        # Each group is ascending, so its last index gives its maximum length.
        # Run the longest contexts first to surface memory pressure early.
        groups.sort(key=lambda mb: (-lengths[mb[-1]], -len(mb) * lengths[mb[-1]], mb[0]))
    return LengthBucketPlan(tuple(groups), len(lengths), sum(lengths), padded, baseline, oversized)


@OPERATORS.register_module(OP_NAME)
class RayDpoReferenceLogpsMapper(DpoReferenceLogpsMapper):
    """Compute DPO reference log-probabilities in length-bucketed microbatches on Ray.

    Each worker packs individual chosen and rejected sequences within its input batch,
    then restores pair order and the standalone mapper's output schema and provenance.
    """

    _accelerator = "cuda"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")

    def __init__(
        self,
        hf_model: str = "Qwen/Qwen2.5-0.5B",
        model_revision: Optional[str] = None,
        model_params: Optional[Dict] = None,
        torch_dtype: Optional[str] = None,
        padding_side: str = "right",
        pad_token_id: Optional[int] = None,
        micro_batch_size: int = 8,
        max_length: Optional[int] = None,
        vocab_size: Optional[int] = None,
        tokenization_settings: Optional[Dict] = None,
        strict_provenance_revision: bool = True,
        logit_chunk_size: int = 1024,
        chosen_input_ids_key: str = "chosen_input_ids",
        rejected_input_ids_key: str = "rejected_input_ids",
        chosen_completion_mask_key: str = "chosen_completion_mask",
        rejected_completion_mask_key: str = "rejected_completion_mask",
        ref_chosen_logps_key: str = "ref_chosen_logps",
        ref_rejected_logps_key: str = "ref_rejected_logps",
        ref_chosen_target_tokens_key: str = "ref_chosen_target_tokens",
        ref_rejected_target_tokens_key: str = "ref_rejected_target_tokens",
        ref_length_asymmetry_key: str = "ref_length_asymmetry",
        ref_logps_provenance_key: str = "ref_logps_provenance_key",
        bucket_by_length: bool = True,
        max_padded_tokens: Optional[int] = DEFAULT_MAX_PADDED_TOKENS,
        max_microbatch_size: Optional[int] = None,
        strict_token_budget: bool = False,
        *args,
        **kwargs,
    ):
        """
        :param hf_model: Hugging Face causal LM identifier or checkpoint directory.
        :param model_revision: Pinned reference revision or a ref resolvable to a commit SHA.
        :param model_params: Additional Hugging Face loader keyword arguments.
        :param torch_dtype: Reference precision (auto, float32, float16 or bfloat16).
        :param padding_side: Pad on the right or left for the forward pass.
        :param pad_token_id: Override the model or processor padding ID.
        :param micro_batch_size: Half the default sequence limit for a forward pass.
        :param max_length: Reject longer sequences without truncation.
        :param vocab_size: Optional exclusive upper bound for input token IDs.
        :param tokenization_settings: JSON metadata describing upstream tokenization.
        :param strict_provenance_revision: Reject unresolved mutable model revisions.
        :param logit_chunk_size: Maximum sequence positions per FP32 logit chunk.
        :param chosen_input_ids_key: Input column of preferred token sequences.
        :param rejected_input_ids_key: Input column of rejected token sequences.
        :param chosen_completion_mask_key: Input column of preferred completion masks.
        :param rejected_completion_mask_key: Input column of rejected completion masks.
        :param ref_chosen_logps_key: Output column for preferred log-probability sums.
        :param ref_rejected_logps_key: Output column for rejected log-probability sums.
        :param ref_chosen_target_tokens_key: Output column for preferred target counts.
        :param ref_rejected_target_tokens_key: Output column for rejected target counts.
        :param ref_length_asymmetry_key: Output column for normalized target count differences.
        :param ref_logps_provenance_key: Output column for the reference provenance digest.
        :param bucket_by_length: Group similar-length sequences within each Ray batch.
        :param max_padded_tokens: Padded tokens per forward pass, or None to disable the limit.
        :param max_microbatch_size: Sequence limit per forward pass, defaulting to twice micro_batch_size.
        :param strict_token_budget: Reject oversized sequences instead of running them alone.
        """
        batch_size = kwargs.get("batch_size")
        if batch_size is None:
            kwargs["batch_size"] = DEFAULT_RAY_BATCH_SIZE
        elif type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be an integer >= 1")
        super().__init__(
            hf_model,
            model_revision,
            model_params,
            torch_dtype,
            padding_side,
            pad_token_id,
            micro_batch_size,
            max_length,
            vocab_size,
            tokenization_settings,
            strict_provenance_revision,
            logit_chunk_size,
            chosen_input_ids_key,
            rejected_input_ids_key,
            chosen_completion_mask_key,
            rejected_completion_mask_key,
            ref_chosen_logps_key,
            ref_rejected_logps_key,
            ref_chosen_target_tokens_key,
            ref_rejected_target_tokens_key,
            ref_length_asymmetry_key,
            ref_logps_provenance_key,
            *args,
            **kwargs,
        )
        self.bucket_by_length = bucket_by_length
        self.max_padded_tokens = max_padded_tokens
        self.max_microbatch_size = max_microbatch_size
        self.effective_max_microbatch_size = (
            max_microbatch_size if max_microbatch_size is not None else 2 * self.micro_batch_size
        )
        self.strict_token_budget = strict_token_budget
        _validate_controls(max_padded_tokens, self.effective_max_microbatch_size, bucket_by_length, strict_token_budget)
        self._last_bucket_plan: Optional[LengthBucketPlan] = None
        self._cumulative_padding_stats = dict(
            batches=0,
            sequences=0,
            real_tokens=0,
            bucketed_padded_tokens=0,
            unbucketed_padded_tokens=0,
            oversized_singletons=0,
        )

    def use_ray_actor(self):
        if self.ray_execution_mode:
            return self.ray_execution_mode == "actor"
        return True

    def _record_plan(self, plan):
        self._last_bucket_plan = plan
        stats = self._cumulative_padding_stats
        stats["batches"] += 1
        stats["sequences"] += plan.total_sequences
        for key in ("real_tokens", "bucketed_padded_tokens", "unbucketed_padded_tokens", "oversized_singletons"):
            stats[key] += getattr(plan, key)

    def process_batched(self, samples, rank=None):
        """Validate all pairs before scoring, then scatter each score back to its original side."""
        if samples:
            missing = [key for key in self.input_keys if key not in samples]
            if missing:
                raise ValueError(f"Missing DPO input columns: {missing}")
            columns = [samples[key] for key in self.input_keys]
            if len({len(column) for column in columns}) != 1:
                raise ValueError("All four DPO input columns must have the same number of rows")
        if not samples or not len(columns[0]):
            samples.update({key: [] for key in self.output_keys})
            self._record_plan(LengthBucketPlan((), 0, 0, 0, 0, 0))
            return samples

        model, pad, vocab, revision, dtype, device = self._get_frozen_model(rank)
        pairs = [validate_dpo_pair(*row, max_length=self.max_length, vocab_size=vocab) for row in zip(*columns)]
        sequences = [seq for pair in pairs for seq in (pair.chosen_ids, pair.rejected_ids)]
        masks = [mask for pair in pairs for mask in (pair.chosen_mask, pair.rejected_mask)]
        plan = plan_length_bucketed_microbatches(
            [len(seq) for seq in sequences],
            max_padded_tokens=self.max_padded_tokens,
            max_microbatch_size=self.effective_max_microbatch_size,
            bucket_by_length=self.bucket_by_length,
            strict_token_budget=self.strict_token_budget,
        )

        seq_logps = [0.0] * len(sequences)
        seq_counts = [0] * len(sequences)
        for indices in plan.microbatches:
            logps, counts = score_causal_lm_sequences(
                model,
                [sequences[i] for i in indices],
                [masks[i] for i in indices],
                pad_token_id=pad,
                padding_side=self.padding_side,
                device=device,
                logit_chunk_size=self.logit_chunk_size,
            )
            for i, logp, count in zip(indices, logps, counts):
                seq_logps[i] = logp
                seq_counts[i] = count

        asymmetries = [compute_length_asymmetry(p.chosen_target_tokens, p.rejected_target_tokens) for p in pairs]
        digests = [
            compute_dpo_provenance_key(
                chosen_input_ids=pair.chosen_ids,
                rejected_input_ids=pair.rejected_ids,
                chosen_completion_mask=pair.chosen_mask,
                rejected_completion_mask=pair.rejected_mask,
                model_name_or_path=self.hf_model,
                model_revision=revision,
                tokenization_settings=self.tokenization_settings,
                padding_side=self.padding_side,
                pad_token_id=pad,
                model_dtype=dtype,
            )
            for pair in pairs
        ]
        outputs = (seq_logps[::2], seq_logps[1::2], seq_counts[::2], seq_counts[1::2], asymmetries, digests)
        self._record_plan(plan)
        samples.update(zip(self.output_keys, outputs))
        return samples
