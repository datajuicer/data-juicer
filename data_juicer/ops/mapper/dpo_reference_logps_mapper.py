import os
from typing import Dict, Optional

from datasets import Value

from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import (
    MODEL_ZOO,
    check_model_home,
    get_model,
    prepare_model,
)
from data_juicer.utils.resource_utils import cuda_device_count

from ..base_op import OPERATORS, Mapper
from ._dpo_reference_logps_utils import (
    compute_dpo_provenance_key,
    compute_length_asymmetry,
    resolve_immutable_model_revision,
    score_causal_lm_sequences,
    validate_dpo_pair,
)

torch = LazyLoader("torch")
transformers = LazyLoader("transformers")
OP_NAME = "dpo_reference_logps_mapper"


def _resolve_pad_token_id(explicit, config, processor):
    if explicit is not None:
        return explicit
    for attribute in ("pad_token_id", "eos_token_id"):
        for source in (config, processor):
            value = getattr(source, attribute, None)
            if isinstance(value, (list, tuple)):
                value = value[0] if value else None
            if value is not None:
                return int(value)
    return 0


@OPERATORS.register_module(OP_NAME)
class DpoReferenceLogpsMapper(Mapper):
    """Compute reusable reference log-probabilities for pretokenized DPO preference pairs.

    Each pair must share a prompt and include an explicit completion mask on each side.
    Outputs include shifted target counts, length asymmetry and a cache provenance key.
    """

    _accelerator = "cuda"
    _batched_op = True
    _supported_exec_modes = ("default",)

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
        :param micro_batch_size: Number of pairs per forward pass.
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
        """
        super().__init__(*args, **kwargs)
        if padding_side not in ("left", "right"):
            raise ValueError("padding_side must be left or right")
        if torch_dtype not in (None, "auto", "float32", "float16", "bfloat16"):
            raise ValueError("torch_dtype must be None, auto, float32, float16 or bfloat16")
        for name, value, minimum in (
            ("micro_batch_size", micro_batch_size, 1),
            ("max_length", max_length, 2),
            ("vocab_size", vocab_size, 1),
            ("pad_token_id", pad_token_id, 0),
            ("logit_chunk_size", logit_chunk_size, 1),
        ):
            if value is None and name in ("max_length", "vocab_size", "pad_token_id"):
                continue
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        self.input_keys = (
            chosen_input_ids_key,
            rejected_input_ids_key,
            chosen_completion_mask_key,
            rejected_completion_mask_key,
        )
        self.output_keys = (
            ref_chosen_logps_key,
            ref_rejected_logps_key,
            ref_chosen_target_tokens_key,
            ref_rejected_target_tokens_key,
            ref_length_asymmetry_key,
            ref_logps_provenance_key,
        )
        if any(not isinstance(key, str) or not key.strip() for key in self.input_keys + self.output_keys):
            raise ValueError("Input and output column names must be non-empty strings")
        if len(set(self.output_keys)) != len(self.output_keys) or set(self.output_keys).intersection(self.input_keys):
            raise ValueError("Output column names must be distinct and cannot overwrite input columns")

        self.hf_model = hf_model
        self.model_params = dict(model_params or {})
        if model_revision is not None:
            self.model_params["revision"] = model_revision.strip()
        self.model_revision = self.model_params.get("revision")
        self.torch_dtype = torch_dtype
        if torch_dtype is not None:
            self.model_params["torch_dtype"] = torch_dtype
        self.padding_side = padding_side
        self.pad_token_id = pad_token_id
        self.micro_batch_size = micro_batch_size
        self.max_length = max_length
        self.vocab_size = vocab_size
        self.tokenization_settings = tokenization_settings
        self.strict_provenance_revision = strict_provenance_revision
        self.logit_chunk_size = logit_chunk_size
        self.model_key = prepare_model(
            model_type="huggingface", pretrained_model_name_or_path=self.hf_model, **self.model_params
        )
        self._model_id = None

    def _get_frozen_model(self, rank=None):
        use_cuda = self.use_cuda()
        devices = cuda_device_count() if use_cuda else 0
        device = f"cuda:{(rank or 0) % devices}" if devices else "cpu"
        model_path = check_model_home(self.hf_model)
        try:
            model, processor = get_model(self.model_key, rank, use_cuda)
        except (OSError, ValueError, ImportError, TypeError) as exc:
            # Local, pretokenized checkpoints may not ship a processor. The
            # standard CUDA loader also sets device_map, which needs accelerate.
            message = str(exc).lower()
            missing_tokenizer_file = (
                isinstance(exc, TypeError)
                and os.path.isdir(model_path)
                and ("nonetype" in message or "not a string" in message)
            )
            if not missing_tokenizer_file and not any(
                term in message for term in ("processor", "tokenizer", "accelerate")
            ):
                raise
            params = self.model_params.copy()
            params.pop("device_map", None)
            dtype = params.get("torch_dtype")
            if isinstance(dtype, str) and dtype != "auto":
                params["torch_dtype"] = getattr(torch, dtype)
            model = transformers.AutoModelForCausalLM.from_pretrained(model_path, **params)
            processor = None
            MODEL_ZOO[self.model_key] = (model, processor)

        if self._model_id != id(model):
            model.eval()
            model.requires_grad_(False)
            dtype = getattr(torch, self.torch_dtype) if self.torch_dtype not in (None, "auto") else None
            model.to(device=device, dtype=dtype)
            self.immutable_revision = resolve_immutable_model_revision(
                model_path, model=model, model_revision=self.model_revision, strict=self.strict_provenance_revision
            )
            self._model_id = id(model)
        parameter = next(model.parameters())
        if parameter.device != torch.device(device):
            model.to(device)
        config = getattr(model, "config", None)
        pad = _resolve_pad_token_id(self.pad_token_id, config, processor)
        vocab_size = self.vocab_size or getattr(config, "vocab_size", None)
        if vocab_size is not None and not 0 <= pad < vocab_size:
            raise ValueError("Resolved pad_token_id is outside the vocabulary")
        model_dtype = str(parameter.dtype).removeprefix("torch.")
        return model, pad, vocab_size, self.immutable_revision, model_dtype, device

    def _get_output_features(self, input_features):
        types = ("float64", "float64", "int64", "int64", "float64", "string")
        return {key: Value(dtype) for key, dtype in zip(self.output_keys, types)}

    def process_batched(self, samples, rank=None):
        """Validate the whole batch, then score interleaved pairs in input order."""
        outputs = {key: [] for key in self.output_keys}
        if not samples:
            samples.update(outputs)
            return samples
        columns = [samples[key] for key in self.input_keys]
        if len({len(column) for column in columns}) != 1:
            raise ValueError("All four DPO input columns must have the same number of rows")
        if not len(columns[0]):
            samples.update(outputs)
            return samples

        model, pad, vocab, revision, dtype, device = self._get_frozen_model(rank)
        pairs = [validate_dpo_pair(*row, max_length=self.max_length, vocab_size=vocab) for row in zip(*columns)]
        chosen, rejected, chosen_counts, rejected_counts, asymmetries, digests = outputs.values()
        for start in range(0, len(pairs), self.micro_batch_size):
            group = pairs[start : start + self.micro_batch_size]
            logps, counts = score_causal_lm_sequences(
                model,
                [seq for pair in group for seq in (pair.chosen_ids, pair.rejected_ids)],
                [mask for pair in group for mask in (pair.chosen_mask, pair.rejected_mask)],
                pad_token_id=pad,
                padding_side=self.padding_side,
                device=device,
                logit_chunk_size=self.logit_chunk_size,
            )
            chosen.extend(logps[::2])
            rejected.extend(logps[1::2])
            chosen_counts.extend(counts[::2])
            rejected_counts.extend(counts[1::2])
            for pair in group:
                asymmetries.append(compute_length_asymmetry(pair.chosen_target_tokens, pair.rejected_target_tokens))
                digests.append(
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
                )
        samples.update(outputs)
        return samples
