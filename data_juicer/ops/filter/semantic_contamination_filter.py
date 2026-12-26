"""Reference indexing and bounded top-one search for benchmark contamination."""

import gzip
import hashlib
import json
import logging
import math
import os
import tempfile
from dataclasses import dataclass, field
from functools import partial
from itertools import islice
from numbers import Real
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
from weakref import WeakKeyDictionary

import numpy as np
from PIL import Image

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.mm_utils import (
    close_video,
    extract_key_frames,
    extract_video_frames_uniformly,
    load_data_with_context,
    load_image,
    load_video,
    remove_special_tokens,
)
from data_juicer.utils.model_utils import check_model_home, get_model, prepare_model
from data_juicer.utils.resource_utils import cuda_device_count

from ..base_op import OPERATORS, Filter

OP_NAME = "semantic_contamination_filter"
logger = logging.getLogger(__name__)
_POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(axis=1, dtype=np.uint8)
_GPU_CACHES = WeakKeyDictionary()


def _dct_basis(size):
    k = np.arange(size)
    basis = np.cos(np.pi / size * k[:, None] * (k + 0.5)) * np.sqrt(2 / size)
    basis[0] /= np.sqrt(2)
    return basis.astype(np.float32)


_DCT = _dct_basis(32)


def compute_phash_uint64(image: Image.Image) -> Tuple[int, bool]:
    """Pack the low-frequency AC coefficients in row-major order with a zero DC bit."""
    pixels = np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BICUBIC), dtype=np.float32)
    # Center first so FP32 roundoff cannot give a constant image a spurious AC signal.
    low = (_DCT @ (pixels - pixels.mean()) @ _DCT.T)[:8, :8]
    ac = low.reshape(-1)[1:]
    median = np.median(ac)
    if np.max(np.abs(ac - median)) <= 1e-6:
        return 0, False
    return int.from_bytes(np.packbits(np.r_[False, ac > median]).tobytes(), "big"), True


def phash_hamming_search_tiled(
    query_hashes: np.ndarray, ref_hashes: np.ndarray, block_size: int = 2048
) -> Tuple[np.ndarray, np.ndarray]:
    """Return minimum Hamming distances and first reference offsets, or (65, -1) for no reference."""
    if block_size < 1:
        raise ValueError("block_size must be positive")
    q = np.asarray(query_hashes, dtype=np.uint64)
    refs = np.asarray(ref_hashes, dtype=np.uint64)
    distances = np.full(len(q), 65, np.int32)
    indices = np.full(len(q), -1, np.int64)
    for i in range(0, len(q), block_size):
        batch = q[i : i + block_size, None]
        best = distances[i : i + block_size]
        for j in range(0, len(refs), block_size):
            xor = batch ^ refs[j : j + block_size]
            tile = _POPCOUNT[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=2, dtype=np.int32)
            offsets = tile.argmin(axis=1)
            values = tile[np.arange(len(batch)), offsets]
            update = values < best
            best[update] = values[update]
            indices[i : i + len(batch)][update] = j + offsets[update]
    return distances, indices


def l2_normalize_rows(matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Normalize finite rows, returning zeros and a false mask for unusable rows."""
    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("Expected a 2D embedding matrix")
    with np.errstate(over="ignore", invalid="ignore"):
        norms = np.linalg.norm(matrix, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12)
    return (
        np.divide(matrix, norms[:, None], out=np.zeros_like(matrix), where=valid[:, None]),
        valid,
    )


def tiled_cosine_top1_search(
    queries: np.ndarray,
    ref_embeddings: np.ndarray,
    device: Optional[str] = None,
    block_size: int = 2048,
    ref_gpu_cache: Optional[dict] = None,
    max_gpu_index_bytes: int = 2 * 1024**3,
) -> Tuple[np.ndarray, np.ndarray]:
    """Find exact top-one dot products of normalized vectors without a full pairwise matrix."""
    import torch

    if block_size < 1:
        raise ValueError("block_size must be positive")
    if (
        queries.ndim != 2
        or ref_embeddings.ndim != 2
        or (len(ref_embeddings) and queries.shape[1] != ref_embeddings.shape[1])
    ):
        raise ValueError("Embedding dimension mismatch")
    scores = np.full(len(queries), -np.inf, np.float32)
    indices = np.full(len(queries), -1, np.int64)
    if not len(queries) or not len(ref_embeddings):
        return scores, indices
    target = torch.device(device or "cpu")
    if target.type == "cuda" and not torch.cuda.is_available():
        target = torch.device("cpu")
    refs = torch.from_numpy(ref_embeddings)
    if target.type == "cuda" and ref_gpu_cache is not None and ref_embeddings.nbytes <= max_gpu_index_bytes:
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        # Store the source identity alongside its copy to prevent reuse after an index change.
        if ref_gpu_cache.get("source") is not ref_embeddings:
            ref_gpu_cache.clear()
            ref_gpu_cache["source"] = ref_embeddings
        if target not in ref_gpu_cache:
            ref_gpu_cache[target] = refs.to(target)
        refs = ref_gpu_cache[target]
    with torch.no_grad():
        for i in range(0, len(queries), block_size):
            q = torch.as_tensor(queries[i : i + block_size], device=target, dtype=torch.float32)
            best = torch.full((len(q),), -torch.inf, device=target, dtype=torch.float32)
            ids = torch.full((len(q),), -1, device=target, dtype=torch.long)
            for j in range(0, len(refs), block_size):
                r = refs[j : j + block_size].to(device=target, dtype=torch.float32)
                values, offsets = (q @ r.T).max(dim=1)
                ids = torch.where(values > best, offsets + j, ids)
                best = torch.maximum(values, best)
            scores[i : i + len(q)] = best.cpu().numpy()
            indices[i : i + len(q)] = ids.cpu().numpy()
    return scores, indices


def _sha256(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


_ARRAYS = (
    "embeddings",
    "emb_benchmark_indices",
    "emb_record_indices",
    "phashes",
    "phash_benchmark_indices",
    "phash_record_indices",
)


@dataclass(eq=False)
class SemanticContaminationIndex:
    """Portable numeric reference arrays and their benchmark/record provenance."""

    modality: str
    model_name: str
    pooling: str
    max_length: int
    video_frame_sampling_method: str
    video_frame_num: int
    dim: int
    index_dtype: str
    benchmark_names: List[str]
    record_ids: List[str]
    benchmark_counts: Dict[str, int]
    embeddings: np.ndarray
    emb_benchmark_indices: np.ndarray
    emb_record_indices: np.ndarray
    phashes: np.ndarray
    phash_benchmark_indices: np.ndarray
    phash_record_indices: np.ndarray
    fingerprint: str = field(init=False)

    def __post_init__(self):
        if self.index_dtype not in ("float16", "float32") or self.embeddings.shape != (len(self.embeddings), self.dim):
            raise ValueError("Invalid embedding shape or index_dtype")
        if (
            self.embeddings.dtype != (self.index_dtype if self.has_embeddings else "float32")
            or self.phashes.dtype != np.uint64
            or self.phashes.ndim != 1
        ):
            raise ValueError("Invalid index array dtype or shape")
        for prefix, size in (("emb", len(self.embeddings)), ("phash", len(self.phashes))):
            for key, limit in (("benchmark", len(self.benchmark_names)), ("record", len(self.record_ids))):
                offsets = getattr(self, f"{prefix}_{key}_indices")
                if offsets.dtype != np.int32 or offsets.shape != (size,) or np.any((offsets < 0) | (offsets >= limit)):
                    raise ValueError(f"Invalid {prefix} {key} indices")
        digest = hashlib.sha256(json.dumps(self._metadata(), sort_keys=True).encode())
        for name in _ARRAYS:
            digest.update(np.ascontiguousarray(getattr(self, name)).reshape(-1).view(np.uint8))
        self.fingerprint = digest.hexdigest()

    @property
    def has_embeddings(self):
        return len(self.embeddings) > 0

    @property
    def has_phashes(self):
        return len(self.phashes) > 0

    def _metadata(self):
        return {k: v for k, v in vars(self).items() if k not in _ARRAYS and k != "fingerprint"}

    def save(self, index_path: str):
        """Publish the manifest last so interrupted updates fail checksum validation."""
        root = Path(index_path)
        root.mkdir(parents=True, exist_ok=True)
        temporary = []
        try:
            with tempfile.NamedTemporaryFile(dir=root, suffix=".tmp", delete=False) as out:
                temporary.append(Path(out.name))
                np.savez(out, **{name: getattr(self, name) for name in _ARRAYS})
                out.flush()
                os.fsync(out.fileno())
                out.seek(0)
                checksum = _sha256(out)
            manifest = dict(
                self._metadata(),
                format_version=1,
                arrays_sha256=checksum,
                source_fingerprint=self.fingerprint,
                has_embeddings=self.has_embeddings,
                has_phashes=self.has_phashes,
                num_embeddings=len(self.embeddings),
                num_phashes=len(self.phashes),
            )
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, suffix=".tmp", delete=False) as out:
                temporary.append(Path(out.name))
                json.dump(manifest, out, sort_keys=True)
                out.flush()
                os.fsync(out.fileno())
            os.replace(temporary[0], root / "index.npz")
            os.replace(temporary[1], root / "manifest.json")
        finally:
            for path in temporary:
                path.unlink(missing_ok=True)

    @classmethod
    def load(
        cls,
        index_path: str,
        expected_modality: str,
        expected_model_name: Optional[str] = None,
        expected_pooling: Optional[str] = None,
        expected_dim: Optional[int] = None,
    ):
        root = Path(index_path)
        if not all((root / name).is_file() for name in ("manifest.json", "index.npz")):
            raise ValueError("Index requires manifest.json and index.npz")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if not isinstance(manifest, dict) or manifest.pop("format_version", None) != 1:
            raise ValueError("Unsupported index format_version")
        expected = {"modality": expected_modality}
        if expected_model_name and manifest.get("model_name"):
            expected["model_name"] = expected_model_name
        if expected_modality == "text" and expected_pooling is not None:
            expected["pooling"] = expected_pooling
        if expected_dim is not None and manifest.get("has_embeddings"):
            expected["dim"] = expected_dim
        for key, value in expected.items():
            if manifest.get(key) != value:
                raise ValueError(f"Index {key} mismatch: expected {value!r}, got {manifest.get(key)!r}")
        with (root / "index.npz").open("rb") as stream:
            if _sha256(stream) != manifest.pop("arrays_sha256", None):
                raise ValueError("Index SHA-256 checksum mismatch")
            stream.seek(0)
            with np.load(stream, allow_pickle=False) as archive:
                if set(archive.files) != set(_ARRAYS):
                    raise ValueError("Unexpected index arrays")
                arrays = {key: archive[key] for key in _ARRAYS}
        for name in ("embeddings", "phashes"):
            count = len(arrays[name])
            if manifest.pop("num_" + name, None) != count or manifest.pop("has_" + name, None) != bool(count):
                raise ValueError(f"Invalid index {name} count")
        fingerprint = manifest.pop("source_fingerprint", None)
        try:
            index = cls(**manifest, **arrays)
        except (TypeError, IndexError) as exc:
            raise ValueError("Invalid index manifest or arrays") from exc
        if index.fingerprint != fingerprint:
            raise ValueError("Index source fingerprint mismatch")
        return index


def _field(row, key):
    if key in row:
        return row.get(key)
    for part in key.split("."):
        if not isinstance(row, dict):
            return None
        row = row.get(part)
    return row


def _records(path, text_key):
    if not path.is_file():
        raise ValueError(f"Benchmark file does not exist: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches():
            yield from batch.to_pylist()
        return
    opener = gzip.open if suffix == ".gz" else open
    if suffix == ".gz":
        suffix = path.with_suffix("").suffix.lower()
    if suffix not in (".json", ".jsonl", ".txt"):
        raise ValueError(f"Unsupported benchmark file format: {path}")
    with opener(path, "rt", encoding="utf-8") as stream:
        if suffix == ".json":
            payload = json.load(stream)
            rows = payload if isinstance(payload, list) else [payload]
        else:
            rows = (json.loads(line) if suffix == ".jsonl" else line.strip() for line in stream if line.strip())
        for row in rows:
            if isinstance(row, str):
                row = {text_key: row}
            if not isinstance(row, dict):
                raise ValueError(f"Expected a benchmark object or text in {path}")
            yield row


def iter_eval_records(eval_datasets, benchmark_id_key="id", benchmark_text_key="text"):
    """Yield benchmark name, string record ID and row in deterministic source order."""
    if isinstance(eval_datasets, str):
        eval_datasets = [eval_datasets]
    if isinstance(eval_datasets, list):
        sources = {}
        for path in eval_datasets:
            if not isinstance(path, str):
                raise ValueError("Expected benchmark paths")
            name = Path(path[:-3] if path.lower().endswith(".gz") else path).stem
            if name in sources:
                raise ValueError(f"Duplicate benchmark name: {name}")
            sources[name] = path
    elif isinstance(eval_datasets, dict):
        sources = eval_datasets
    else:
        raise ValueError("eval_datasets must be a path, list or mapping")
    for name, path in sources.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(path, str):
            raise ValueError("Expected benchmark names and paths")
        for idx, row in enumerate(_records(Path(path), benchmark_text_key)):
            rid = _field(row, benchmark_id_key)
            yield name, str(rid) if rid is not None else f"{name}:{idx}", row


def _prepare_text_encoder(pretrained_model_name_or_path, trust_remote_code=False, device="cpu"):
    from transformers import AutoModel, AutoTokenizer

    path = check_model_home(pretrained_model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    model = AutoModel.from_pretrained(path, trust_remote_code=trust_remote_code)
    return model.eval().to(device), tokenizer


def _vision_features(model, pixels):
    project = not hasattr(model, "get_image_features")
    encoder = model.vision_model if project else model.get_image_features
    result = encoder(pixel_values=pixels)
    for key in ("image_embeds", "pooler_output"):
        if getattr(result, key, None) is not None:
            result = getattr(result, key)
            break
    else:
        if hasattr(result, "last_hidden_state"):
            result = result.last_hidden_state[:, 0]
    if project and hasattr(model, "visual_projection"):
        result = model.visual_projection(result)
    return result


def _model_device(model):
    device = getattr(model, "device", None)
    if device is not None:
        return device
    parameter = next(model.parameters(), None) if hasattr(model, "parameters") else None
    return parameter.device if parameter is not None else "cpu"


def _encode_batch(model, processor, items, modality, pooling, max_length):
    import torch

    model.eval()
    device = _model_device(model)
    with torch.no_grad():
        if modality == "text":
            inputs = processor(
                items,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            inputs = {key: value.to(device) for key, value in inputs.items()}
            hidden = model(**inputs).last_hidden_state.float()
            if pooling == "cls":
                vectors = hidden[:, 0]
            else:
                mask = inputs["attention_mask"].unsqueeze(-1)
                vectors = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1e-9)
        else:
            pixels = processor(images=items, return_tensors="pt")["pixel_values"].to(device)
            vectors = _vision_features(model, pixels)
        if not torch.is_tensor(vectors) or vectors.ndim != 2 or len(vectors) != len(items):
            raise ValueError("Encoder must return one vector per input")
        return l2_normalize_rows(vectors.float().cpu().numpy())


def _batches(items, size):
    it = iter(items)
    while batch := list(islice(it, size)):
        yield batch


def _as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, (str, bytes)) else list(value)


@OPERATORS.register_module(OP_NAME)
class SemanticContaminationFilter(Filter):
    """Detect benchmark overlap in text, images, video frames or precomputed embeddings.

    Search external references in bounded tiles. Keep per-row provenance in stats
    and optionally retain contaminated rows for auditing.
    """

    _accelerator = "cuda"
    _batched_op = False
    _supported_exec_modes = ("default",)
    _NON_FINGERPRINT_ATTRS = Filter._NON_FINGERPRINT_ATTRS | {"_index"}

    def __init__(
        self,
        eval_datasets: Optional[Union[str, List[str], Dict[str, str]]] = None,
        modality: str = "text",
        model_path: Optional[str] = None,
        embedding_key: Optional[str] = None,
        benchmark_embedding_key: Optional[str] = None,
        benchmark_id_key: str = "id",
        benchmark_text_key: str = "text",
        benchmark_image_key: str = "images",
        benchmark_video_key: str = "videos",
        index_path: Optional[str] = None,
        rebuild_index: bool = False,
        index_dtype: str = "float32",
        similarity_threshold: float = 0.85,
        pooling: str = "mean",
        max_length: int = 512,
        encode_batch_size: int = 32,
        block_size: int = 2048,
        max_gpu_index_bytes: int = 2147483648,
        enable_phash_prefilter: bool = True,
        phash_threshold: int = 6,
        refine_with_embedding: bool = False,
        image_aggregation: str = "max",
        video_aggregation: str = "max",
        video_frame_sampling_method: str = "uniform",
        video_frame_num: int = 3,
        trust_remote_code: bool = False,
        audit_only: bool = False,
        score_key: str = StatsKeys.semantic_contamination_score,
        matched_benchmark_key: str = StatsKeys.semantic_contamination_matched_benchmark,
        matched_id_key: str = StatsKeys.semantic_contamination_matched_id,
        match_stage_key: str = StatsKeys.semantic_contamination_match_stage,
        *args,
        **kwargs,
    ):
        """
        :param eval_datasets: Reference file, list of paths or benchmark name to path mapping.
        :param modality: One of text, embedding, image or video.
        :param model_path: Local or Hugging Face encoder. Omit for hash-only or precomputed input.
        :param embedding_key: Query vector field, optionally dotted.
        :param benchmark_embedding_key: Reference vector field. Defaults to embedding_key.
        :param benchmark_id_key: Reference identifier field.
        :param benchmark_text_key: Reference text field.
        :param benchmark_image_key: Reference image path field.
        :param benchmark_video_key: Reference video path field.
        :param index_path: Directory for a reusable reference index.
        :param rebuild_index: Replace a saved index using eval_datasets.
        :param index_dtype: Embedding storage precision, float32 or float16.
        :param similarity_threshold: Inclusive cosine threshold for contamination.
        :param pooling: Mean or cls text pooling.
        :param max_length: Token limit including special tokens.
        :param encode_batch_size: Maximum number of inputs per encoder call.
        :param block_size: Maximum query and reference tile length.
        :param max_gpu_index_bytes: GPU staging budget. Zero disables staging.
        :param enable_phash_prefilter: Try perceptual hashes before vision inference.
        :param phash_threshold: Inclusive maximum Hamming distance.
        :param refine_with_embedding: Always verify visual matches using embeddings.
        :param image_aggregation: Max or avg over image nearest-neighbor scores.
        :param video_aggregation: Max or avg over sampled frame scores.
        :param video_frame_sampling_method: Uniform or all_keyframes sampling.
        :param video_frame_num: Requested number of frames for uniform sampling.
        :param trust_remote_code: Allow custom encoder code.
        :param audit_only: Retain all rows after scoring.
        :param score_key: Stats key for similarity.
        :param matched_benchmark_key: Stats key for nearest benchmark.
        :param matched_id_key: Stats key for nearest ID.
        :param match_stage_key: Stats key for the decision stage.
        """
        if kwargs.get("batch_mode") is None:
            kwargs["batch_mode"] = True
        super().__init__(*args, **kwargs)
        choices = {
            "modality": (modality, ("embedding", "text", "image", "video")),
            "index_dtype": (index_dtype, ("float32", "float16")),
            "pooling": (pooling, ("mean", "cls")),
            "video_frame_sampling_method": (
                video_frame_sampling_method,
                ("uniform", "all_keyframes"),
            ),
            "image_aggregation": (image_aggregation, ("max", "avg")),
            "video_aggregation": (video_aggregation, ("max", "avg")),
        }
        for name, (value, allowed) in choices.items():
            if value not in allowed:
                raise ValueError(f"{name} must be one of {allowed}")
        for name, value in (
            ("encode_batch_size", encode_batch_size),
            ("max_length", max_length),
            ("block_size", block_size),
            ("video_frame_num", video_frame_num),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(max_gpu_index_bytes) is not int or max_gpu_index_bytes < 0:
            raise ValueError("max_gpu_index_bytes must be a nonnegative integer")
        if type(phash_threshold) is not int or not 0 <= phash_threshold <= 64:
            raise ValueError("phash_threshold must be an integer in [0,64]")
        for name, value in (
            ("audit_only", audit_only),
            ("trust_remote_code", trust_remote_code),
            ("enable_phash_prefilter", enable_phash_prefilter),
            ("refine_with_embedding", refine_with_embedding),
            ("rebuild_index", rebuild_index),
        ):
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean")
        for name, value in (
            ("model_path", model_path),
            ("index_path", index_path),
            ("embedding_key", embedding_key),
            ("benchmark_embedding_key", benchmark_embedding_key),
        ):
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a nonempty string")
        if (
            isinstance(similarity_threshold, bool)
            or not isinstance(similarity_threshold, Real)
            or not -1 <= similarity_threshold <= 1
        ):
            raise ValueError("similarity_threshold must be in [-1,1]")
        if eval_datasets is not None or index_path is not None:
            if modality == "embedding" and not (embedding_key and embedding_key.strip()):
                raise ValueError("embedding_key is required for precomputed embeddings")
            if modality == "text" and not (model_path and model_path.strip()):
                raise ValueError("model_path is required for text")
            if (
                modality in ("image", "video")
                and not model_path
                and (not enable_phash_prefilter or refine_with_embedding)
            ):
                raise ValueError("Visual processing without model_path requires pHash only")
        if rebuild_index and eval_datasets is None:
            raise ValueError("rebuild_index requires eval_datasets")
        self.modality = modality
        self.model_path = model_path
        self.embedding_key = embedding_key
        self.benchmark_embedding_key = benchmark_embedding_key or embedding_key
        self.benchmark_text_key = benchmark_text_key
        self.benchmark_image_key = benchmark_image_key
        self.benchmark_video_key = benchmark_video_key
        self.pooling = pooling
        self.max_length = max_length
        self.encode_batch_size = encode_batch_size
        self.block_size = block_size
        self.max_gpu_index_bytes = max_gpu_index_bytes
        self.similarity_threshold = similarity_threshold
        self.enable_phash_prefilter = enable_phash_prefilter
        self.phash_threshold = phash_threshold
        self.refine_with_embedding = refine_with_embedding
        self.aggregation = video_aggregation if modality == "video" else image_aggregation
        self.video_frame_sampling_method = video_frame_sampling_method
        self.video_frame_num = video_frame_num
        self.trust_remote_code = trust_remote_code
        self.audit_only = audit_only
        self.score_key = score_key
        self.match_stage_key = match_stage_key
        self.matched_benchmark_key = matched_benchmark_key
        self.matched_id_key = matched_id_key
        self._stats_keys = (
            score_key,
            matched_benchmark_key,
            matched_id_key,
            match_stage_key,
        )
        if not all(isinstance(k, str) and k.strip() for k in self._stats_keys) or len(set(self._stats_keys)) != 4:
            raise ValueError("Four distinct nonempty stats keys are required")

        self.model_key = None
        if modality == "text" and model_path:
            self.model_key = partial(
                _prepare_text_encoder,
                pretrained_model_name_or_path=self.model_path,
                trust_remote_code=self.trust_remote_code,
            )
        elif modality in ("image", "video") and model_path:
            self.model_key = prepare_model(
                model_type="huggingface",
                pretrained_model_name_or_path=self.model_path,
                trust_remote_code=self.trust_remote_code,
            )
        has_manifest = index_path is not None and (Path(index_path) / "manifest.json").is_file()
        if index_path is not None and eval_datasets is None and not has_manifest:
            raise ValueError("index_path has no manifest.json. Provide a saved index or eval_datasets to build one.")
        if has_manifest and not rebuild_index:
            self._index = SemanticContaminationIndex.load(index_path, modality, model_path, pooling)
            self._check_index()
        else:
            if eval_datasets is None:
                logger.warning("No benchmark configured. Keeping all rows.")
                records = ()
            else:
                records = iter_eval_records(eval_datasets, benchmark_id_key, benchmark_text_key)
            self._index = self._build_index(records, index_dtype)
            if eval_datasets is not None and not (self._index.has_embeddings or self._index.has_phashes):
                logger.warning("eval_datasets produced no embeddings or pHashes. Check the reference fields and data.")
            if index_path and eval_datasets is not None:
                self._index.save(index_path)
        self._index_fingerprint = self._index.fingerprint

    def _check_index(self):
        index = self._index
        if self.modality == "text" and index.max_length != self.max_length:
            raise ValueError("Index max_length mismatch")
        if self.modality == "video" and (
            self.video_frame_sampling_method,
            self.video_frame_num,
        ) != (
            index.video_frame_sampling_method,
            index.video_frame_num,
        ):
            raise ValueError("Index video sampling mismatch")
        if self.modality in ("image", "video"):
            if self.model_path and not index.model_name:
                raise ValueError("Rebuild the pHash-only index with a vision model")
            if not self.model_path and not index.has_phashes and index.has_embeddings:
                raise ValueError("Index contains no perceptual hashes")
            if self.enable_phash_prefilter and not index.has_phashes and index.has_embeddings:
                logger.warning("Loaded visual index contains no pHashes. Skipping the prefilter and using embeddings.")

    def _items(self, row, reference=False, context=False):
        if self.modality == "embedding":
            value = _field(row, self.benchmark_embedding_key if reference else self.embedding_key)
            if value is not None:
                vector = np.asarray(value, dtype=np.float32)
                if vector.ndim != 1:
                    raise ValueError("Expected a one-dimensional embedding")
                if vector.size:
                    yield vector
        elif self.modality == "text":
            text = _field(row, self.benchmark_text_key if reference else self.text_key)
            if isinstance(text, str):
                text = remove_special_tokens(text).strip()
                if text:
                    yield text
        elif self.modality == "image":
            paths = _as_list(_field(row, self.benchmark_image_key if reference else self.image_key))
            blobs = _as_list(row.get(self.image_bytes_key))
            if paths and all(paths) and len(paths) == len(set(paths)) and len(blobs) <= len(paths):
                # Normalize scalar bytes for the shared loader. Inline data is private to this row.
                source = {**row, self.image_bytes_key: blobs} if blobs else row
                _, images = load_data_with_context(
                    source, context and not blobs, paths, load_image, mm_bytes_key=self.image_bytes_key
                )
                for path in paths:
                    yield images[path]
                return
            # The context helper keys its result by path. Byte slots may share a path
            # yet carry different images, so keep them independent of the path cache.
            for i in range(max(len(paths), len(blobs))):
                if i < len(blobs) and isinstance(blobs[i], bytes):
                    yield load_image(blobs[i])
                elif i < len(paths) and paths[i]:
                    _, images = load_data_with_context(row, context, [paths[i]], load_image)
                    yield images[paths[i]]
        else:
            for path in _as_list(_field(row, self.benchmark_video_key if reference else self.video_key)):
                if not path:
                    continue
                _, videos = load_data_with_context(row, context, [path], load_video)
                container = videos[path]
                try:
                    if self.video_frame_sampling_method == "uniform":
                        frames = extract_video_frames_uniformly(container, self.video_frame_num)
                    else:
                        frames = extract_key_frames(container)
                    images = [frame.to_image() for frame in frames]
                finally:
                    if not context:
                        close_video(container)
                yield from images

    def _encode(self, items, rank):
        if self.modality == "embedding":
            if len({len(vector) for vector in items}) != 1:
                raise ValueError("Embedding dimension mismatch")
            return l2_normalize_rows(items)
        model, processor = get_model(model_key=self.model_key, rank=rank, use_cuda=self.use_cuda())
        return _encode_batch(model, processor, items, self.modality, self.pooling, self.max_length)

    def _build_index(self, records, index_dtype):
        names, ids, counts = [], [], {}
        blocks, emb_refs, hashes, hash_refs = [], [], [], []

        def inputs():
            for name, rid, row in records:
                if name not in counts:
                    names.append(name)
                    counts[name] = 0
                counts[name] += 1
                ref = (len(names) - 1, len(ids))
                ids.append(rid)
                for item in self._items(row, reference=True):
                    if self.modality in ("image", "video") and self.enable_phash_prefilter:
                        value, valid = compute_phash_uint64(item)
                        if valid:
                            hashes.append(value)
                            hash_refs.append(ref)
                    if self.model_key is not None or self.modality == "embedding":
                        yield ref, item

        for batch in _batches(inputs(), self.encode_batch_size):
            refs, items = zip(*batch)
            vectors, valid = self._encode(list(items), None)
            if blocks and blocks[0].shape[1] != vectors.shape[1]:
                raise ValueError("Reference embedding dimension mismatch")
            if valid.any():
                blocks.append(vectors[valid].astype(index_dtype, copy=False))
                emb_refs.extend(ref for ref, ok in zip(refs, valid) if ok)
        embeddings = np.concatenate(blocks) if blocks else np.empty((0, 0), np.float32)
        emb_bench, emb_record = np.asarray(emb_refs, np.int32).reshape(-1, 2).T
        hash_bench, hash_record = np.asarray(hash_refs, np.int32).reshape(-1, 2).T
        return SemanticContaminationIndex(
            modality=self.modality,
            model_name=self.model_path or "",
            pooling=self.pooling,
            max_length=self.max_length,
            video_frame_sampling_method=self.video_frame_sampling_method,
            video_frame_num=self.video_frame_num,
            dim=embeddings.shape[1],
            index_dtype=index_dtype,
            benchmark_names=names,
            record_ids=ids,
            benchmark_counts=counts,
            embeddings=embeddings,
            emb_benchmark_indices=emb_bench,
            emb_record_indices=emb_record,
            phashes=np.asarray(hashes, np.uint64),
            phash_benchmark_indices=hash_bench,
            phash_record_indices=hash_record,
        )

    def _cached(self, stats):
        score, benchmark, rid, stage = (stats.get(key) for key in self._stats_keys)
        return (
            isinstance(score, Real)
            and not isinstance(score, bool)
            and math.isfinite(score)
            and isinstance(benchmark, str)
            and isinstance(rid, str)
            and isinstance(stage, str)
            and bool(stage)
        )

    def _aggregate(self, matches, stage):
        # For avg, provenance still identifies the strongest individual match.
        index = self._index
        score, offset = max(matches, key=lambda pair: pair[0])
        if self.aggregation == "avg":
            score = sum(value for value, _ in matches) / len(matches)
        if stage == "phash":
            threshold = 1 - self.phash_threshold / 64
            benchmarks, records = (
                index.phash_benchmark_indices,
                index.phash_record_indices,
            )
        else:
            threshold = self.similarity_threshold
            benchmarks, records = index.emb_benchmark_indices, index.emb_record_indices
        return (
            float(score),
            index.benchmark_names[benchmarks[offset]],
            index.record_ids[records[offset]],
            stage if score >= threshold else "none",
        )

    def _hash_matches(self, items):
        owners, hashes = [], []
        for owner, item in items:
            value, valid = compute_phash_uint64(item)
            if valid:
                owners.append(owner)
                hashes.append(value)
        distances, offsets = phash_hamming_search_tiled(hashes, self._index.phashes, self.block_size)
        matches = {}
        for owner, distance, offset in zip(owners, distances, offsets):
            matches.setdefault(owner, []).append((1 - int(distance) / 64, offset))
        return matches

    def _embedding_matches(self, items, rank):
        index = self._index
        device, cache = "cpu", None
        if self.use_cuda():
            device = f"cuda:{(rank or 0) % max(cuda_device_count(), 1)}"
            cache = _GPU_CACHES.setdefault(index, {})
        matches = {}
        for batch in _batches(items, self.encode_batch_size):
            owners, inputs = zip(*batch)
            vectors, valid = self._encode(list(inputs), rank)
            if vectors.shape[1] != index.dim:
                raise ValueError(f"Embedding dimension mismatch: expected {index.dim}, got {vectors.shape[1]}")
            scores, offsets = tiled_cosine_top1_search(
                vectors[valid],
                index.embeddings,
                device,
                self.block_size,
                cache,
                self.max_gpu_index_bytes,
            )
            for i, score, offset in zip(np.flatnonzero(valid), scores, offsets):
                matches.setdefault(owners[i], []).append((float(score), offset))
        return matches

    def _score_items(self, items, rank):
        index = self._index
        results = {}
        if self.enable_phash_prefilter and index.has_phashes:
            for i, matches in self._hash_matches(items).items():
                result = self._aggregate(matches, "phash")
                if not self.model_path or (
                    not self.refine_with_embedding and self.aggregation == "max" and result[-1] == "phash"
                ):
                    results[i] = result
        if index.has_embeddings and (self.model_key is not None or self.modality == "embedding"):
            remaining = (pair for pair in items if pair[0] not in results)
            for i, matches in self._embedding_matches(remaining, rank).items():
                results[i] = self._aggregate(matches, "embedding")
        return results

    def _score_batch_rows(self, rows, rank, context):
        pending = {}
        for i, row in enumerate(rows):
            stats = row.get(Fields.stats)
            if isinstance(stats, dict) and self._cached(stats):
                continue
            pending[i] = dict(stats) if isinstance(stats, dict) else {}
        results = {}
        if pending and (self._index.has_phashes or self._index.has_embeddings):
            items = [(i, item) for i in pending for item in self._items(rows[i], context=context)]
            results = self._score_items(items, rank)
        # Publish only after success. A failed decode must not leave a cached clean verdict.
        for i, stats in pending.items():
            stats.update(zip(self._stats_keys, results.get(i, (0.0, "", "", "none"))))
            rows[i][Fields.stats] = stats

    def compute_stats_single(self, sample, rank=None, context=False):
        self._score_batch_rows([sample], rank, context)
        return sample

    def compute_stats_batched(self, samples, rank=None, context=False):
        count = len(next(iter(samples.values()), []))
        rows = [{key: column[i] for key, column in samples.items()} for i in range(count)]
        if context:
            for row in rows:
                if row.get(Fields.context) is None:
                    row[Fields.context] = {}
        self._score_batch_rows(rows, rank, context)
        samples[Fields.stats] = [row[Fields.stats] for row in rows]
        if context or Fields.context in samples:
            samples[Fields.context] = [row.get(Fields.context, {}) for row in rows]
        return samples

    def process_single(self, sample) -> bool:
        stats = sample.get(Fields.stats) or {}
        return self.audit_only or stats.get(self.match_stage_key) not in ("phash", "embedding")

    def process_batched(self, samples) -> List[bool]:
        return [self.process_single({Fields.stats: stats}) for stats in samples[Fields.stats]]

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        try:
            return super().run(dataset, exporter=exporter, tracer=tracer, reduce=reduce)
        finally:
            _GPU_CACHES.pop(self._index, None)
