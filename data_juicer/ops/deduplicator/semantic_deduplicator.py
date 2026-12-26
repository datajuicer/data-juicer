"""Semantic deduplication with bounded pairwise similarity tiles."""

from importlib.util import find_spec
from numbers import Integral, Real
from typing import Dict, Optional

import numpy as np
from datasets import Features, Sequence, Value
from loguru import logger
from pydantic import PositiveInt

from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.constant import Fields
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import (
    close_video,
    extract_key_frames,
    extract_video_frames_uniformly,
    load_image,
    load_mm_bytes_from_sample,
    load_video,
)
from data_juicer.utils.model_utils import free_models, get_model, prepare_model

from ..base_op import OP, OPERATORS, Deduplicator

torch = LazyLoader("torch")
OP_NAME = "semantic_deduplicator"
DEFAULT_TEXT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_VISION_MODEL = "openai/clip-vit-base-patch32"
_SCRATCH = "__dj__semantic_embedding__"
_POSITION = "_dj_sem_row_idx"


def _nested(value, parts):
    for part in parts:
        if not isinstance(value, dict):
            return None
        value = value.get(part)
    return value


def _extract_nested_values(dataset, key_path):
    """Stream one logical column, respecting any HF selection or shuffle."""
    top, *parts = key_path.split(".")
    if top not in dataset.column_names:
        for _ in range(len(dataset)):
            yield None
        return
    for value in iter_column(dataset, top, batch_size=1024):
        yield _nested(value, parts)


def _normalize_vector(raw):
    if raw is None:
        return None
    try:
        vector = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError, OverflowError):
        return None
    if vector.ndim != 1 or not vector.size:
        return None
    norm = np.linalg.norm(vector)
    if not np.isfinite(norm) or norm <= 1e-12:
        return None
    return (vector / norm).astype(np.float32)


def _prepare_normalized_embeddings(raw_vectors):
    """Return original valid positions, a dense unit matrix and invalid positions."""
    valid, invalid, vectors = [], [], []
    for i, raw in enumerate(raw_vectors):
        vector = _normalize_vector(raw)
        if vector is None:
            invalid.append(i)
            continue
        if vectors and vector.size != vectors[0].size:
            raise ValueError(f"Inconsistent embedding dimensions at row {i}: {vector.size} vs {vectors[0].size}")
        valid.append(i)
        vectors.append(vector)
    matrix = np.stack(vectors) if vectors else np.empty((0, 0), dtype=np.float32)
    return np.asarray(valid, dtype=np.int64), matrix, np.asarray(invalid, dtype=np.int64)


def _spherical_kmeans(embeddings, num_clusters, max_iter, seed, use_cuda, chunk_size):
    """Assign unit vectors in chunks, keeping only one similarity tile at a time."""
    n = len(embeddings)
    k = min(num_clusters, n)
    if not k:
        return np.empty(0, dtype=np.int64), embeddings.copy(), np.empty(0, dtype=np.float32)
    rng = np.random.Generator(np.random.PCG64(seed))
    initial = rng.choice(n, k, replace=False)
    use_torch = use_cuda or find_spec("torch") is not None
    x = torch.as_tensor(embeddings, device="cuda" if use_cuda else "cpu") if use_torch else embeddings
    centers = x[initial]
    previous = None
    labels = np.zeros(n, dtype=np.int64)
    scores = np.empty(n, dtype=np.float32)
    for _ in range(max_iter):
        if k > 1:
            for start in range(0, n, chunk_size):
                rows = slice(start, start + chunk_size)
                sim = x[rows] @ centers.T
                if use_torch:
                    best, ids = sim.max(dim=1)
                    labels[rows], scores[rows] = ids.cpu().numpy(), best.cpu().numpy()
                else:
                    labels[rows] = sim.argmax(axis=1)
                    scores[rows] = sim[np.arange(len(sim)), labels[rows]]
                del sim
        if previous is not None and np.array_equal(previous, labels):
            break
        previous = labels.copy()
        # Stable grouping avoids nondeterministic atomic additions on CUDA.
        counts = np.bincount(labels, minlength=k)
        if k == 1:
            sums = x.sum(axis=0, keepdims=True)
        else:
            order = np.argsort(labels, kind="stable")
            if use_torch:
                sums = torch.segment_reduce(x[order], "sum", lengths=torch.as_tensor(counts, device=x.device))
            else:
                sums = np.zeros_like(centers)
                offsets = np.cumsum(counts) - counts
                sums[counts > 0] = np.add.reduceat(x[order], offsets[counts > 0], axis=0)
        if use_torch:
            centers = torch.nn.functional.normalize(sums, dim=1)
        else:
            centers = sums / np.maximum(np.linalg.norm(sums, axis=1, keepdims=True), 1e-12)
        empty = np.flatnonzero(counts == 0)
        if empty.size:
            centers[empty] = x[np.argsort(scores, kind="stable")[: len(empty)]]
        if k == 1:
            break

    for start in range(0, n, chunk_size):
        rows = slice(start, start + chunk_size)
        cosines = (x[rows] * centers[labels[rows]]).sum(axis=1)
        scores[rows] = cosines.cpu().numpy() if use_torch else cosines
    return labels, centers.cpu().numpy() if use_torch else centers, scores


def _order_cluster_indices(local_indices, orig_row_indices, cos_to_centroid, keep_method, quality_scores):
    """Order valid-vector positions by priority, breaking ties by logical row."""
    original = orig_row_indices[local_indices]
    if keep_method == "first":
        return local_indices[np.argsort(original)]
    if keep_method == "quality_score":
        scores = np.asarray([quality_scores[i] for i in original], dtype=np.float64)
        key = np.where(np.isfinite(scores), -scores, np.inf)
    else:
        key = cos_to_centroid[local_indices]
        if keep_method == "centroid":
            key = -key
    return local_indices[np.lexsort((original, key))]


def _deduplicate_cluster_tiled(sorted_embeddings, eps, block_size, use_cuda):
    """Compare each vector with all earlier vectors, including ones already dropped."""
    n = len(sorted_embeddings)
    if use_cuda:
        x = torch.as_tensor(sorted_embeddings, device="cuda")
        maxima = x.new_full((n,), -float("inf"))
        best = torch.full((n,), -1, device=x.device, dtype=torch.long)
    else:
        x = sorted_embeddings
        maxima = np.full(n, -np.inf, dtype=np.float32)
        best = np.full(n, -1, dtype=np.int64)
    for start in range(0, n, block_size):
        query = x[start : start + block_size]
        for col in range(start, n, block_size):
            target = slice(col, col + block_size)
            tile = query @ x[target].T
            if use_cuda:
                tile.clamp_(-1, 1)
                if start == col:
                    tile.masked_fill_(torch.ones_like(tile, dtype=torch.bool).tril_(), -float("inf"))
                values, indices = tile.max(dim=0)
                where = torch.where
            else:
                np.clip(tile, -1, 1, out=tile)
                if start == col:
                    axis = np.arange(len(tile))
                    tile[axis[:, None] >= axis] = -np.inf
                indices = tile.argmax(axis=0)
                values = tile[indices, np.arange(tile.shape[1])]
                where = np.where
            del tile
            better = values > maxima[target]
            best[target] = where(better, start + indices, best[target])
            maxima[target] = where(better, values, maxima[target])
    threshold = np.float32(1.0 - (eps if eps else 1e-6))
    keep = maxima < (float(threshold) if use_cuda else threshold)
    if use_cuda:
        return keep.cpu().numpy(), best.cpu().numpy()
    return keep, best


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


@OPERATORS.register_module(OP_NAME)
class SemanticDeduplicator(Deduplicator):
    """Remove semantic duplicates using cosine similarity between text, image or video embeddings.

    Use precomputed vectors or encode one modality per run. Within each spherical
    k-means cluster, drop a row if any higher-priority row meets the similarity
    threshold. Missing or invalid vectors survive, and output follows input order.
    Multiple clusters trade recall across cluster boundaries for fewer comparisons.
    """

    _accelerator = "cuda"
    _batched_op = True

    def __init__(
        self,
        eps: float = 0.05,
        modality: str = "text",
        embedding_key: Optional[str] = None,
        model_name_or_path: Optional[str] = None,
        num_clusters: int = 1,
        kmeans_max_iter: int = 20,
        block_size: int = 2048,
        keep_method: str = "farthest",
        quality_score_key: Optional[str] = None,
        frame_sampling_method: str = "all_keyframes",
        frame_num: PositiveInt = 3,
        max_length: PositiveInt = 512,
        pooling_method: str = "mean",
        seed: int = 42,
        trust_remote_code: bool = False,
        model_params: Optional[Dict] = None,
        *args,
        **kwargs,
    ):
        """Configure embedding and within-cluster duplicate removal.

        :param eps: Maximum cosine distance in [0, 2]. Zero allows 1e-6 roundoff.
        :param modality: Encode text, image or video when vectors are absent.
        :param embedding_key: Optional dotted column path to supplied vectors.
        :param model_name_or_path: Hugging Face encoder identifier or local directory.
        :param num_clusters: Number of spherical clusters. One compares all rows.
        :param kmeans_max_iter: Maximum centroid updates.
        :param block_size: Maximum rows and columns per similarity tile.
        :param keep_method: Priority by farthest, centroid, quality_score or first.
        :param quality_score_key: Numeric column path for descending quality priority.
        :param frame_sampling_method: Select all_keyframes or uniform sampling.
        :param frame_num: Number of uniformly sampled frames per video.
        :param max_length: Tokenizer truncation limit.
        :param pooling_method: Use mean or cls pooling for text hidden states.
        :param seed: Nonnegative local random seed for initial centers.
        :param trust_remote_code: Allow custom Hugging Face model code.
        :param model_params: Additional model loading options.
        :param args: Additional positional operator arguments.
        :param kwargs: Common operator settings such as accelerator and batch_size.
        """
        super().__init__(*args, **kwargs)
        if isinstance(eps, bool) or not isinstance(eps, Real) or not 0 <= eps <= 2:
            raise ValueError("eps must be a finite number in [0, 2]")
        for name, value, choices in [
            ("modality", modality, ("text", "image", "video")),
            ("keep_method", keep_method, ("farthest", "centroid", "quality_score", "first")),
            ("frame_sampling_method", frame_sampling_method, ("all_keyframes", "uniform")),
            ("pooling_method", pooling_method, ("mean", "cls")),
        ]:
            if value not in choices:
                raise ValueError(f"{name} must be one of {choices}")
        for name, value in [
            ("num_clusters", num_clusters),
            ("kmeans_max_iter", kmeans_max_iter),
            ("block_size", block_size),
            ("frame_num", frame_num),
            ("max_length", max_length),
            ("seed", seed),
        ]:
            minimum = 0 if name == "seed" else 1
            if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if keep_method == "quality_score" and not quality_score_key:
            raise ValueError("quality_score_key is required for quality_score")
        self.eps = eps
        self.modality = modality
        self.embedding_key = embedding_key
        self.num_clusters = num_clusters
        self.kmeans_max_iter = kmeans_max_iter
        self.block_size = block_size
        self.keep_method = keep_method
        self.quality_score_key = quality_score_key
        self.frame_sampling_method = frame_sampling_method
        self.frame_num = frame_num
        self.max_length = max_length
        self.pooling_method = pooling_method
        self.seed = seed
        self.trust_remote_code = trust_remote_code
        self._scratch_embedding_key = _SCRATCH
        self.model_key = None
        self.model_name_or_path = model_name_or_path
        if embedding_key is None:
            self.model_name_or_path = model_name_or_path or (
                DEFAULT_TEXT_MODEL if modality == "text" else DEFAULT_VISION_MODEL
            )
            self.model_key = prepare_model(
                model_type="huggingface",
                pretrained_model_name_or_path=self.model_name_or_path,
                trust_remote_code=self.trust_remote_code,
                **(model_params or {}),
            )

    def _encode_text(self, texts, model, processor, device):
        vectors = [None] * len(texts)
        positions = [i for i, text in enumerate(texts) if isinstance(text, str) and text.strip()]
        if not positions:
            return vectors
        batch = processor(
            [texts[i] for i in positions],
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in batch.items()}
        if hasattr(model, "get_text_features"):
            features = model.get_text_features(**inputs)
        else:
            output = model(**inputs)
            hidden = getattr(output, "last_hidden_state", None)
            if hidden is None:
                features = getattr(output, "pooler_output", None)
                if features is None:
                    features = output[0]
            elif self.pooling_method == "cls":
                features = hidden[:, 0]
            elif "attention_mask" in inputs:
                mask = inputs["attention_mask"].unsqueeze(-1)
                features = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
            else:
                features = hidden.mean(1)
        features = torch.nn.functional.normalize(features.float(), dim=1)
        for i, vector in zip(positions, features.cpu().tolist()):
            vectors[i] = vector
        return vectors

    def _images(self, row):
        if self.modality == "image":
            paths = _as_list(row.get(self.image_key))
            blobs = _as_list(row.get(self.image_bytes_key))
            for i in range(max(len(paths), len(blobs))):
                blob = load_mm_bytes_from_sample({self.image_bytes_key: blobs}, i, self.image_bytes_key)
                source = blob or (paths[i] if i < len(paths) else None)
                if source:
                    yield load_image(source)
            return
        context = row.get(Fields.context) or {}
        for path in _as_list(row.get(self.video_key)):
            if not path:
                continue
            container = context.get(path)
            owned = container is None
            if owned:
                container = load_video(path)
            try:
                if self.frame_sampling_method == "uniform":
                    frames = extract_video_frames_uniformly(container, self.frame_num)
                else:
                    frames = extract_key_frames(container)
                for frame in frames:
                    yield frame.to_image().convert("RGB")
            finally:
                if owned:
                    close_video(container)

    def _encode_vision(self, rows, model, processor, device):
        images, spans = [], []
        for row in rows:
            start = len(images)
            images.extend(self._images(row))
            spans.append((start, len(images)))
        if not images:
            return [None] * len(rows)

        chunks = []
        chunk_size = max(self.batch_size, 16)
        for start in range(0, len(images), chunk_size):
            batch = processor(images=images[start : start + chunk_size], return_tensors="pt")
            inputs = {k: v.to(device) for k, v in batch.items()}
            if hasattr(model, "get_image_features"):
                features = model.get_image_features(**inputs)
            else:
                output = model(**inputs)
                features = getattr(output, "pooler_output", None)
                if features is None:
                    features = output.last_hidden_state.mean(1)
            chunks.append(torch.nn.functional.normalize(features.float(), dim=1))
        features = torch.cat(chunks)
        pooled = [features[a:b].mean(0) for a, b in spans if b > a]
        vectors = iter(torch.nn.functional.normalize(torch.stack(pooled), dim=1).cpu().tolist())
        return [next(vectors) if b > a else None for a, b in spans]

    def _encode(self, rows, rank):
        if self.embedding_key is not None:
            parts = self.embedding_key.split(".")
            vectors = [_normalize_vector(_nested(row, parts)) for row in rows]
            return [v.tolist() if v is not None else None for v in vectors]
        use_cuda = self.use_cuda()
        model, processor = get_model(self.model_key, rank, use_cuda)
        model.eval()
        parameter = next(model.parameters(), None)
        device = parameter.device if parameter is not None else (f"cuda:{rank or 0}" if use_cuda else "cpu")
        with torch.no_grad():
            if self.modality == "text":
                return self._encode_text([row.get(self.text_key) for row in rows], model, processor, device)
            return self._encode_vision(rows, model, processor, device)

    def compute_hash(self, samples, rank=None):
        """Annotate a sample or a column-oriented batch with unit embeddings."""
        # Single rows can contain list-valued vectors and media paths.
        first = next(iter(samples.values()), None)
        batched = isinstance(first, list)
        if batched and _POSITION not in samples:
            if any(not isinstance(v, list) for v in samples.values()):
                batched = False
            elif self.embedding_key is not None and "." not in self.embedding_key:
                values = samples.get(self.embedding_key, [])
                batched = bool(values) and (values[0] is None or isinstance(values[0], (list, np.ndarray)))
            elif self.embedding_key is None and self.modality != "text":
                key = self.video_key if self.modality == "video" else self.image_key
                media = samples.get(key, samples.get(self.image_bytes_key, []))
                batched = bool(media) and (media[0] is None or isinstance(media[0], list))
        if self._scratch_embedding_key in samples:
            self._choose_scratch(samples)
        if batched:
            rows = [dict(zip(samples, values)) for values in zip(*samples.values())]
        else:
            rows = [dict(samples)]
        try:
            vectors = self._encode(rows, rank)
        except Exception:
            if not self.skip_op_error:
                raise
            logger.exception("Failed to embed batch, retaining its rows without embeddings")
            vectors = [None] * len(rows)
        samples[self._scratch_embedding_key] = vectors if batched else vectors[0]
        return samples

    def _choose_scratch(self, columns):
        key = _SCRATCH
        while key in columns:
            key += "_"
        self._scratch_embedding_key = key

    def _reduce_embeddings(self, dataset, embeddings, show_num):
        valid, matrix, invalid = _prepare_normalized_embeddings(embeddings)
        keep = np.zeros(len(dataset), dtype=bool)
        keep[invalid] = True
        use_cuda = self.use_cuda()
        labels, _, cosines = _spherical_kmeans(
            matrix, self.num_clusters, self.kmeans_max_iter, self.seed, use_cuda, max(self.block_size, 16384)
        )
        scores = None
        if self.keep_method == "quality_score":
            scores = list(_extract_nested_values(dataset, self.quality_score_key))
        representatives = np.full(len(dataset), -1, dtype=np.int64) if show_num > 0 else None
        grouped = np.argsort(labels, kind="stable")
        for group in np.split(grouped, np.flatnonzero(np.diff(labels[grouped])) + 1):
            if not group.size:
                continue
            ordered = _order_cluster_indices(group, valid, cosines, self.keep_method, scores)
            mask, best = _deduplicate_cluster_tiled(matrix[ordered], self.eps, self.block_size, use_cuda)
            original = valid[ordered]
            keep[original[mask]] = True
            if representatives is not None:
                representatives[original[~mask]] = original[best[~mask]]
        pairs = {}
        if representatives is not None:
            for i in np.flatnonzero(representatives >= 0)[:show_num].tolist():
                pairs[i] = [dataset[int(representatives[i])], dataset[i]]
        return dataset.select(np.flatnonzero(keep).tolist()), pairs

    def process(self, dataset, show_num=0):
        """Reduce annotated rows and return clean samples plus requested trace pairs."""
        key = self._scratch_embedding_key
        if key in dataset.column_names and key != (self.embedding_key or "").split(".")[0]:
            vectors = iter_column(dataset, key, batch_size=1024)
            dataset = dataset.remove_columns(key)
        elif self.embedding_key is not None:
            vectors = _extract_nested_values(dataset, self.embedding_key)
        elif not len(dataset):
            return dataset, {}
        else:
            raise ValueError("Run compute_hash before process to generate embeddings")
        return self._reduce_embeddings(dataset, vectors, show_num)

    def _project_embeddings(self, dataset):
        keys = {"text": [self.text_key], "image": [self.image_key, self.image_bytes_key], "video": [self.video_key]}[
            self.modality
        ]
        columns = [key for key in keys + [Fields.context] if key in dataset.column_names]
        if not columns:
            return [None] * len(dataset)
        projected = dataset.select_columns(columns).add_column(_POSITION, list(range(len(dataset))))
        # An all-missing first batch must not freeze the inferred vector type at null.
        features = Features({**projected.features, self._scratch_embedding_key: Sequence(Value("float32"))})
        output = projected.map(
            self.compute_hash,
            batched=True,
            batch_size=self.batch_size,
            num_proc=self.runtime_np(),
            with_rank=self.use_cuda(),
            desc=self._name + "_compute_hash",
            features=features,
        )
        aligned = [None] * len(dataset)
        for batch in output.select_columns([_POSITION, self._scratch_embedding_key]).iter(batch_size=1024):
            for position, vector in zip(batch[_POSITION], batch[self._scratch_embedding_key]):
                if vector is not None:
                    aligned[position] = np.asarray(vector, dtype=np.float32)
        return aligned

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True):
        """Project encoder inputs, then select retained rows on the original dataset."""
        try:
            dataset = OP.run(self, dataset)
            self._choose_scratch(dataset.column_names)
            if not len(dataset):
                return dataset if reduce else dataset.add_column(self._scratch_embedding_key, [])
            show_num = tracer.show_num if tracer else 0
            if self.embedding_key is not None and reduce:
                result, pairs = self.process(dataset, show_num)
            else:
                if self.embedding_key is None:
                    vectors = self._project_embeddings(dataset)
                else:
                    raw = _extract_nested_values(dataset, self.embedding_key)
                    normalized = (_normalize_vector(v) for v in raw)
                    vectors = [v.tolist() if v is not None else None for v in normalized]
                if not reduce:
                    return dataset.add_column(self._scratch_embedding_key, vectors)
                result, pairs = self._reduce_embeddings(dataset, vectors, show_num)
            if tracer and pairs:
                tracer.trace_deduplicator(self._name, pairs)
            return result
        finally:
            free_models()
