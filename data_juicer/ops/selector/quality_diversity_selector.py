from __future__ import annotations

import heapq
from collections.abc import Mapping, Sequence
from itertools import islice, zip_longest
from typing import Iterable, Optional

import numpy as np
from pydantic import Field, NonNegativeInt, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import (
    close_video,
    extract_key_frames,
    extract_video_frames_uniformly,
    load_image,
    load_video,
)
from data_juicer.utils.model_utils import free_models, get_model, prepare_model

from ..base_op import OPERATORS, Selector

torch = LazyLoader("torch")
OP_NAME = "quality_diversity_selector"


def resolve_selection_budget(num_samples: int, top_ratio: Optional[float], topk: Optional[int]) -> int:
    """Resolve a validated budget against the original logical row count."""
    if num_samples <= 0:
        return 0
    return min(num_samples, max(0, int(num_samples * top_ratio) if top_ratio is not None else int(topk)))


def extract_nested_value(record, parts: Sequence[str]) -> tuple[bool, object]:
    for part in parts:
        if not isinstance(record, Mapping) or part not in record:
            return False, None
        record = record[part]
    return True, record


def _numeric_array(value):
    if isinstance(value, np.ndarray):
        if value.ndim != 1 or value.dtype.kind not in "iuf":
            return None
    elif not isinstance(value, (list, tuple)) or not all(
        isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool) for v in value
    ):
        return None
    try:
        return np.asarray(value, dtype=np.float64)
    except OverflowError:
        return None


def _quality(value):
    if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, bool):
        try:
            return float(value)
        except OverflowError:
            return np.nan
    numbers = _numeric_array(value)
    if numbers is not None:
        finite = numbers[np.isfinite(numbers)]
        if finite.size:
            return (finite / finite.size).sum()
    return np.nan


def extract_and_normalize_quality(
    raw_values: Iterable, higher_is_better: bool, missing_quality_policy: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized utilities, directed raw scores, validity and eligibility."""
    raw = np.fromiter(map(_quality, raw_values), dtype=np.float64)
    if not higher_is_better:
        raw *= -1
    valid = np.isfinite(raw)
    raw[~valid] = 0
    q = np.zeros_like(raw)
    if valid.any():
        values = raw[valid]
        lo, hi = float(values.min()), float(values.max())
        if not np.isfinite(hi - lo):
            values, hi, lo = values / 2, hi / 2, lo / 2
        q[valid] = (values - lo) / (hi - lo) if hi > lo else 1
        if missing_quality_policy == "median":
            q[~valid] = np.median(q[valid])
    keep = valid.copy() if missing_quality_policy == "drop" else np.ones_like(valid)
    return q.astype(np.float32), raw, valid, keep


def _tensor(values, use_cuda):
    return torch.as_tensor(values, dtype=torch.float32, device="cuda" if use_cuda else "cpu")


def select_k_center(
    embeddings: np.ndarray,
    quality_scores: np.ndarray,
    k: int,
    quality_weight: float,
    *,
    use_cuda: bool,
    seed: int,
    has_quality: bool,
) -> list[int]:
    """Farthest-first traversal on unit vectors with a running nearest-center distance."""
    n = len(embeddings)
    if not k or not n:
        return []
    x = _tensor(embeddings, use_cuda)
    q = _tensor(quality_scores, use_cuda)
    alpha = quality_weight if has_quality else 0.0
    first = np.argmax(quality_scores) if alpha else np.random.default_rng(seed).integers(n)
    selected = torch.empty(min(n, k), dtype=torch.long, device=x.device)
    selected[0] = int(first)
    nearest = torch.full_like(q, 2)
    for step in range(1, len(selected)):
        last = selected[step - 1 : step]
        center = x.index_select(0, last).squeeze(0)
        distances = (1 - x @ center).clamp_(0, 2)
        nearest = torch.minimum(nearest, distances)
        nearest.index_fill_(0, last, -1)
        scale = nearest.max()
        diversity = torch.where(scale > 1e-12, nearest / scale.clamp_min(1e-12), 0.0)
        scores = (alpha * q + (1 - alpha) * diversity).masked_fill_(nearest < 0, -torch.inf)
        # argmax returns the first maximum, equivalent to min(nonzero(scores == max)).
        # Keeping the index on device avoids a host synchronization at every step.
        selected[step] = scores.argmax()
    return selected.tolist()


def select_facility_location(
    embeddings: np.ndarray,
    quality_scores: np.ndarray,
    k: int,
    quality_weight: float,
    *,
    block_size: int,
    anchor_size: Optional[int],
    use_cuda: bool,
    seed: int,
) -> list[int]:
    """Lazy greedy facility location. Stale marginal gains bound all future gains from above."""
    n = len(embeddings)
    k = min(n, k)
    if not k:
        return []
    # Near-equal marginal gains can swap rank across tile shapes in float32.
    x = torch.as_tensor(embeddings, dtype=torch.float64, device="cuda" if use_cuda else "cpu")
    anchors = x
    if anchor_size and anchor_size < n:
        ids = np.random.default_rng(seed).choice(n, size=anchor_size, replace=False)
        anchors = x[np.sort(ids)]
    coverage = x.new_zeros(len(anchors))
    utility = torch.as_tensor(quality_scores, dtype=x.dtype, device=x.device) * (quality_weight / k)

    def gains(rows, quality, reference, covered):
        totals = rows.new_zeros(len(rows))
        for start in range(0, len(reference), block_size):
            block = reference[start : start + block_size]
            marginal = rows @ block.T
            marginal.sub_(covered[start : start + block_size]).clamp_min_(0)
            totals += marginal.sum(dim=1)
        return quality + ((1 - quality_weight) / len(reference)) * totals

    initial = torch.empty_like(utility)
    for start in range(0, n, block_size):
        tile = slice(start, start + block_size)
        initial[tile] = gains(x[tile], utility[tile], anchors, coverage)
    heap = [(-gain, i) for i, gain in enumerate(initial.tolist())]
    heapq.heapify(heap)
    # For small anchor sets the CPU heap can check short batches locally,
    # avoiding a device round trip per pop. Keep the large tiles on CUDA.
    local_checks = use_cuda and len(anchors) <= 4096
    if local_checks:
        rows = torch.as_tensor(embeddings)
        reference = anchors.cpu()
        scores = utility.cpu()
        covered = torch.zeros_like(reference[:, 0])
    else:
        rows, reference, scores, covered = x, anchors, utility, coverage
    evaluated = [0] * n
    selected = []
    for step in range(k):
        batch_limit = 1
        while True:
            _, index = heapq.heappop(heap)
            if evaluated[index] == step:
                similarities = reference @ rows[index].double()
                break

            # Try the leader alone before refreshing more bounds. A winning
            # candidate can reuse its similarities for the coverage update.
            if batch_limit == 1:
                similarities = reference @ rows[index].double()
                improvement = (similarities - covered).clamp_min_(0).mean()
                gain = (scores[index] + (1 - quality_weight) * improvement).item()
                if not heap or (-gain, index) < heap[0]:
                    break
                evaluated[index] = step
                heapq.heappush(heap, (-gain, index))
            else:
                pending = [index]
                while heap and len(pending) < batch_limit and evaluated[heap[0][1]] < step:
                    pending.append(heapq.heappop(heap)[1])
                ids = torch.tensor(pending, dtype=torch.long)
                if local_checks and len(pending) <= 64:
                    fresh = gains(rows[ids].double(), scores[ids], reference, covered)
                else:
                    ids = ids.to(x.device, non_blocking=True)
                    fresh = gains(x[ids], utility[ids], anchors, coverage)
                for idx, gain in zip(pending, fresh.tolist()):
                    evaluated[idx] = step
                    heapq.heappush(heap, (-gain, idx))
            batch_limit = min(batch_limit * 4, block_size, 128)
        selected.append(index)
        torch.maximum(covered, similarities, out=covered)
        if local_checks:
            torch.maximum(coverage, anchors @ x[index], out=coverage)
    return selected


def spherical_kmeans_fit(
    X: torch.Tensor, num_clusters: int, max_iter: int, block_size: int, use_cuda: bool, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit spherical centroids to unit rows, returning cluster IDs and centroids."""
    x = _tensor(X, use_cuda)
    count = min(len(x), num_clusters)
    initial = np.random.default_rng(seed).choice(len(x), size=count, replace=False)
    centers = torch.nn.functional.normalize(x[initial], dim=1)
    previous = None
    for _ in range(max_iter):
        labels = torch.empty(len(x), dtype=torch.long, device=x.device)
        similarities = x.new_empty(len(x))
        sums = torch.zeros_like(centers)
        for start in range(0, len(x), block_size):
            tile = slice(start, start + block_size)
            similarities[tile], labels[tile] = (x[tile] @ centers.T).max(dim=1)
            # Avoid nondeterministic CUDA atomics in index_add_.
            membership = x.new_zeros((len(x[tile]), count))
            membership.scatter_(1, labels[tile, None], 1)
            sums.addmm_(membership.T, x[tile])
        if previous is not None and torch.equal(previous, labels):
            break
        previous = labels
        empty = sums.norm(dim=1) <= 1e-12
        if empty.any():
            farthest = torch.argsort(similarities, stable=True)[: int(empty.sum())]
            sums[empty] = x[farthest]
        centers = torch.nn.functional.normalize(sums, dim=1)
    return labels, centers


def allocate_balanced_cluster_quotas(
    cluster_ids: np.ndarray, quality_scores: np.ndarray, num_clusters: int, k: int, has_quality: bool
) -> np.ndarray:
    """Water-fill nonempty clusters, breaking remainder ties by utility, size and cluster ID."""
    sizes = np.bincount(cluster_ids, minlength=num_clusters)
    means = np.bincount(cluster_ids, weights=quality_scores, minlength=num_clusters) / np.maximum(sizes, 1)
    quotas = np.zeros_like(sizes)
    remaining = min(k, len(cluster_ids))
    while remaining:
        active = np.flatnonzero(quotas < sizes)
        share = remaining // len(active)
        if not share:
            order = sorted(active, key=lambda c: (-means[c] if has_quality else 0, -sizes[c], c))
            quotas[order[:remaining]] += 1
            break
        added = np.minimum(share, sizes[active] - quotas[active])
        quotas[active] += added
        remaining -= added.sum()
    return quotas


def select_d4(
    embeddings: np.ndarray,
    quality_scores: np.ndarray,
    k: int,
    quality_weight: float,
    *,
    num_clusters: int,
    kmeans_max_iter: int,
    block_size: int,
    use_cuda: bool,
    seed: int,
    has_quality: bool,
) -> list[int]:
    """Balance cluster representation, then rank distinctive, high-quality members."""
    if not k or not len(embeddings):
        return []
    x = _tensor(embeddings, use_cuda)
    labels, centers = spherical_kmeans_fit(x, num_clusters, kmeans_max_iter, block_size, use_cuda, seed)
    ids = labels.cpu().numpy()
    quotas = allocate_balanced_cluster_quotas(ids, quality_scores, len(centers), k, has_quality)
    distance = x.new_empty(len(x))
    for start in range(0, len(x), block_size):
        tile = slice(start, start + block_size)
        distance[tile] = (1 - (x[tile] * centers[labels[tile]]).sum(dim=1)).clamp_(0, 2)
    dist = distance.cpu().numpy()
    scores = np.zeros_like(dist)
    selected = []
    alpha = quality_weight if has_quality else 0.0
    for cluster in np.flatnonzero(quotas):
        rows = np.flatnonzero(ids == cluster)
        values = dist[rows]
        span = np.ptp(values)
        # Two unit vectors are equidistant from their normalized mean. Avoid
        # amplifying a rounding error into a full-scale preference.
        diversity = (values - values.min()) / span if span > 4 * np.finfo(values.dtype).eps else 0.0
        scores[rows] = alpha * quality_scores[rows] + (1 - alpha) * diversity
        selected.extend(rows[np.argsort(-scores[rows], kind="stable")[: quotas[cluster]]])
    return sorted(map(int, selected), key=lambda i: (-scores[i], i))


def _embedding(value, dimension):
    vector = _numeric_array(value)
    if vector is None or not vector.size:
        return None, "expected a nonempty one-dimensional numeric vector"
    if dimension is not None and len(vector) != dimension:
        return None, f"expected dimension {dimension}, got {len(vector)}"
    if not np.isfinite(vector).all():
        return None, "nonfinite component"
    scale = np.abs(vector).max()
    if scale == 0:
        return None, "zero norm"
    vector = vector / scale
    norm = np.linalg.norm(vector)
    if scale <= 1e-12 / norm:
        return None, "near-zero norm"
    return (vector / norm).astype(np.float32), None


def _as_list(value):
    if value is None:
        return []
    return value if isinstance(value, (list, tuple)) else [value]


def _pool(output, mask):
    if torch.is_tensor(output):
        hidden = output
    else:

        def field(key):
            return output.get(key) if isinstance(output, Mapping) else getattr(output, key, None)

        hidden = field("pooler_output") if mask is None else field("last_hidden_state")
        if hidden is None:
            hidden = field("last_hidden_state") if mask is None else field("pooler_output")
    if hidden is None or hidden.ndim not in (2, 3):
        raise ValueError("Expected a pooled or sequence output from the encoder.")
    hidden = hidden.float()
    if hidden.ndim == 2:
        return hidden
    if mask is None:
        return hidden.mean(dim=1)
    weights = mask.unsqueeze(-1)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)


@OPERATORS.register_module(OP_NAME)
class QualityDiversitySelector(Selector):
    """Select a high-quality, diverse subset using K-Center, Facility Location or D4 in embedding space.

    Supply precomputed vectors or encode text, images or video frames locally.
    Quality can be a scalar or a sequence of scores. The budget applies to the
    original dataset before any exclusions. Ties follow logical input order.
    """

    _accelerator = "cuda"

    def __init__(
        self,
        selection_strategy: str = "k_center",
        top_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        topk: Optional[NonNegativeInt] = None,
        embedding_key: Optional[str] = None,
        quality_key: Optional[str] = None,
        quality_weight: Annotated[float, Field(ge=0, le=1)] = 0.5,
        higher_is_better: bool = True,
        missing_quality_policy: str = "min",
        invalid_embedding_policy: str = "tail",
        modality: str = "text",
        model_path: Optional[str] = None,
        model_params: Optional[dict] = None,
        frame_sampling_method: str = "uniform",
        frame_num: PositiveInt = 3,
        num_clusters: PositiveInt = 16,
        kmeans_max_iter: PositiveInt = 20,
        anchor_size: Optional[PositiveInt] = None,
        block_size: PositiveInt = 2048,
        encode_batch_size: PositiveInt = 32,
        read_batch_size: PositiveInt = 10000,
        preserve_order: bool = True,
        seed: NonNegativeInt = 42,
        *args,
        **kwargs,
    ):
        """
        :param selection_strategy: One of k_center, facility_location or d4.
        :param top_ratio: Fraction to keep, rounded down. Mutually exclusive with topk.
        :param topk: Fixed number of rows to keep.
        :param embedding_key: Optional dotted path to a vector.
        :param quality_key: Optional dotted path to scalar or sequence scores.
        :param quality_weight: Quality fraction in the selection score.
        :param higher_is_better: Prefer larger raw scores.
        :param missing_quality_policy: Use min, median or drop for missing scores.
        :param invalid_embedding_policy: Backfill at the tail, drop or raise.
        :param modality: Encode text, image or video when vectors are absent.
        :param model_path: Hugging Face model name or directory for encoding.
        :param model_params: Additional model and processor options.
        :param frame_sampling_method: Use uniform or all_keyframes sampling.
        :param frame_num: Number of uniformly sampled frames per video.
        :param num_clusters: Target spherical k-means cluster count for D4.
        :param kmeans_max_iter: Maximum number of clustering iterations.
        :param anchor_size: Number of facility anchors, defaulting to all rows.
        :param block_size: Tile width for facility location and assignment batch size for D4.
        :param encode_batch_size: Maximum texts, images or frames per forward pass.
        :param read_batch_size: Number of projected rows to read per batch.
        :param preserve_order: Restore original logical row order.
        :param seed: Seed for first center, anchor sampling and centroid initialization.
        :param args: Extra selector arguments.
        :param kwargs: Extra selector keyword arguments.
        """
        super().__init__(*args, **kwargs)
        if top_ratio is None and topk is None:
            raise ValueError("Exactly one of `top_ratio` or `topk` must be specified.")
        if top_ratio is not None and topk is not None:
            raise ValueError("`top_ratio` and `topk` are mutually exclusive; specify only one.")
        for name, value, choices in [
            ("selection_strategy", selection_strategy, ("k_center", "facility_location", "d4")),
            ("missing_quality_policy", missing_quality_policy, ("min", "median", "drop")),
            ("invalid_embedding_policy", invalid_embedding_policy, ("tail", "drop", "raise")),
            ("modality", modality, ("text", "image", "video")),
            ("frame_sampling_method", frame_sampling_method, ("uniform", "all_keyframes")),
        ]:
            if not isinstance(value, str) or value not in choices:
                raise ValueError(f"{name} must be one of {choices}.")
        for name, value in [
            ("top_ratio", top_ratio if top_ratio is not None else 0),
            ("quality_weight", quality_weight),
        ]:
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
                raise ValueError(f"{name} must be a finite number in [0, 1].")
        for name, value in [("higher_is_better", higher_is_better), ("preserve_order", preserve_order)]:
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be a boolean.")
        for name, value, minimum in [
            ("topk", topk if topk is not None else 0, 0),
            ("seed", seed, 0),
            ("anchor_size", anchor_size if anchor_size is not None else 1, 1),
            ("frame_num", frame_num, 1),
            ("num_clusters", num_clusters, 1),
            ("kmeans_max_iter", kmeans_max_iter, 1),
            ("block_size", block_size, 1),
            ("encode_batch_size", encode_batch_size, 1),
            ("read_batch_size", read_batch_size, 1),
        ]:
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}.")
        for name, value in [("embedding_key", embedding_key), ("quality_key", quality_key), ("model_path", model_path)]:
            if value is None and (name != "model_path" or embedding_key is not None):
                continue
            if not isinstance(value, str) or not value.strip() or value.strip() != value:
                raise ValueError(f"{name} must be a nonempty stripped string.")
        self.selection_strategy = selection_strategy
        self.top_ratio = top_ratio
        self.topk = topk
        self.embedding_key = embedding_key
        self.quality_key = quality_key
        self.quality_weight = quality_weight
        self.higher_is_better = higher_is_better
        self.missing_quality_policy = missing_quality_policy
        self.invalid_embedding_policy = invalid_embedding_policy
        self.modality = modality
        self.model_path = model_path
        if model_params is not None and not isinstance(model_params, Mapping):
            raise ValueError("model_params must be a mapping or None.")
        self.model_params = dict(model_params) if model_params is not None else None
        self.model_key = None
        self.frame_sampling_method = frame_sampling_method
        self.frame_num = frame_num
        self.num_clusters = num_clusters
        self.kmeans_max_iter = kmeans_max_iter
        self.anchor_size = anchor_size
        self.block_size = block_size
        self.encode_batch_size = encode_batch_size
        self.read_batch_size = read_batch_size
        self.preserve_order = preserve_order
        self.seed = seed

    def _project(self, dataset):
        roots = []
        if self.quality_key:
            roots.append(self.quality_key.split(".")[0])
        if self.embedding_key:
            roots.append(self.embedding_key.split(".")[0])
        elif self.modality == "image":
            roots.append(self.image_key)
            if self.image_bytes_key in dataset.features:
                roots.append(self.image_bytes_key)
        else:
            roots.append(self.text_key if self.modality == "text" else self.video_key)
        for root in roots:
            if root not in dataset.features:
                raise KeyError(f"Missing required column {root!r} for {OP_NAME}.")
        return dataset.select_columns(list(dict.fromkeys(roots)))

    def _values(self, dataset, key):
        root, *parts = key.split(".")
        for value in iter_column(dataset, root, batch_size=self.read_batch_size):
            yield extract_nested_value(value, parts)[1]

    def _quality_values(self, dataset, exact):
        # Keep the original integer for ranking when float64 could merge adjacent scores.
        for i, value in enumerate(self._values(dataset, self.quality_key)):
            if isinstance(value, (int, np.integer)) and abs(int(value)) > 2**53:
                exact[i] = int(value) if self.higher_is_better else -int(value)
            yield value

    def _media(self, dataset):
        if self.modality == "text":
            for row, text in enumerate(iter_column(dataset, self.text_key, batch_size=self.read_batch_size)):
                if isinstance(text, str) and text.strip():
                    yield row, text
        elif self.modality == "image":
            for start in range(0, len(dataset), self.read_batch_size):
                batch = dataset[start : start + self.read_batch_size]
                paths = batch[self.image_key]
                blobs = batch.get(self.image_bytes_key, [None] * len(paths))
                for offset, (images, data) in enumerate(zip(paths, blobs)):
                    for path, blob in zip_longest(_as_list(images), _as_list(data)):
                        for source in (blob, path):
                            if source:
                                try:
                                    image = load_image(source)
                                except (OSError, ValueError):
                                    continue
                                yield start + offset, image
                                break
        else:
            for row, videos in enumerate(iter_column(dataset, self.video_key, batch_size=self.read_batch_size)):
                for path in _as_list(videos):
                    if not path:
                        continue
                    try:
                        container = load_video(path)
                    except (OSError, ValueError):
                        continue
                    try:
                        if self.frame_sampling_method == "uniform":
                            frames = extract_video_frames_uniformly(container, self.frame_num)
                        else:
                            frames = extract_key_frames(container)
                        for frame in frames:
                            yield row, frame.to_image()
                    finally:
                        close_video(container)

    def _encode(self, dataset):
        samples = self._media(dataset)
        try:
            if self.model_key is None:
                self.model_key = prepare_model(
                    model_type="huggingface", pretrained_model_name_or_path=self.model_path, **(self.model_params or {})
                )
            model, processor = get_model(self.model_key, use_cuda=self.use_cuda())
            model.eval()
            parameter = next(iter(model.parameters()), None) if hasattr(model, "parameters") else None
            device = parameter.device if parameter is not None else ("cuda:0" if self.use_cuda() else "cpu")
            totals = [None] * len(dataset)
            counts = np.zeros(len(dataset), dtype=np.int64)
            with torch.no_grad():
                while batch := list(islice(samples, self.encode_batch_size)):
                    rows, items = zip(*batch)
                    if self.modality == "text":
                        inputs = processor(text=list(items), padding=True, truncation=True, return_tensors="pt")
                        forward = getattr(model, "get_text_features", model)
                    else:
                        inputs = processor(images=list(items), return_tensors="pt")
                        forward = getattr(model, "get_image_features", model)
                    inputs = {key: value.to(device) if hasattr(value, "to") else value for key, value in inputs.items()}
                    features = _pool(forward(**inputs), inputs.get("attention_mask")).cpu().numpy()
                    if len(features) != len(rows):
                        raise ValueError("Encoder must return one vector per input.")
                    for row, feature in zip(rows, features):
                        if totals[row] is None:
                            totals[row] = feature.copy()
                        else:
                            totals[row] += feature
                        counts[row] += 1
            return (v / int(count) if count else None for v, count in zip(totals, counts))
        finally:
            try:
                samples.close()
            finally:
                free_models()

    def _select(self, embeddings, quality, k):
        has_quality = self.quality_key is not None
        alpha = self.quality_weight if has_quality else 0.0
        args = embeddings, quality, k, alpha
        kwargs = {"use_cuda": self.use_cuda(), "seed": self.seed}
        if self.selection_strategy == "k_center":
            return select_k_center(*args, has_quality=has_quality, **kwargs)
        if self.selection_strategy == "facility_location":
            return select_facility_location(*args, block_size=self.block_size, anchor_size=self.anchor_size, **kwargs)
        return select_d4(
            *args,
            block_size=self.block_size,
            num_clusters=self.num_clusters,
            kmeans_max_iter=self.kmeans_max_iter,
            has_quality=has_quality,
            **kwargs,
        )

    def process(self, dataset):
        n = len(dataset)
        k = resolve_selection_budget(n, self.top_ratio, self.topk)
        if not k:
            return dataset.select([])
        projected = self._project(dataset)
        exact = {}
        if self.quality_key:
            quality, raw, valid, keep = extract_and_normalize_quality(
                self._quality_values(projected, exact), self.higher_is_better, self.missing_quality_policy
            )
        else:
            quality = np.zeros(n, dtype=np.float32)
            keep = np.ones(n, dtype=bool)

        if not keep.any() and self.invalid_embedding_policy != "raise":
            return dataset.select([])

        def priority(i):
            return (not valid[i], -exact.get(i, float(raw[i])), i) if self.quality_key else i

        vectors = self._values(projected, self.embedding_key) if self.embedding_key else self._encode(projected)
        indices, tail = [], []
        quality_only = self.quality_key is not None and self.quality_weight == 1
        need_features = not quality_only and not (self.preserve_order and k >= keep.sum())
        features = None
        dimension = None
        for i, value in enumerate(vectors):
            vector, error = _embedding(value, dimension)
            if error:
                if self.invalid_embedding_policy == "raise":
                    raise ValueError(f"Invalid embedding at row {i}: {error}")
                if keep[i] and self.invalid_embedding_policy == "tail":
                    tail.append(i)
            else:
                dimension = len(vector)
                if keep[i]:
                    if need_features:
                        if features is None:
                            features = np.empty((keep.sum(), dimension), dtype=np.float32)
                        features[len(indices)] = vector
                    indices.append(i)
        if self.preserve_order and len(indices) <= k:
            selected = indices
        elif quality_only:
            selected = sorted(indices, key=priority)[:k]
        elif indices:
            order = self._select(features[: len(indices)], quality[indices], min(k, len(indices)))
            selected = [indices[i] for i in order]
        else:
            selected = []
        if len(selected) < k:
            selected.extend(sorted(tail, key=priority)[: k - len(selected)])
        if self.preserve_order:
            selected.sort()
        return dataset.select(selected)
