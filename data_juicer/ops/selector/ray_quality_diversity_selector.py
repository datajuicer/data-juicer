"""Distributed quality-diversity selection over Ray Data blocks."""

from __future__ import annotations

import copy
import heapq
import os
from functools import partial
from itertools import islice
from typing import Optional
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from loguru import logger
from pydantic import Field, NonNegativeInt, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import get_model, prepare_model
from data_juicer.utils.ray_utils import ray_cpu_count, ray_gpu_count

from ..base_op import OPERATORS, Selector
from .quality_diversity_selector import (
    QualityDiversitySelector,
    _embedding,
    _pool,
    _quality,
    extract_nested_value,
    resolve_selection_budget,
    spherical_kmeans_fit,
)

ray = LazyLoader("ray")
torch = LazyLoader("torch")
OP_NAME = "ray_quality_diversity_selector"
_ARROW = dict(batch_format="pyarrow", zero_copy_batch=True)


def _empty(dataset, schema=None):
    base_schema = getattr(schema, "base_schema", None)
    if isinstance(base_schema, pa.Schema):
        return ray.data.from_arrow(pa.Table.from_batches([], schema=base_schema))
    return dataset.limit(0)


def _values(table, key):
    root, *path = key.split(".")
    return [extract_nested_value(value, path)[1] for value in table[root].to_pylist()]


def _dense(column):
    """Return a matrix view for uniform numeric Arrow lists, including slices."""
    if not len(column) or column.null_count:
        return None
    typ = column.type
    if pa.types.is_fixed_size_list(typ):
        width = typ.list_size
    elif pa.types.is_list(typ) or pa.types.is_large_list(typ):
        lengths = pc.list_value_length(column).to_numpy()
        width = int(lengths[0])
        if not np.all(lengths == width):
            return None
    else:
        return None
    if not width or not (pa.types.is_integer(typ.value_type) or pa.types.is_floating(typ.value_type)):
        return None
    flat = pc.list_flatten(column)
    if not flat.null_count:
        return flat.to_numpy().reshape(len(column), width)


def _vectors(table, op, encoded):
    matrix = _dense(table[op.embedding_key]) if op.embedding_key and "." not in op.embedding_key else None
    if matrix is not None:
        # Scale before computing norms, as in the standalone kernel.
        x = matrix.astype(np.float64, copy=True)
        scale = np.abs(x).max(axis=1)
        good = np.isfinite(scale) & (scale > 0)
        x[~good] = 0
        x[good] /= scale[good, None]
        norms = np.linalg.norm(x, axis=1)
        good &= scale > 1e-12 / np.where(norms > 0, norms, 1)
        if op.invalid_embedding_policy == "raise" and not good.all():
            i = np.flatnonzero(~good)[0]
            raise ValueError(f"Invalid embedding at row {table[op.uid][i].as_py()}: {_embedding(matrix[i], None)[1]}")
        x[good] /= norms[good, None]
        offsets = np.arange(len(x) + 1, dtype=np.int32) * x.shape[1]
        return pa.ListArray.from_arrays(offsets, x.astype(np.float32).ravel(), mask=pa.array(~good))
    vectors = []
    for i, value in enumerate(encoded if encoded is not None else _values(table, op.embedding_key)):
        vector, reason = _embedding(value, None)
        if reason and op.invalid_embedding_policy == "raise":
            raise ValueError(f"Invalid embedding at row {table[op.uid][i].as_py()}: {reason}")
        vectors.append(vector)
    return pa.array(vectors, type=pa.list_(pa.float32()))


def _features(table, op, encoded=None):
    vectors = _vectors(table, op, encoded)
    raw = np.zeros(len(table), dtype=np.float64)
    exact = [None] * len(table)
    valid = np.zeros(len(table), dtype=bool)
    keep = np.ones(len(table), dtype=bool)
    if op.quality_key:
        sign = 1 if op.higher_is_better else -1
        for i, value in enumerate(_values(table, op.quality_key)):
            raw[i] = sign * _quality(value)
            if isinstance(value, int) and abs(value) > 2**53:
                exact[i] = str(sign * value)
        valid = np.isfinite(raw)
        raw[~valid] = 0
        if op.missing_quality_policy == "drop":
            keep = valid
    # A fresh, fixed schema isolates internal names from input columns.
    return pa.table(
        dict(
            uid=table[op.uid],
            emb=vectors,
            raw=raw,
            exact=pa.array(exact, type=pa.string()),
            valid=valid,
            eligible=keep & pc.is_valid(vectors).to_numpy(zero_copy_only=False),
            tail=keep & pc.is_null(vectors).to_numpy(zero_copy_only=False),
        )
    )


class _RayMultimodalEmbedder:
    def __init__(self, op, use_cuda):
        self.op = op
        key = prepare_model(
            model_type="huggingface", pretrained_model_name_or_path=op.model_path, **(op.model_params or {})
        )
        self.model, self.processor = get_model(key, use_cuda=use_cuda)
        self.model.eval()
        param = next(iter(self.model.parameters()), None) if hasattr(self.model, "parameters") else None
        self.device = param.device if param is not None else ("cuda" if use_cuda else "cpu")

    def __call__(self, table):
        from datasets import Dataset

        op = self.op
        samples = op.local._media(Dataset(table.replace_schema_metadata(None)))
        totals = [None] * len(table)
        counts = [0] * len(table)
        text = op.modality == "text"
        forward = getattr(self.model, "get_text_features" if text else "get_image_features", self.model)
        try:
            with torch.no_grad():
                while batch := list(islice(samples, op.encode_batch_size)):
                    rows, items = zip(*batch)
                    kwargs = dict(text=list(items), padding=True, truncation=True) if text else dict(images=list(items))
                    inputs = self.processor(**kwargs, return_tensors="pt")
                    inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
                    vectors = _pool(forward(**inputs), inputs.get("attention_mask")).cpu().numpy()
                    if len(vectors) != len(rows):
                        raise ValueError("Encoder must return one vector per input.")
                    for row, vector in zip(rows, vectors):
                        totals[row] = vector.copy() if totals[row] is None else totals[row] + vector
                        counts[row] += 1
        finally:
            samples.close()
        return _features(table, op, (v / n if n else None for v, n in zip(totals, counts)))


def _summary(table):
    lengths = pc.list_value_length(table["emb"])
    scores = table["raw"].filter(table["valid"])
    return pa.table(
        dict(
            lo=[pc.min(lengths).as_py() or 0],
            hi=[pc.max(lengths).as_py() or 0],
            eligible=[pc.sum(table["eligible"]).as_py() or 0],
            tail=[pc.sum(table["tail"]).as_py() or 0],
            count=[len(scores)],
            minimum=[pc.min(scores).as_py() if len(scores) else np.inf],
            maximum=[pc.max(scores).as_py() if len(scores) else -np.inf],
        )
    )


def _normalize(values, lo, hi):
    if hi <= lo:
        return np.ones_like(values)
    if not np.isfinite(hi - lo):
        values, hi, lo = values / 2, hi / 2, lo / 2
    return (values - lo) / (hi - lo)


def _eligible(table, lo, hi, fill):
    rows = table.filter(table["eligible"])
    q = np.full(len(rows), fill, dtype=np.float32)
    valid = rows["valid"].to_numpy()
    q[valid] = _normalize(rows["raw"].to_numpy()[valid], lo, hi)
    return rows.select(["uid", "emb"]).append_column("quality", pa.array(q))


def _priority(row):
    score = int(row["exact"]) if row["exact"] else row["raw"]
    return not row["valid"], -score, row["uid"]


def _best(table, mask, k):
    rows = table.select(["uid", "valid", "raw", "exact"]).filter(table[mask])
    return pa.Table.from_pylist(heapq.nsmallest(k, rows.to_pylist(), key=_priority), schema=rows.schema)


def _hashes(ids, seed):
    # SplitMix64 permutes distinct IDs without ties.
    x = (ids.astype(np.uint64) ^ np.uint64(seed % (1 << 64))) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _sample_rows(table, seed, cutoff):
    return table.filter(pa.array(_hashes(table["uid"].to_numpy(), seed) <= cutoff))


def _fit(sample, op, use_cuda):
    _, centers = spherical_kmeans_fit(
        sample, min(op.num_clusters, len(sample)), op.kmeans_max_iter, op.block_size, use_cuda, op.seed
    )
    return centers.cpu().numpy()


def _route(table, op, centers=None):
    labels = np.zeros(len(table), dtype=np.int64)
    distances = np.zeros(len(table), dtype=np.float32)
    if centers is not None and len(table):
        matrix = _dense(table["emb"])
        for start in range(0, len(table), op.block_size):
            tile = slice(start, start + op.block_size)
            if op.cuda:
                x = torch.as_tensor(matrix[tile], device="cuda")
                ids = (x @ centers.T).argmax(dim=1)
                labels[tile] = ids.cpu().numpy()
                if op.selection_strategy == "d4":
                    distances[tile] = (1 - (x * centers[ids]).sum(dim=1)).clamp_(0, 2).cpu().numpy()
            else:
                x = matrix[tile]
                ids = (x @ centers.T).argmax(axis=1)
                labels[tile] = ids
                if op.selection_strategy == "d4":
                    distances[tile] = np.clip(1 - (x * centers[ids]).sum(axis=1), 0, 2)
    return table.append_column("cluster", pa.array(labels)).append_column("distance", pa.array(distances))


class _RayCentroidAssigner:
    def __init__(self, op, ref):
        self.op = op
        self.centers = torch.as_tensor(ray.get(ref), device="cuda")

    def __call__(self, table):
        return _route(table, self.op, self.centers)


def _counts(table, size):
    ids = table["cluster"].to_numpy()
    return pa.table(
        dict(
            cluster=np.arange(size, dtype=np.int64),
            size=np.bincount(ids, minlength=size),
            total=np.bincount(ids, weights=table["quality"].to_numpy(), minlength=size).astype(np.float64),
        )
    )


def _reduce_counts(batches, size):
    """Ray can split a summary or combine several summaries in one batch."""
    sizes = np.zeros(size, dtype=np.int64)
    sums = np.zeros(size, dtype=np.float64)
    for batch in batches:
        ids = batch["cluster"].to_numpy()
        np.add.at(sizes, ids, batch["size"].to_numpy())
        np.add.at(sums, ids, batch["total"].to_numpy())
    return sizes, sums


def allocate_quotas_from_stats(sizes, quality_sums, target_k, has_quality):
    """Water-fill as in allocate_balanced_cluster_quotas using only O(K) summaries."""
    means = quality_sums / np.maximum(sizes, 1)
    quotas = np.zeros_like(sizes)
    remaining = min(target_k, sizes.sum())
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


def _select_group(table, op, quotas):
    quota = int(quotas[table["cluster"][0].as_py()]) if len(table) else 0
    if not quota:
        return pa.table({"uid": pa.array([], type=pa.int64())})
    rows = table.sort_by("uid")
    q = rows["quality"].to_numpy().copy()
    if op.selection_strategy == "d4" and op.num_clusters > 1:
        values = rows["distance"].to_numpy()
        span = np.ptp(values)
        diversity = (values - values.min()) / span if span > 4 * np.finfo(values.dtype).eps else 0.0
        alpha = op.quality_weight if op.quality_key else 0.0
        selected = np.argsort(-(alpha * q + (1 - alpha) * diversity), kind="stable")[:quota]
    else:
        selected = op.local._select(_dense(rows["emb"]).copy(), q, quota)
    return rows.select(["uid"]).take(selected)


class _RayClusterSelector:
    def __init__(self, op, quotas):
        self.op, self.quotas = op, quotas

    def __call__(self, table):
        return _select_group(table, self.op, self.quotas)


def _filter(table, uid, columns, ref):
    selected = ray.get(ref)
    ids = table[uid].to_numpy()
    keep = selected.take(np.searchsorted(selected, ids), mode="clip") == ids
    return table.select(columns).filter(pa.array(keep))


@OPERATORS.register_module(OP_NAME)
class RayQualityDiversitySelector(Selector):
    """Select a high-quality, diverse coreset across Ray Data blocks.

    Fit global spherical clusters on a bounded sample and divide the budget
    among them. Each group runs a standalone kernel or ranks D4 distances.
    """

    _accelerator = "cuda"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")
    is_global_operation = True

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
        centroid_sample_size: PositiveInt = 100000,
        anchor_size: Optional[PositiveInt] = None,
        block_size: PositiveInt = 2048,
        encode_batch_size: PositiveInt = 32,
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
        :param num_clusters: Target spherical k-means cluster count for all strategies.
        :param kmeans_max_iter: Maximum number of clustering iterations.
        :param centroid_sample_size: Maximum number of training vectors collected on the driver.
        :param anchor_size: Number of facility anchors, defaulting to all rows.
        :param block_size: Tile width for facility location and assignment batch size for D4.
        :param encode_batch_size: Maximum texts, images or frames per forward pass.
        :param preserve_order: Restore original logical row order.
        :param seed: Seed for first center, anchor sampling and centroid initialization.
        :param args: Extra selector arguments.
        :param kwargs: Extra selector keyword arguments.
        """
        super().__init__(*args, **kwargs)
        if (
            isinstance(centroid_sample_size, bool)
            or not isinstance(centroid_sample_size, int)
            or centroid_sample_size < 1
        ):
            raise ValueError("centroid_sample_size must be an integer >= 1.")
        self.centroid_sample_size = centroid_sample_size
        settings = dict(
            selection_strategy=selection_strategy,
            top_ratio=top_ratio,
            topk=topk,
            embedding_key=embedding_key,
            quality_key=quality_key,
            quality_weight=quality_weight,
            higher_is_better=higher_is_better,
            missing_quality_policy=missing_quality_policy,
            invalid_embedding_policy=invalid_embedding_policy,
            modality=modality,
            model_path=model_path,
            model_params=model_params,
            frame_sampling_method=frame_sampling_method,
            frame_num=frame_num,
            num_clusters=num_clusters,
            kmeans_max_iter=kmeans_max_iter,
            anchor_size=anchor_size,
            block_size=block_size,
            encode_batch_size=encode_batch_size,
            preserve_order=preserve_order,
            seed=seed,
        )
        self.local = QualityDiversitySelector(
            **settings,
            text_key=self.text_key,
            image_key=self.image_key,
            image_bytes_key=self.image_bytes_key,
            video_key=self.video_key,
            accelerator=self.accelerator,
        )
        for name in settings:
            setattr(self, name, getattr(self.local, name))

    def process(self, dataset):
        """Replay on a local Hugging Face sample during GPU preflight."""
        return self.local.process(dataset)

    def _resources(self):
        available = ray_gpu_count() if self.accelerator == "cuda" else 0
        self.cuda = available > 0
        if not self.cuda:
            if self.accelerator == "cuda":
                logger.warning("Ray has no GPU resources, running coreset selection on CPU")
            self.local = copy.copy(self.local)
            self.local.accelerator = "cpu"
            return
        self.gpu_per_actor = float(self.num_gpus or 1)
        if not 0 < self.gpu_per_actor <= available or (self.num_clusters > 1 and available < 1):
            raise ValueError("Insufficient Ray GPU resources for coreset selection")
        self.gpu_workers = int(available / self.gpu_per_actor)
        if self.gpu_per_actor < 1:
            # Fractions on separate devices cannot be combined.
            self.gpu_workers = min(self.gpu_workers, max(1, int(available) * int(1 / self.gpu_per_actor)))

    def _anchor(self, dataset, total):
        self.columns = list(dataset.schema().names)
        self.uid = "_dj_qd_uid"
        while self.uid in self.columns:
            self.uid += "_"
        if self.embedding_key:
            roots = [self.embedding_key.split(".")[0]]
        elif self.modality == "image":
            roots = [self.image_key]
            if self.image_bytes_key in self.columns:
                roots.append(self.image_bytes_key)
        else:
            roots = [self.text_key if self.modality == "text" else self.video_key]
        if self.quality_key:
            roots.append(self.quality_key.split(".")[0])
        for root in roots:
            if root not in self.columns:
                raise KeyError(f"Missing required column {root!r} for {OP_NAME}.")
        projected = [self.uid] + list(dict.fromkeys(roots))
        anchored = dataset.zip(ray.data.range(total).rename_columns({"id": self.uid}))
        if self.work_dir is None:
            anchored = anchored.materialize()
            return anchored, anchored.select_columns(projected)
        # The lazy output still reads this anchor after run_ray returns.
        root = os.path.join(self.work_dir, ".tmp", ray.get_runtime_context().get_job_id(), uuid4().hex, "anchor")
        if "://" not in root:
            root = os.path.abspath(root)
        anchored.write_parquet(root)
        return ray.data.read_parquet(root), ray.data.read_parquet(root, columns=projected)

    def _embed(self, inputs):
        nested = any(key and "." in key for key in (self.embedding_key, self.quality_key))
        if self.embedding_key:
            # Normalize dotted fields before Ray can merge incompatible struct children.
            return inputs.map_batches(
                partial(_features, op=self), batch_size=None if nested else 4096, **self.options
            ).materialize()
        cpus = self.num_cpus if self.num_cpus is not None else 1
        total = ray_cpu_count()
        if cpus > total:
            raise ValueError("Insufficient Ray CPU resources for an encoder actor")
        if self.cuda:
            capacity = min(self.gpu_workers, int(total / cpus)) if cpus else self.gpu_workers
        else:
            capacity = max(1, int((total - 1) / (cpus or 1)))
        limit = self.num_proc[-1] if isinstance(self.num_proc, (tuple, list)) else self.num_proc
        size = min(limit, capacity) if limit and limit > 0 else capacity
        if size * cpus >= total:
            inputs = inputs.materialize()
        return inputs.map_batches(
            _RayMultimodalEmbedder,
            fn_constructor_args=(self, self.cuda),
            compute=ray.data.ActorPoolStrategy(size=size),
            num_cpus=cpus,
            num_gpus=self.gpu_per_actor if self.cuda else 0,
            batch_size=None if nested else self.encode_batch_size,
            **self.options,
        ).materialize()

    def _metadata(self, features, total):
        eligible = tail = count = 0
        dimension = None
        lo, hi = np.inf, -np.inf
        for row in features.map_batches(_summary, **self.options).iter_rows():
            if row["lo"]:
                if row["lo"] != row["hi"] or dimension not in (None, row["lo"]):
                    raise ValueError("Inconsistent embedding dimensions across valid rows")
                dimension = row["lo"]
            eligible += row["eligible"]
            tail += row["tail"]
            count += row["count"]
            lo, hi = min(lo, row["minimum"]), max(hi, row["maximum"])
        fill = 0.0
        if self.missing_quality_policy == "median" and 0 < count < total:
            scores = features.map_batches(lambda t: t.select(["raw"]).filter(t["valid"]), **self.options)
            values = np.concatenate([b["raw"].to_numpy() for b in scores.iter_batches(batch_format="pyarrow")])
            fill = np.median(_normalize(values, lo, hi))
        return eligible, tail if self.invalid_embedding_policy == "tail" else 0, (lo, hi, fill)

    def _best_ids(self, features, mask, k):
        candidates = features.map_batches(partial(_best, mask=mask, k=k), batch_size=4096, **self.options)
        return [row["uid"] for row in heapq.nsmallest(k, candidates.iter_rows(), key=_priority)]

    def _sample(self, eligible, count):
        size = min(self.centroid_sample_size, count)
        data = eligible.select_columns(["uid", "emb"])
        if size < count:
            # Find the exact order statistic using only IDs, retaining at most
            # size hashes between batches. Only the winning vectors travel.
            keys = np.empty(0, dtype=np.uint64)
            for batch in data.select_columns(["uid"]).iter_batches(batch_size=65536, batch_format="pyarrow"):
                keys = np.concatenate((keys, _hashes(batch["uid"].to_numpy(), self.seed)))
                if len(keys) > size:
                    keys = np.partition(keys, size - 1)[:size].copy()
            data = data.map_batches(partial(_sample_rows, seed=self.seed, cutoff=keys.max()), **self.options)
        ids, matrices = [], []
        for table in data.iter_batches(batch_format="pyarrow", batch_size=4096):
            if len(table):
                ids.append(table["uid"].to_numpy())
                matrices.append(_dense(table["emb"]))
        return np.concatenate(matrices)[np.argsort(np.concatenate(ids))]

    def _plan(self, features, count, normalization, k):
        lo, hi, fill = normalization
        eligible = features.map_batches(partial(_eligible, lo=lo, hi=hi, fill=fill), **self.options)
        if self.num_clusters == 1 or count == 1:
            return eligible.map_batches(partial(_route, op=self), **self.options), np.array([min(k, count)])
        eligible = eligible.materialize()
        sample = self._sample(eligible, count)
        if self.cuda:
            fit = ray.remote(num_gpus=1, runtime_env=self.runtime_env)(_fit)
            centers = ray.get(fit.remote(ray.put(sample), self, True))
        else:
            centers = _fit(sample, self, False)
        ref = ray.put(centers)
        if self.cuda:
            routed = eligible.map_batches(
                _RayCentroidAssigner,
                fn_constructor_args=(self, ref),
                compute=ray.data.ActorPoolStrategy(size=self.gpu_workers),
                num_cpus=0,
                num_gpus=self.gpu_per_actor,
                batch_size=4096,
                **self.options,
            )
        else:
            routed = eligible.map_batches(lambda table: _route(table, self, ray.get(ref)), **self.options)
        # Release GPUs before reserving the selection pool.
        routed = routed.materialize()
        stats = routed.map_batches(partial(_counts, size=len(centers)), **self.options)
        sizes, sums = _reduce_counts(stats.iter_batches(batch_format="pyarrow"), len(centers))
        return routed, allocate_quotas_from_stats(sizes, sums, k, self.quality_key is not None)

    def _select(self, routed, quotas):
        active = int(np.count_nonzero(quotas))
        if active < len(quotas):
            routed = routed.map_batches(
                lambda t: t.filter(pa.array(quotas[t["cluster"].to_numpy()] > 0)), **self.options
            )
        single_cpu = ray_cpu_count() < 2
        if single_cpu:
            routed = routed.materialize()
        groups = routed.groupby("cluster", num_partitions=min(active, 256))
        if self.cuda:
            selected = groups.map_groups(
                _RayClusterSelector,
                fn_constructor_args=(self, quotas),
                compute=ray.data.ActorPoolStrategy(size=min(active, self.gpu_workers)),
                num_gpus=self.gpu_per_actor,
                num_cpus=0,
                **self.options,
            )
        else:
            selected = groups.map_groups(
                partial(_select_group, op=self, quotas=quotas), num_cpus=0.5 if single_cpu else 1, **self.options
            )
        return [row["uid"] for row in selected.iter_rows()]

    def run_ray(self, dataset):
        """Run once on the converged dataset, isolating per-run state for retries."""
        return copy.copy(self)._run_ray(dataset)

    def _run_ray(self, dataset):
        schema = dataset.schema(fetch_if_missing=False)
        if schema is not None and (self.topk == 0 or self.top_ratio == 0):
            return _empty(dataset, schema)
        dataset = dataset.materialize()
        total = dataset.count()
        k = resolve_selection_budget(total, self.top_ratio, self.topk)
        if not k:
            return _empty(dataset, schema or dataset.schema())
        self.options = dict(**_ARROW, runtime_env=self.runtime_env)
        self._resources()
        anchored, inputs = self._anchor(dataset, total)
        features = self._embed(inputs)
        count, tail, normalization = self._metadata(features, total)
        selected = []
        if count and count <= k:
            ids = features.map_batches(lambda t: t.select(["uid"]).filter(t["eligible"]), **self.options)
            selected = [row["uid"] for row in ids.iter_rows()]
        elif count and self.quality_key and self.quality_weight == 1:
            selected = self._best_ids(features, "eligible", k)
        elif count:
            routed, quotas = self._plan(features, count, normalization, k)
            selected = self._select(routed, quotas)
        if len(selected) < k and tail:
            selected.extend(self._best_ids(features, "tail", k - len(selected)))
        if not selected:
            return _empty(dataset, dataset.schema())
        ref = ray.put(np.sort(np.asarray(selected, dtype=np.int64)))
        columns = self.columns
        keep = [self.uid] + columns if self.preserve_order else columns
        result = anchored.map_batches(partial(_filter, uid=self.uid, columns=keep, ref=ref), **self.options)
        if self.preserve_order:
            result = result.sort(self.uid).map_batches(lambda t: t.select(columns), **self.options)
        return result
