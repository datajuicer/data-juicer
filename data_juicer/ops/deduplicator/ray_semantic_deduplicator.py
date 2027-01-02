"""Distributed semantic deduplication on Ray Data."""

import copy
import math
import os
from functools import partial
from numbers import Integral, Real
from typing import Dict, Optional
from uuid import uuid4

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.fs as pafs
from loguru import logger
from pydantic import PositiveInt

from data_juicer.utils.constant import Fields
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import get_model, prepare_model
from data_juicer.utils.ray_utils import ray_cpu_count, ray_gpu_count

from ..base_op import OPERATORS, Deduplicator
from .semantic_deduplicator import (
    DEFAULT_TEXT_MODEL,
    DEFAULT_VISION_MODEL,
    SemanticDeduplicator,
    _deduplicate_cluster_tiled,
    _nested,
    _normalize_vector,
    _order_cluster_indices,
    _spherical_kmeans,
)

ray = LazyLoader("ray")
torch = LazyLoader("torch")
OP_NAME = "ray_semantic_deduplicator"


def _dense(column):
    """View uniform Arrow lists, including sliced chunks with nonzero offsets."""
    if not len(column) or column.null_count:
        return None
    typ = column.type
    if pa.types.is_fixed_size_list(typ):
        width = typ.list_size
    elif pa.types.is_list(typ) or pa.types.is_large_list(typ):
        lengths = pc.list_value_length(column).to_numpy()
        width = lengths[0]
        if not np.all(lengths == width):
            return None
    else:
        return None
    if not width or not (pa.types.is_integer(typ.value_type) or pa.types.is_floating(typ.value_type)):
        return None
    values = pc.list_flatten(column)
    if not values.null_count:
        return values.to_numpy().reshape(len(column), width)
    return None


def _vectors(column):
    matrix = _dense(column)
    if matrix is None:
        vectors = [_normalize_vector(v) for v in column.to_pylist()]
        return pa.array(vectors, type=pa.list_(pa.float32()))
    matrix = matrix.astype(np.float64, copy=False)
    norms = np.linalg.norm(matrix, axis=1)
    valid = np.isfinite(norms) & (norms > 1e-12) & np.isfinite(matrix).all(axis=1)
    unit = np.zeros(matrix.shape, dtype=np.float32)
    np.divide(matrix, norms[:, None], where=valid[:, None], out=unit)
    offsets = np.arange(len(matrix) + 1, dtype=np.int32) * matrix.shape[1]
    return pa.ListArray.from_arrays(offsets, unit.ravel(), mask=pa.array(~valid))


def _values(table, key):
    top, *path = key.split(".")
    if top not in table.column_names:
        return [None] * len(table)
    return [_nested(value, path) for value in table[top].to_pylist()]


def _score(value):
    try:
        return float(value)
    except (ValueError, TypeError, OverflowError):
        return np.nan


def _light_table(table, vectors, op):
    columns = {op.uid: table[op.uid], op.emb: vectors, op.valid: pc.is_valid(vectors)}
    if op.keep_method == "quality_score":
        columns[op.score] = pa.array([_score(v) for v in _values(table, op.quality_score_key)], type=pa.float64())
    return pa.table(columns)


def _normalize(table, op):
    key = op.embedding_key
    if "." not in key and key in table.column_names:
        vectors = _vectors(table[key])
    else:
        vectors = pa.array([_normalize_vector(v) for v in _values(table, key)], type=pa.list_(pa.float32()))
    return _light_table(table, vectors, op)


class _RaySemanticEmbedder:
    _images = SemanticDeduplicator._images

    def __init__(self, op, use_cuda):
        self.op = op
        self.modality = op.modality
        self.text_key, self.image_key, self.image_bytes_key, self.video_key = (
            op.text_key,
            op.image_key,
            op.image_bytes_key,
            op.video_key,
        )
        self.frame_sampling_method, self.frame_num = op.frame_sampling_method, op.frame_num
        self.max_length, self.pooling_method, self.batch_size = op.max_length, op.pooling_method, op.batch_size
        self.model, self.processor = get_model(op.model_key, rank=None, use_cuda=use_cuda)
        self.model.eval()
        parameter = next(self.model.parameters(), None)
        self.device = parameter.device if parameter is not None else ("cuda" if use_cuda else "cpu")

    def __call__(self, table):
        try:
            with torch.no_grad():
                if self.modality == "text":
                    inputs = _values(table, self.text_key)
                    encode = SemanticDeduplicator._encode_text
                else:
                    inputs = table.to_pylist()
                    encode = SemanticDeduplicator._encode_vision
                raw = encode(self, inputs, self.model, self.processor, self.device)
                vectors = _vectors(pa.array(raw, type=pa.list_(pa.float32())))
        except Exception:
            if not self.op.skip_op_error:
                raise
            logger.exception("Embedding failed, retaining the batch")
            vectors = pa.nulls(len(table), type=pa.list_(pa.float32()))
        return _light_table(table, vectors, self.op)


def _summary(table, op):
    vectors = table[op.emb].filter(table[op.valid])
    lengths = pc.list_value_length(vectors)
    lo, hi = pc.min(lengths).as_py(), pc.max(lengths).as_py()
    total = _dense(vectors).sum(axis=0, dtype=np.float64) if lo and lo == hi else None
    return pa.table(
        {
            "count": [len(vectors)],
            "lo": pa.array([lo], type=pa.int64()),
            "hi": pa.array([hi], type=pa.int64()),
            "total": pa.array([total], type=pa.list_(pa.float64())),
        }
    )


def _valid_rows(table, op):
    return table.drop([op.valid]).filter(table[op.valid])


def _hashes(ids, seed):
    # SplitMix64 is a permutation, so unique UIDs never tie.
    x = (ids.astype(np.uint64) ^ np.uint64(seed % (1 << 64))) + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


def _candidates(table, op, threshold):
    values = _hashes(table[op.uid].to_numpy(), op.seed)
    return table.filter(pa.array(values <= np.uint64(threshold)))


def _fit(matrix, op, use_cuda):
    _, centers, _ = _spherical_kmeans(
        matrix, op.num_clusters, op.kmeans_max_iter, op.seed, use_cuda, max(op.block_size, 16384)
    )
    return centers


def _route(table, op, centers, use_cuda=False):
    matrix = _dense(table[op.emb])
    labels = np.zeros(len(table), dtype=np.int64)
    scores = np.zeros(len(table), dtype=np.float32)
    if len(centers) == 1:
        if len(table) and op.keep_method in ("centroid", "farthest"):
            scores = matrix @ centers[0]
    else:
        chunk = max(op.block_size, 16384)
        for start in range(0, len(table), chunk):
            part = slice(start, start + chunk)
            x = matrix[part]
            if use_cuda:
                x = torch.as_tensor(x, device="cuda")
                ids = (x @ centers.T).argmax(dim=1)
                labels[part] = ids.cpu().numpy()
                scores[part] = (x * centers[ids]).sum(dim=1).cpu().numpy()
            else:
                ids = (x @ centers.T).argmax(axis=1)
                labels[part] = ids
                scores[part] = (x * centers[ids]).sum(axis=1)
    return table.append_column(op.cluster, pa.array(labels)).append_column(op.cos, pa.array(scores))


def _route_cpu(table, op, ref):
    return _route(table, op, ray.get(ref))


class _RayCentroidAssigner:
    def __init__(self, op, ref):
        self.op = op
        self.centers = torch.as_tensor(ray.get(ref), device="cuda")

    def __call__(self, table):
        return _route(table, self.op, self.centers, True)


def _dedup_group_arrays(uids, matrix, cosines, scores, op, use_cuda):
    score_map = dict(zip(uids.tolist(), scores.tolist())) if scores is not None else None
    ordered = _order_cluster_indices(np.arange(len(uids)), uids, cosines, op.keep_method, score_map)
    keep, _ = _deduplicate_cluster_tiled(matrix[ordered], op.eps, op.block_size, use_cuda)
    return uids[ordered][~keep]


def _dedup_group(table, op, use_cuda=False):
    if len(table) < 2:
        return pa.table({op.drop: pa.array([], type=pa.int64())})
    uids = table[op.uid].to_numpy()
    matrix = _dense(table[op.emb])
    scores = table[op.score].to_numpy() if op.keep_method == "quality_score" else None
    if op.max_cluster_size and len(table) > op.max_cluster_size:
        order = np.argsort(uids)
        uids, matrix = uids[order], matrix[order]
        labels, _, cosines = _spherical_kmeans(
            matrix,
            math.ceil(len(table) / op.max_cluster_size),
            op.kmeans_max_iter,
            op.seed,
            use_cuda,
            max(op.block_size, 16384),
        )
        if scores is not None:
            scores = scores[order]
        grouped = np.argsort(labels, kind="stable")
        groups = np.split(grouped, np.flatnonzero(np.diff(labels[grouped])) + 1)
        dropped = np.concatenate(
            [
                _dedup_group_arrays(
                    uids[g], matrix[g], cosines[g], scores[g] if scores is not None else None, op, use_cuda
                )
                for g in groups
            ]
        )
    else:
        dropped = _dedup_group_arrays(uids, matrix, table[op.cos].to_numpy(), scores, op, use_cuda)
    return pa.table({op.drop: pa.array(dropped, type=pa.int64())})


class _RayClusterDedupActor:
    def __init__(self, op):
        self.op = op

    def __call__(self, table):
        return _dedup_group(table, self.op, True)


def _filter(table, uid, columns, ref):
    original = table.select(columns)
    if ref is None:
        return original
    dropped = ray.get(ref)
    if not len(dropped):
        return original
    ids = table[uid].to_numpy()
    positions = np.searchsorted(dropped, ids)
    return original.filter(pa.array(dropped.take(positions, mode="clip") != ids))


@OPERATORS.register_module(OP_NAME)
class RaySemanticDeduplicator(Deduplicator):
    """Remove semantic duplicates across Ray Data blocks using text, image or video embeddings.

    Use precomputed vectors or encode one modality per run. Within each spherical
    k-means cluster, drop a row if any higher-priority row meets the similarity
    threshold. Missing or invalid vectors survive, and input positions break ties.
    Multiple clusters trade recall across cluster boundaries for fewer comparisons.
    """

    _accelerator = "cuda"
    _batched_op = True
    _supported_exec_modes = ("ray", "ray_partitioned")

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
        centroid_sample_size: PositiveInt = 200000,
        max_cluster_size: Optional[PositiveInt] = None,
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
        :param centroid_sample_size: Maximum vectors used to fit multiple centroids.
        :param max_cluster_size: Optionally split larger groups once before comparing.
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
            ("centroid_sample_size", centroid_sample_size),
            ("max_cluster_size", 1 if max_cluster_size is None else max_cluster_size),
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
        self.centroid_sample_size = centroid_sample_size
        self.max_cluster_size = max_cluster_size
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

    def _use_cuda_for_ray(self):
        if self.accelerator != "cuda":
            return False
        if ray_gpu_count() > 0:
            return True
        logger.warning("Ray has no GPU resources, running semantic deduplication on CPU")
        return False

    def _anchor(self, dataset, total):
        self.columns = list(dataset.schema().names)
        for field in ("uid", "emb", "valid", "score", "cluster", "cos", "drop"):
            name = "_dj_sem_" + ("drop_uid" if field == "drop" else field)
            while name in self.columns:
                name += "_"
            setattr(self, field, name)
        inputs = {
            "text": [self.text_key],
            "image": [self.image_key, self.image_bytes_key],
            "video": [self.video_key, Fields.context],
        }[self.modality]
        if self.embedding_key is not None:
            inputs = [self.embedding_key.split(".")[0]]
        if self.keep_method == "quality_score":
            inputs.append(self.quality_score_key.split(".")[0])
        projected = [self.uid] + [key for key in self.columns if key in inputs]
        anchored = dataset.zip(ray.data.range(total).rename_columns({"id": self.uid}))
        if self.work_dir is None:
            anchored = anchored.materialize()
            return anchored, anchored.select_columns(projected)

        # The lazy final filter still needs these files after run() returns.
        root = os.path.join(self.work_dir, ".tmp", ray.get_runtime_context().get_job_id(), uuid4().hex, "anchor")
        if "://" not in root:
            root = os.path.abspath(root)
        anchored.write_parquet(root)
        fs, path = pafs.FileSystem.from_uri(root)
        if fs.get_file_info(path).type == pafs.FileType.NotFound:
            empty = pa.Table.from_batches([], schema=dataset.schema().base_schema)
            return ray.data.from_arrow(empty), None
        return ray.data.read_parquet(root), ray.data.read_parquet(root, columns=projected)

    def _embed(self, inputs, use_cuda):
        if self.embedding_key is not None:
            # A nested child can be inferred as null in one block and numeric
            # in another. Normalize before Ray tries to concatenate such structs.
            nested = "." in self.embedding_key or (
                self.keep_method == "quality_score" and "." in self.quality_score_key
            )
            result = inputs.map_batches(
                partial(_normalize, op=self), batch_size=None if nested else 4096, **self.options
            )
        else:
            cpus = self.num_cpus if self.num_cpus is not None else 1
            total = int(ray_cpu_count())
            if cpus > total:
                raise ValueError("Insufficient Ray CPU resources for an encoder actor")
            if use_cuda:
                capacity = min(self.gpu_workers, int(total // cpus)) if cpus else self.gpu_workers
            else:
                capacity = max(1, int((total - 1) // (cpus or 1)))
            limit = self.num_proc[-1] if isinstance(self.num_proc, (tuple, list)) else self.num_proc
            size = min(limit, capacity) if limit and limit > 0 else capacity
            if size * cpus >= total:
                # A single-CPU cluster cannot schedule a reader alongside the actor.
                inputs = inputs.materialize()
            result = inputs.map_batches(
                _RaySemanticEmbedder,
                fn_constructor_args=(self, use_cuda),
                compute=ray.data.ActorPoolStrategy(size=size),
                batch_size=self.batch_size,
                num_gpus=self.gpu_per_actor if use_cuda else 0,
                num_cpus=cpus,
                **self.options,
            )
        return result.materialize()

    def _metadata(self, embeddings):
        summaries = embeddings.map_batches(partial(_summary, op=self), **self.options)
        count, total = 0, None
        for row in summaries.iter_rows():
            if not row["count"]:
                continue
            if row["lo"] != row["hi"] or (total is not None and len(total) != row["lo"]):
                raise ValueError("Inconsistent embedding dimensions across valid rows")
            count += row["count"]
            total = np.array(row["total"]) if total is None else total + row["total"]
        return count, total

    def _sample(self, valid, count):
        data = valid.select_columns([self.uid, self.emb])
        size = min(count, self.centroid_sample_size)
        if size < count:
            p = min(1.0, (size * 1.2 + 128) / count)
            threshold = min(int(p * ((1 << 64) - 1)), (1 << 64) - 1)
            # Narrow the cutoff using only IDs. Even for small datasets where
            # p rounds to one, at most size vectors reach the driver.
            candidates = data.select_columns([self.uid]).map_batches(
                partial(_candidates, op=self, threshold=threshold), **self.options
            )
            hashes = [
                _hashes(batch[self.uid].to_numpy(), self.seed)
                for batch in candidates.iter_batches(batch_format="pyarrow")
            ]
            keys = np.concatenate(hashes) if hashes else np.empty(0, dtype=np.uint64)
            if len(keys) < size:
                data = data.limit(size)
            else:
                cutoff = np.partition(keys, size - 1)[size - 1]
                data = data.map_batches(partial(_candidates, op=self, threshold=cutoff), **self.options)
        ids, matrices = [], []
        for table in data.iter_batches(batch_format="pyarrow", batch_size=4096):
            if len(table):
                ids.append(table[self.uid].to_numpy())
                matrices.append(_dense(table[self.emb]))
        return np.concatenate(matrices)[np.argsort(np.concatenate(ids))]

    def _centroids(self, valid, count, total, use_cuda):
        if self.num_clusters == 1 or count == 1:
            center = _normalize_vector(total)
            if center is None:
                center = np.zeros(len(total), dtype=np.float32)
                center[0] = 1
            return center[None, :]
        sample = self._sample(valid, count)
        if use_cuda:
            fit = ray.remote(num_gpus=1, runtime_env=self.runtime_env)(_fit)
            return ray.get(fit.remote(ray.put(sample), self, True))
        return _fit(sample, self, False)

    def _assign(self, valid, centers, use_cuda):
        ref = ray.put(centers)
        if use_cuda and len(centers) > 1:
            routed = valid.map_batches(
                _RayCentroidAssigner,
                fn_constructor_args=(self, ref),
                compute=ray.data.ActorPoolStrategy(size=self.gpu_workers),
                num_cpus=0,
                num_gpus=self.gpu_per_actor,
                batch_size=16384,
                **self.options,
            )
            # Release assignment GPUs before reserving the group actor pool.
            return routed.materialize()
        return valid.map_batches(partial(_route_cpu, op=self, ref=ref), **self.options)

    def _drops(self, routed, k, use_cuda):
        # On a single CPU the hash shuffle holds a fractional reservation.
        # Finish full-CPU routing first, then share the CPU with group tasks.
        single_cpu = ray_cpu_count() < 2
        if single_cpu:
            routed = routed.materialize()
        groups = routed.groupby(self.cluster, num_partitions=min(k, 256))
        # Leave CPUs available to the concurrent shuffle, even on small clusters.
        if use_cuda:
            dropped = groups.map_groups(
                _RayClusterDedupActor,
                fn_constructor_args=(self,),
                compute=ray.data.ActorPoolStrategy(size=min(k, self.gpu_workers)),
                num_cpus=0,
                num_gpus=self.gpu_per_actor,
                **self.options,
            )
        else:
            dropped = groups.map_groups(
                partial(_dedup_group, op=self), num_cpus=0.5 if single_cpu else 1, **self.options
            )
        chunks = [batch[self.drop].to_numpy() for batch in dropped.iter_batches(batch_format="pyarrow") if len(batch)]
        return np.sort(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int64)

    def run(self, dataset, **kwargs):
        """Anchor logical row positions before projecting, clustering and filtering."""
        return copy.copy(self)._run(dataset)

    def _run(self, dataset):
        # Keep a known schema even when a lazy filter produces no blocks.
        input_schema = dataset.schema(fetch_if_missing=False)
        dataset = dataset.materialize()
        count = dataset.count()
        if not count:
            if input_schema is not None and dataset.schema() is None:
                return ray.data.from_arrow(pa.Table.from_batches([], schema=input_schema.base_schema))
            return dataset
        self.options = dict(batch_format="pyarrow", runtime_env=self.runtime_env)
        use_cuda = self._use_cuda_for_ray()
        if use_cuda:
            self.gpu_per_actor = float(self.num_gpus or 1)
            available = ray_gpu_count()
            if self.gpu_per_actor > available or (self.num_clusters > 1 and available < 1):
                raise ValueError("Insufficient Ray GPU resources for semantic deduplication")
            self.gpu_workers = max(1, int(available // self.gpu_per_actor))
            if self.gpu_per_actor < 1:
                # Ray cannot combine fractions left over on different devices.
                self.gpu_workers = min(self.gpu_workers, max(1, int(available) * int(1 / self.gpu_per_actor)))
        anchored, inputs = self._anchor(dataset, count)
        if inputs is None:
            return anchored
        embeddings = self._embed(inputs, use_cuda)
        count, total = self._metadata(embeddings)
        ref = None
        if count:
            valid = embeddings.map_batches(partial(_valid_rows, op=self), **self.options)
            centers = self._centroids(valid, count, total, use_cuda)
            routed = self._assign(valid, centers, use_cuda)
            ref = ray.put(self._drops(routed, len(centers), use_cuda))
        return anchored.map_batches(
            partial(_filter, uid=self.uid, columns=self.columns, ref=ref), zero_copy_batch=True, **self.options
        )
