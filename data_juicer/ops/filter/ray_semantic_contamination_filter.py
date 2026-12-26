"""Share a semantic contamination index across Ray workers and audit scored rows."""

import copy
import inspect
import json
import logging
import math
import os
import tempfile
import warnings
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from threading import Lock
from typing import Any, Dict, Optional

from data_juicer.utils.constant import Fields
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import free_models

from ..base_op import DEFAULT_BATCH_SIZE, OPERATORS, Filter, wrap_filter_with_tracer
from .semantic_contamination_filter import _GPU_CACHES, SemanticContaminationFilter

OP_NAME = "ray_semantic_contamination_filter"
logger = logging.getLogger(__name__)
ray = LazyLoader("ray")
_BROADCAST_LOCK = Lock()
_BINS = 20_000
# Every finite binary64 score is an integer multiple of this unit's reciprocal.
# Integer partial sums make the mean independent of block order and boundaries.
_SCALE = 1 << 1074


@dataclass(frozen=True)
class _RayIndexRefBox:
    # Ray dereferences top-level ObjectRefs before invoking an actor constructor.
    ref: Any
    fingerprint: str
    session: tuple
    settings: dict = field(compare=False)


@lru_cache(maxsize=1)
def _resolve_index(box):
    # Bound the lifetime of pinned object-store buffers on reused task workers.
    index = ray.get(box.ref)
    if index.fingerprint != box.fingerprint:
        raise ValueError("Ray index fingerprint mismatch")
    return index


def _partial_audit(batch, keys):
    score_key, benchmark_key, _, stage_key = keys
    stages, hits, histogram = Counter(), Counter(), Counter()
    total = 0
    low = high = None
    for stats in batch[Fields.stats].to_pylist():
        stage = stats[stage_key]
        stages[stage] += 1
        if stage in ("embedding", "phash"):
            hits[stats[benchmark_key], stage] += 1
        score = float(stats[score_key])
        if math.isfinite(score):
            num, den = score.as_integer_ratio()
            total += num * (_SCALE // den)
            low = score if low is None else min(low, score)
            high = score if high is None else max(high, score)
            slot = int((min(1.0, max(-1.0, score)) + 1) * (_BINS // 2))
            histogram[min(slot, _BINS - 1)] += 1
    # A fixed output schema even when different batches hit disjoint benchmarks.
    payload = [stages, list(hits.items()), list(histogram.items()), total, low, high]
    return {"partial": [json.dumps(payload)]}


def _merge_audit(partials, benchmarks):
    stages = Counter(phash=0, embedding=0, none=0)
    hits = {name: Counter(phash=0, embedding=0) for name in benchmarks}
    histogram = Counter()
    total = 0
    low = high = None
    for row in partials:
        counts, pairs, bins, subtotal, minimum, maximum = json.loads(row["partial"])
        stages.update(counts)
        for (name, stage), count in pairs:
            hits.setdefault(name, Counter(phash=0, embedding=0))[stage] += count
        histogram.update(dict(bins))
        total += subtotal
        if minimum is not None:
            low = minimum if low is None else min(low, minimum)
            high = maximum if high is None else max(high, maximum)

    n = sum(stages.values())
    contaminated = stages["phash"] + stages["embedding"]
    by_name = {name: sum(counts.values()) for name, counts in sorted(hits.items())}
    size = sum(histogram.values())
    summary = dict(count=size, min=low, max=high, mean=total / (_SCALE * size) if size else None)
    ordered = sorted(histogram.items())
    for p in (50, 90, 95, 99):
        rank = (size * p + 99) // 100
        summary[f"p{p}"] = None
        for slot, count in ordered:
            rank -= count
            if rank <= 0:
                summary[f"p{p}"] = (slot - _BINS // 2) / (_BINS // 2)
                break
    return dict(
        total_rows=n,
        contaminated_rows=contaminated,
        clean_rows=n - contaminated,
        contamination_rate=contaminated / n if n else 0.0,
        stage_counts=dict(stages),
        benchmark_hits=by_name,
        benchmark_hit_rates={key: value / n if n else 0.0 for key, value in by_name.items()},
        benchmark_stage_hits={key: dict(hits[key]) for key in by_name},
        score_summary=summary,
    )


def _check_path(path):
    if path is not None and (not isinstance(path, str) or not path.strip()):
        raise ValueError("audit_report_path must be a nonempty string")


def _publish(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, prefix=".audit-", delete=False
        ) as out:
            temporary = Path(out.name)
            json.dump(report, out, ensure_ascii=False, sort_keys=True, allow_nan=False)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _as_ray(dataset):
    from data_juicer.core.data.ray_dataset import RayDataset

    if isinstance(dataset, RayDataset):
        return dataset.data
    if isinstance(dataset, ray.data.Dataset):
        return dataset
    raise RuntimeError("Expected a Ray dataset. For local datasets use SemanticContaminationFilter.")


@OPERATORS.register_module(OP_NAME)
class RaySemanticContaminationFilter(SemanticContaminationFilter):
    """Detect multimodal benchmark overlap on Ray with a shared reference index.

    The inherited scorer reads self.text_key, self.image_key and self.video_key,
    using model_type="huggingface" for visual encoders.
    """

    _accelerator = "cuda"
    _batched_op = False
    _supported_exec_modes = ("ray", "ray_partitioned")
    _NON_FINGERPRINT_ATTRS = SemanticContaminationFilter._NON_FINGERPRINT_ATTRS | {
        "_local_index",
        "_ray_index_ref",
        "_driver_init_kwargs",
        "_running",
        "audit_report_path",
    }

    def __init__(self, *args, audit_report_path: Optional[str] = None, _ray_index_ref: Optional[Any] = None, **kwargs):
        """Accept standalone scoring options plus an optional driver-side JSON audit path."""
        _check_path(audit_report_path)
        self.audit_report_path = audit_report_path
        self._ray_index_ref = _ray_index_ref
        self._running = False
        if _ray_index_ref is None:
            super().__init__(*args, **kwargs)
        else:
            # Rebind Filter's runtime wrappers on the actor. Reuse the driver's
            # validated scorer settings, including its lazy encoder factory.
            if kwargs.get("batch_mode") is None:
                kwargs["batch_mode"] = True
            Filter.__init__(self, *args, **kwargs)
            vars(self).update(_ray_index_ref.settings)
            self._index = _resolve_index(_ray_index_ref)
            self._index_fingerprint = self._index.fingerprint
            self._check_index()
            self._stage_index()

    def _build_index(self, records, index_dtype):
        index = None
        try:
            index = super()._build_index(records, index_dtype)
            return index
        finally:
            if self.model_key is not None and self.use_cuda():
                if index is not None:
                    _GPU_CACHES.pop(index, None)
                free_models()

    @property
    def _index(self):
        if self._local_index is None:
            self._local_index = _resolve_index(self._ray_index_ref)
        return self._local_index

    @_index.setter
    def _index(self, value):
        self._local_index = value

    def __getstate__(self):
        state = vars(self).copy()
        if self._ray_index_ref is not None:
            state["_local_index"] = None
        return state

    def __setstate__(self, state):
        # Predicates never need to fetch the shared index.
        vars(self).update(state)

    def __deepcopy__(self, memo):
        # The partitioned executor clones operators before preparing each map.
        # Publish once on the original and keep CPU closures bound to each clone.
        if ray.is_initialized():
            with _BROADCAST_LOCK:
                self._ensure_ray_index_ref()
        clone = type(self).__new__(type(self))
        memo[id(self)] = clone
        state = self.__getstate__()
        if state["_local_index"] is not None:
            memo[id(self._local_index)] = self._local_index
        for key in ("process", "compute_stats", "_process", "_compute_stats"):
            state.pop(key, None)
        Filter.__init__(clone, batch_mode=self.batch_mode, skip_op_error=self.skip_op_error)
        clone.__setstate__(copy.deepcopy(state, memo))
        return clone

    def _stage_index(self):
        index = self._index
        if self.use_cuda() and index.has_embeddings and index.embeddings.nbytes <= self.max_gpu_index_bytes:
            import torch

            target = torch.device("cuda", torch.cuda.current_device())
            cache = _GPU_CACHES.setdefault(index, {"source": index.embeddings})
            if target not in cache:
                cache[target] = torch.tensor(index.embeddings, device=target)

    def _embedding_matches(self, items, rank):
        # The standalone search only reads these views. Keep Plasma zero-copy
        # on CPU and suppress just PyTorch's warning about potential writes.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The given NumPy array is not writable", category=UserWarning)
            return super()._embedding_matches(items, rank)

    def _ensure_ray_index_ref(self):
        context = ray.get_runtime_context()
        session = (context.get_node_id(), context.get_job_id())
        if self._ray_index_ref is None or self._ray_index_ref.session != session:
            options = inspect.signature(SemanticContaminationFilter.__init__).parameters
            settings = {key: value for key, value in vars(self).items() if key in options}
            settings.update(aggregation=self.aggregation, model_key=self.model_key, _stats_keys=self._stats_keys)
            self._ray_index_ref = _RayIndexRefBox(ray.put(self._index), self._index_fingerprint, session, settings)

    def _prepare_for_ray_map_batches(self):
        if self.audit_report_path and not self._running:
            logger.warning(
                "RayDataset.process is lazy and cannot publish a global audit. "
                "Use op.run(dataset) or op.summarize_audit(scored_dataset)."
            )
        self._ensure_ray_index_ref()
        if not hasattr(self, "_driver_init_kwargs"):
            self._driver_init_kwargs = dict(self._init_kwargs)
            if self._init_args:
                # Convert positional reference arguments too, avoiding duplicate keywords.
                signature = inspect.signature(SemanticContaminationFilter.__init__)
                self._driver_init_kwargs.update(signature.bind_partial(self, *self._init_args).arguments)
                self._driver_init_kwargs.pop("self")
                self._init_args = ()
        self._init_kwargs = dict(
            self._driver_init_kwargs,
            _ray_index_ref=self._ray_index_ref,
            eval_datasets=None,
            index_path=None,
            rebuild_index=False,
        )
        return False

    def summarize_audit(self, dataset, audit_report_path: Optional[str] = None) -> Dict[str, Any]:
        """Reduce scored Ray rows before filtering, optionally publishing a global JSON report."""
        _check_path(audit_report_path)
        data = _as_ray(dataset)
        partials = ()
        columns = data.columns()
        if columns:
            if Fields.stats not in columns:
                raise ValueError(f"Expected scored rows with the {Fields.stats} column. Run the filter first.")
            partials = (
                data.select_columns([Fields.stats])
                .map_batches(
                    _partial_audit,
                    fn_kwargs={"keys": self._stats_keys},
                    batch_format="pyarrow",
                    batch_size=8192,
                    zero_copy_batch=True,
                )
                .iter_rows()
            )
        report = dict(
            format_version=1,
            modality=self.modality,
            model_path=self.model_path,
            similarity_threshold=float(self.similarity_threshold),
            phash_threshold=self.phash_threshold,
            audit_only=self.audit_only,
            index_fingerprint=self._index_fingerprint,
            benchmarks=list(self._index.benchmark_names),
            **_merge_audit(partials, self._index.benchmark_names),
        )
        target = audit_report_path or self.audit_report_path
        if target:
            _publish(report, target)
        return report

    def run(self, dataset, *, exporter=None, tracer=None, reduce=True, audit_report_path: Optional[str] = None):
        """Score once, audit all rows, then optionally remove matches."""
        from data_juicer.core.data.ray_dataset import RayDataset, filter_batch
        from data_juicer.core.tracer import should_trace_op

        _check_path(audit_report_path)
        data = _as_ray(dataset)
        wrapped = isinstance(dataset, RayDataset)
        result = RayDataset(data, auto_op_parallelism=self.use_auto_proc() or (self.use_cuda() and not self.num_gpus))
        target = audit_report_path or self.audit_report_path
        filtering = reduce and not self.audit_only
        self._running = True
        try:
            result.process([self], stats_only=True)
            scored = result.data is not data
        finally:
            self._running = False
        if target:
            if scored:
                result.data = result.data.materialize()
            self.summarize_audit(result, target)
        if filtering and scored:
            predicate = self.process
            if tracer and should_trace_op(tracer, self._name):
                predicate = wrap_filter_with_tracer(predicate, self._name, tracer, self.is_batched_op())
            if self.is_batched_op():
                result.data = result.data.map_batches(
                    partial(filter_batch, filter_func=predicate),
                    batch_format="pyarrow",
                    zero_copy_batch=True,
                    batch_size=DEFAULT_BATCH_SIZE,
                    runtime_env=self.runtime_env,
                )
            else:
                result.data = result.data.filter(predicate, runtime_env=self.runtime_env)
        return result if wrapped else result.data
