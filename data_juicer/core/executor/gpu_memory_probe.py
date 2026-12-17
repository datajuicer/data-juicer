"""Small-sample GPU memory preflight for partitioned Ray execution."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
from copy import copy, deepcopy
from fnmatch import fnmatchcase
from itertools import cycle, islice
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set, Tuple

from loguru import logger

from data_juicer.ops import Filter, Mapper, Pipeline
from data_juicer.utils.lazy_loader import LazyLoader

ray = LazyLoader("ray")

_REPORT_VERSION = 8
_OBSERVABILITY_VERSION = 5
_REPORT_NAME = "gpu_probe_results.json"
_MEMORY_HEADROOM = 1.10
_DEFAULT_MAX_GPU_WORKERS_PER_DEVICE = 5
# Probing N targets at once starts N model initializations at once, so a node
# with eight GPUs can pull several large checkpoints off shared storage
# simultaneously. Storage and host-memory bandwidth are not Ray resources, so no
# automatic policy can tell whether that fits; serializing is the only generally
# safe default. Deployments with local checkpoints or known I/O headroom opt in
# through an explicit partition.max_concurrent_gpu_probes.
_DEFAULT_AUTO_MAX_CONCURRENT_PROBES = 1
_PROGRESS_INTERVAL_SECONDS = 30.0
_MIB = 1024**2
# Preflight deliberately does not set this marker any more: operators that
# reacted to it with extra CUDA synchronizations could turn a normal model
# transfer into a multi-minute stall. It is still popped and restored around
# probe execution so a marker left in the surrounding environment cannot change
# what gets measured. Nothing in Data-Juicer sets it, so operators must not
# depend on observing it.
_PREFLIGHT_OP_ENV_VAR = "DATA_JUICER_GPU_PREFLIGHT_OP"


def _positive_number(value: Any) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def needs_gpu_probe(op) -> bool:
    """Return whether a CUDA op omitted both GPU scheduling hints."""
    return (
        getattr(op, "accelerator", None) == "cuda"
        and _positive_number(getattr(op, "num_gpus", None)) is None
        and _positive_number(getattr(op, "memory", None)) is None
    )


def needs_gpu_profile(op) -> bool:
    """Return whether a CUDA batch op can be timed by the preflight worker."""
    num_gpus = _positive_number(getattr(op, "num_gpus", None))
    return (
        getattr(op, "accelerator", None) == "cuda"
        and isinstance(op, (Mapper, Filter))
        and (num_gpus is None or num_gpus <= 1)
    )


def probe_sample_count(ops: Sequence) -> int:
    """Use one maximum configured GPU batch as the preflight sample size."""
    targets = [op for op in ops if needs_gpu_probe(op) or needs_gpu_profile(op)]
    return max((_normalized_batch_size(op) for op in targets), default=0)


def _normalized_batch_size(op) -> int:
    value = getattr(op, "batch_size", 1)
    if isinstance(value, bool):
        return 1
    try:
        return max(1, int(value))
    except (TypeError, ValueError):
        return 1


def fill_to_batch(rows: Sequence[Dict], batch_size: int) -> List[Dict]:
    """Return exactly one full batch, cycling surviving rows if necessary."""
    rows = list(rows)
    if not rows:
        raise RuntimeError("GPU preflight has no samples left for the next GPU operator.")
    if len(rows) >= batch_size:
        return rows[:batch_size]
    return list(islice(cycle(rows), batch_size))


def _declared_columns(op, attribute: str) -> Optional[Set[str]]:
    """Normalize an optional operator data-flow declaration.

    ``None`` deliberately means unknown, while an empty collection is a valid
    declaration.  The distinction is what lets old operators fall back to the
    ordered probe without being optimistically treated as independent.
    """
    value = getattr(op, attribute, None)
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    try:
        return {str(column).strip() for column in value if str(column).strip()}
    except TypeError:
        return None


def _column_paths_overlap(left: str, right: str) -> bool:
    """Return whether two top-level or nested column patterns can overlap."""
    if left == right:
        return True
    if left.startswith(right + ".") or right.startswith(left + "."):
        return True
    return fnmatchcase(left, right) or fnmatchcase(right, left)


def _columns_overlap(left: Set[str], right: Set[str]) -> bool:
    return any(_column_paths_overlap(a, b) for a in left for b in right)


def _dependency_closure(index: int, dependencies: Mapping[int, Set[int]]) -> Set[int]:
    closure: Set[int] = set()
    pending = list(dependencies.get(index, set()))
    while pending:
        dependency = pending.pop()
        if dependency in closure:
            continue
        closure.add(dependency)
        pending.extend(dependencies.get(dependency, set()))
    return closure


def plan_parallel_probe_jobs(
    ops: Sequence,
    pending_targets: Mapping[int, Any],
) -> Tuple[List[Dict[str, Any]], Dict[int, str]]:
    """Plan isolated probes whose target has only declared CPU ancestors.

    The planner is intentionally proof-based.  A missing read/write contract,
    a dataset-level operator, an index-generating operator, a different runtime
    environment, or a preceding GPU data dependency keeps that target on the
    existing ordered replay path.
    """
    reads = [_declared_columns(op, "_input_columns") for op in ops]
    writes = [_declared_columns(op, "_output_columns") for op in ops]
    dependencies: Dict[int, Set[int]] = {index: set() for index in range(len(ops))}

    for index, op in enumerate(ops):
        if reads[index] is None or writes[index] is None:
            continue
        for earlier in range(index):
            # Non-Mapper operators can change row membership/order, so all
            # later stages depend on them even when their columns are disjoint.
            if not isinstance(ops[earlier], Mapper):
                dependencies[index].add(earlier)
            if reads[earlier] is None or writes[earlier] is None:
                continue
            if _columns_overlap(writes[earlier], reads[index] | writes[index]):
                dependencies[index].add(earlier)

    jobs: List[Dict[str, Any]] = []
    fallback_reasons: Dict[int, str] = {}
    for index, target in pending_targets.items():
        if not isinstance(target, (Mapper, Filter)):
            fallback_reasons[index] = "target is not a Mapper/Filter"
            continue

        missing = [earlier for earlier in range(index + 1) if reads[earlier] is None or writes[earlier] is None]
        if missing:
            names = [getattr(ops[item], "_name", type(ops[item]).__name__) for item in missing]
            fallback_reasons[index] = "missing input_columns/output_columns: " + ", ".join(names)
            continue

        ancestors = sorted(_dependency_closure(index, dependencies))
        unsupported = [
            item
            for item in ancestors
            if not isinstance(ops[item], (Mapper, Filter)) or getattr(ops[item], "index_key", None) is not None
        ]
        if getattr(target, "index_key", None) is not None:
            unsupported.append(index)
        if unsupported:
            names = [getattr(ops[item], "_name", type(ops[item]).__name__) for item in unsupported]
            fallback_reasons[index] = "requires dataset-level replay: " + ", ".join(names)
            continue

        gpu_ancestors = [item for item in ancestors if getattr(ops[item], "accelerator", None) == "cuda"]
        if gpu_ancestors:
            names = [getattr(ops[item], "_name", type(ops[item]).__name__) for item in gpu_ancestors]
            fallback_reasons[index] = "depends on earlier GPU operator(s): " + ", ".join(names)
            continue

        target_runtime_env = getattr(target, "runtime_env", None)
        incompatible = [item for item in ancestors if getattr(ops[item], "runtime_env", None) != target_runtime_env]
        if incompatible:
            names = [getattr(ops[item], "_name", type(ops[item]).__name__) for item in incompatible]
            fallback_reasons[index] = "has incompatible ancestor runtime_env: " + ", ".join(names)
            continue

        jobs.append(
            {
                "op_index": index,
                "target": target,
                "dependencies": [ops[item] for item in ancestors],
                "dependency_indices": ancestors,
            }
        )

    return jobs, fallback_reasons


def _numeric_sequence_info(feature) -> tuple[int, Optional[str]]:
    """Return nesting depth and leaf dtype for a numeric sequence feature."""
    if hasattr(feature, "shape") and hasattr(feature, "dtype"):
        return len(feature.shape), str(feature.dtype)

    depth = 0
    while hasattr(feature, "feature"):
        depth += 1
        feature = feature.feature
    dtype = str(getattr(feature, "dtype", ""))
    if dtype == "bool" or dtype.startswith(("int", "uint", "float", "complex")):
        return depth, dtype
    return 0, None


def _array_columns_from_rows(rows: Sequence[Dict]) -> set[str]:
    """Find columns whose in-memory values are already NumPy arrays."""
    import numpy as np

    return {key for row in rows for key, value in row.items() if isinstance(value, np.ndarray)}


def _dataset_with_array_format(dataset, columns: Sequence[str]):
    """Restore selected Arrow sequence columns as NumPy arrays for an op."""
    columns = [column for column in columns if column in dataset.column_names]
    if not columns:
        return dataset

    import numpy as np

    dtypes = {column: _numeric_sequence_info(dataset.features[column])[1] for column in columns}

    def restore_arrays(batch):
        for column in columns:
            dtype = dtypes[column]
            batch[column] = [np.asarray(value, dtype=dtype) if value is not None else None for value in batch[column]]
        return batch

    # A custom transform deliberately returns list[np.ndarray]. The built-in
    # NumPy formatter instead returns an outer object ndarray for variable
    # image shapes, making common mapper code such as ``values or fallback``
    # fail with an ambiguous truth-value error.
    return dataset.with_transform(restore_arrays)


def _rows_with_numpy_arrays(dataset, inherited_columns: Sequence[str]) -> List[Dict]:
    """Materialize rows without losing multi-dimensional numeric arrays.

    ``Dataset.to_list()`` converts arrays emitted by an upstream mapper into
    Python lists.  That changes the contract for pipelines such as image
    bucket preprocessing, whose downstream GPU mapper calls NumPy attributes
    such as ``shape`` and ``size``.  Preserve inherited array columns and new
    multi-dimensional numeric sequence columns while leaving ordinary lists
    (for example ``images: [path]``) untouched.
    """
    rows = dataset.to_list()
    if not rows:
        return rows

    array_columns = set(inherited_columns)
    array_columns.update(
        column for column, feature in dataset.features.items() if _numeric_sequence_info(feature)[0] >= 2
    )
    formatted = _dataset_with_array_format(dataset, sorted(array_columns))
    active_columns = array_columns.intersection(dataset.column_names)
    for index, row in enumerate(rows):
        formatted_row = formatted[index]
        for column in active_columns:
            value = formatted_row[column]
            _, dtype = _numeric_sequence_info(dataset.features[column])
            # Restore the Arrow leaf dtype explicitly so a uint8 image cannot
            # be promoted to int64 during an array-formatting round trip.
            if dtype is not None and hasattr(value, "astype"):
                value = value.astype(dtype, copy=False)
            row[column] = value
    return rows


def calculate_resource_plan(
    measured_mb: float,
    total_mb: float,
    max_gpu_workers_per_device: int = _DEFAULT_MAX_GPU_WORKERS_PER_DEVICE,
) -> Dict[str, float]:
    """Convert a measured peak into memory and conservative Ray resources.

    ``memory_fraction`` records what the operator actually needs. ``num_gpus``
    is the Ray scheduling request and also reserves a compute slot, preventing
    a tiny model from creating an unbounded number of actors on one device.
    """
    if measured_mb <= 0:
        raise RuntimeError(f"GPU preflight measured an invalid peak ({measured_mb} MiB).")
    if total_mb <= 0:
        raise RuntimeError(f"GPU preflight found an invalid GPU capacity ({total_mb} MiB).")
    if isinstance(max_gpu_workers_per_device, bool) or max_gpu_workers_per_device < 1:
        raise ValueError("max_gpu_workers_per_device must be a positive integer")

    planned_mb = int(math.ceil(measured_mb * _MEMORY_HEADROOM))
    if planned_mb > total_mb:
        raise RuntimeError(
            f"GPU preflight requires {planned_mb} MiB after 10% headroom, "
            f"but the assigned GPU has only {total_mb:.0f} MiB. "
            "Automatic probing supports only operators that fit on one GPU; "
            "configure memory and num_gpus explicitly for multi-GPU operators."
        )

    memory_fraction = math.ceil(planned_mb / total_mb * 100) / 100
    memory_fraction = min(1.0, max(0.01, memory_fraction))
    compute_fraction = 1.0 / int(max_gpu_workers_per_device)
    num_gpus = min(1.0, max(memory_fraction, compute_fraction))
    return {
        "planned_memory_mb": planned_mb,
        "memory": planned_mb / 1024,
        "memory_fraction": memory_fraction,
        "num_gpus": num_gpus,
    }


def scheduling_num_gpus(op_name: str, num_gpus: float, memory_fraction: float) -> float:
    """Return a Ray request that also enforces the measured memory share.

    Ray places actors using ``num_gpus`` alone, while actor planning also
    accounts for the measured ``memory_fraction``. A request smaller than the
    measured share therefore lets Ray co-locate more actors on one device than
    its memory allows, so the request is raised to keep both views identical.
    """
    if memory_fraction <= num_gpus + 1e-9:
        return num_gpus
    effective = min(1.0, memory_fraction)
    logger.warning(
        f"Op[{op_name}] requests num_gpus={num_gpus:.2f}, but GPU preflight measured a memory "
        f"share of {memory_fraction:.2f} of one device. Raising the Ray request to "
        f"{effective:.2f} so scheduling cannot pack more actors on a device than its memory "
        "allows. Reduce the operator batch size to keep more actors per device."
    )
    return effective


def _config_hash(op) -> str:
    from data_juicer.core.executor.probe_fingerprint import normalized_config

    config = normalized_config(getattr(op, "_op_cfg", {getattr(op, "_name", type(op).__name__): {}}))
    payload = json.dumps(config, sort_keys=True, ensure_ascii=False, default=str, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _cuda_memory_snapshot() -> Dict[str, float]:
    """Read process-visible GPU usage and capacity through PyTorch."""
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError(
            "GPU preflight expected exactly one Ray-assigned GPU, " f"but PyTorch sees {torch.cuda.device_count()}."
        )
    free_bytes, total_bytes = torch.cuda.mem_get_info(0)
    properties = torch.cuda.get_device_properties(0)
    return {
        "used_mb": (total_bytes - free_bytes) / _MIB,
        "total_mb": total_bytes / _MIB,
        "gpu_name": properties.name,
    }


def _read_gpu_hardware() -> Dict[str, float]:
    return _cuda_memory_snapshot()


def _gpu_assignment_context() -> str:
    try:
        gpu_ids = ray.get_runtime_context().get_accelerator_ids().get("GPU", [])
    except Exception:
        gpu_ids = "unavailable"
    return f"CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')!r}, Ray GPU IDs={gpu_ids}"


def _measure_cuda_call(function: Callable[[], Any]) -> Tuple[Any, Dict[str, float]]:
    """Run ``function`` without touching its CUDA context concurrently.

    Probe workers are disposable and reserve a full GPU, so their allocator
    history starts clean.  Let the operator initialize CUDA exactly as a
    formal Ray actor would, then combine PyTorch's allocator peak with the
    process-visible device usage after the call.  A background
    ``cudaMemGetInfo`` polling thread used to run during model construction;
    it could serialize hundreds of parameter transfers on the same CUDA
    context and make ``model.to(cuda)`` take minutes.

    The allocator peak captures transient PyTorch allocations.  The final
    device snapshot covers persistent allocations made by other runtimes such
    as Paddle.  Counting all final device usage is deliberately conservative
    if an unmanaged process is sharing the Ray-assigned GPU.
    """
    result = function()
    import torch

    torch.cuda.synchronize(0)
    final = _cuda_memory_snapshot()
    torch_peak_mb = torch.cuda.max_memory_reserved(0) / _MIB
    measured_mb = max(final["used_mb"], torch_peak_mb)
    return result, {
        **final,
        "baseline_used_mb": 0.0,
        "peak_used_mb": final["used_mb"],
        "torch_peak_reserved_mb": torch_peak_mb,
        "measured_memory_mb": measured_mb,
        "memory_measurement_mode": "post_call_device_usage_and_allocator_peak",
    }


def _rows_to_batch(rows: Sequence[Dict]) -> Dict[str, List[Any]]:
    columns: List[str] = []
    seen = set()
    for row in rows:
        for column in row:
            if column not in seen:
                seen.add(column)
                columns.append(column)
    return {column: [row.get(column) for row in rows] for column in columns}


def _batch_to_rows(batch: Mapping[str, Sequence[Any]]) -> List[Dict[str, Any]]:
    if not batch:
        return []
    lengths = {len(values) for values in batch.values()}
    if len(lengths) != 1:
        raise RuntimeError(f"GPU preflight operator returned inconsistent batch column lengths: {sorted(lengths)}")
    row_count = lengths.pop()
    return [{column: values[index] for column, values in batch.items()} for index in range(row_count)]


def _probe_execution_kwargs(init_kwargs: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    """Return operator kwargs for a probe worker, overriding only what must change.

    Keep all work in the disposable Ray worker: dataset-level multiprocessing
    after CUDA initialization would fork an unsafe child.  Fault tolerance is
    not an execution detail of the worker, so ``skip_op_error`` stays as the
    recipe set it.  Forcing it off made preflight stricter than the formal run,
    which defaults to skipping, so a handful of invalid rows in the sample
    aborted the job before it started.
    """
    kwargs = dict(init_kwargs or {})
    kwargs.update(num_proc=None, auto_op_parallelism=False)
    return kwargs


def _validate_measured_sample(op, input_count: Optional[int], output_count: Optional[int]) -> None:
    """Reject a measurement whose batch left nothing behind.

    Honoring ``skip_op_error`` means one invalid row can drop a whole batch.
    The probe measures a single batch and repeats it, so a dropped batch is not
    a statistical loss: every timing and memory number would then describe the
    error path rather than the operator, and the resulting plan would be far
    too optimistic.  A Mapper keeps its rows, so an empty result is never a
    valid measurement -- only the reason differs, and the plan is unusable
    either way.  A Filter may legitimately keep nothing, which only makes
    throughput and output ratio worst-case.
    """
    if not input_count or output_count is None or output_count > 0:
        return
    name = getattr(op, "_name", type(op).__name__)
    if isinstance(op, Mapper):
        if getattr(op, "skip_op_error", False):
            reason = (
                "skip_op_error dropped the whole batch, so the measurement describes the error "
                "path instead of the operator. Check the operator log for the skipped error, move "
                "the sample with partition.gpu_probe_sample_offset or "
                "partition.gpu_probe_sample_shuffle, or set skip_op_error: false to fail on the "
                "original exception."
            )
        else:
            reason = (
                "skip_op_error is disabled, so the operator returned an empty batch where it "
                "should have raised. A Mapper owes one row per input row; fix the operator or "
                "move the sample with partition.gpu_probe_sample_offset or "
                "partition.gpu_probe_sample_shuffle."
            )
        raise RuntimeError(
            f"GPU preflight measured Op[{name}] on {input_count} sample(s) and got no rows back. {reason}"
        )
    logger.warning(
        f"GPU preflight measured Op[{name}] on {input_count} sample(s) that all left the pipeline, "
        "so its throughput and output ratio are worst-case. If this is unexpected, check the "
        "operator log for errors skipped by skip_op_error."
    )


def _construct_probe_op(spec: Mapping[str, Any]):
    kwargs = _probe_execution_kwargs(spec.get("init_kwargs"))
    return spec["op_class"](*(spec.get("init_args") or ()), **kwargs)


def _run_probe_op_rows(spec: Mapping[str, Any], rows: Sequence[Dict]) -> List[Dict]:
    """Execute one Mapper/Filter directly on batches without an Arrow round-trip."""
    op = _construct_probe_op(spec)
    return _run_constructed_probe_op_rows(op, rows)


def _run_constructed_probe_op_rows(op, rows: Sequence[Dict]) -> List[Dict]:
    """Run rows through an already initialized operator instance."""
    from data_juicer.ops.fused_batch_executor import execute_sequential_batch

    batch_size = _normalized_batch_size(op) if op.is_batched_op() else 1
    output_rows: List[Dict] = []
    for offset in range(0, len(rows), batch_size):
        # A fresh copy per row also breaks aliases introduced by fill_to_batch.
        # Otherwise warmup can populate shared stats and make steady sampling
        # measure only the operator's already-computed fast path.
        batch = _rows_to_batch([deepcopy(row) for row in rows[offset : offset + batch_size]])
        result = execute_sequential_batch(
            batch,
            [op],
            rank=0,
            owner_name="GPU memory preflight",
        )
        output_rows.extend(_batch_to_rows(result))
    return output_rows


def _profile_probe_target(
    spec: Mapping[str, Any],
    rows: Sequence[Dict],
    warmup_batches: int,
    steady_batches: int,
) -> Tuple[List[Dict], Dict[str, Any]]:
    """Measure model initialization separately from warmup and steady state."""
    target_name = str(spec.get("op_name") or "unknown")
    init_started = time.monotonic()
    logger.info(f"GPU preflight profile Op[{target_name}] constructing operator instance.")
    op = _construct_probe_op(spec)
    initialization = time.monotonic() - init_started
    logger.info(f"GPU preflight profile Op[{target_name}] constructed operator instance " f"in {initialization:.2f}s.")

    warmup_started = time.monotonic()
    for batch_index in range(warmup_batches):
        batch_started = time.monotonic()
        logger.info(
            f"GPU preflight profile Op[{target_name}] starting warmup batch " f"{batch_index + 1}/{warmup_batches}."
        )
        _run_constructed_probe_op_rows(op, rows)
        logger.info(
            f"GPU preflight profile Op[{target_name}] finished warmup batch "
            f"{batch_index + 1}/{warmup_batches} in "
            f"{time.monotonic() - batch_started:.2f}s."
        )
    warmup = time.monotonic() - warmup_started

    steady_durations: List[float] = []
    steady_outputs: List[int] = []
    output_rows: List[Dict] = []
    for batch_index in range(steady_batches):
        batch_started = time.monotonic()
        logger.info(
            f"GPU preflight profile Op[{target_name}] starting steady batch " f"{batch_index + 1}/{steady_batches}."
        )
        output_rows = _run_constructed_probe_op_rows(op, rows)
        batch_seconds = time.monotonic() - batch_started
        steady_durations.append(batch_seconds)
        steady_outputs.append(len(output_rows))
        logger.info(
            f"GPU preflight profile Op[{target_name}] finished steady batch "
            f"{batch_index + 1}/{steady_batches} in {batch_seconds:.2f}s; "
            f"output_rows={len(output_rows)}."
        )

    steady_total = sum(steady_durations)
    input_rows = len(rows) * steady_batches
    output_count = sum(steady_outputs)
    profile = {
        # Warmup excess over an ordinary batch includes lazy model loading.
        # With no warmup there is no separate observation of this overhead.
        "construction": initialization,
        "initialization": initialization + max(0.0, warmup - warmup_batches * steady_total / steady_batches),
        "warmup": warmup,
        "steady_total": steady_total,
        "steady_batch_seconds": steady_total / steady_batches,
        "steady_rows_per_second": input_rows / steady_total if steady_total > 0 else 0.0,
        "output_ratio": output_count / input_rows if input_rows else 0.0,
        "warmup_batches": warmup_batches,
        "steady_batches": steady_batches,
    }
    return output_rows, profile


def _op_spec(op) -> Dict[str, Any]:
    return {
        "op_class": type(op),
        "init_args": getattr(op, "_init_args", ()),
        "init_kwargs": getattr(op, "_init_kwargs", {}),
        "op_name": getattr(op, "_name", None) or type(op).__name__,
        "batch_size": _normalized_batch_size(op),
    }


def _run_parallel_probe_job(job: Mapping[str, Any], source_rows: List[Dict]) -> Dict[str, Any]:
    """Replay declared CPU ancestors and measure one target in one worker."""
    target = job["target"]
    target_name = target["op_name"]
    op_index = int(job["op_index"])
    target_batch_size = int(target["batch_size"])
    started = time.monotonic()
    dependency_timings: Dict[str, float] = {}
    dependency_names = [dependency["op_name"] for dependency in job["dependencies"]]
    logger.info(
        "GPU preflight worker started Op[{}] at recipe index {}: source_rows={}, "
        "target_batch={}, dependencies={}, {}".format(
            target_name,
            op_index,
            len(source_rows),
            target_batch_size,
            dependency_names,
            _gpu_assignment_context(),
        )
    )

    try:
        # Pure Mapper ancestry preserves row count, so it only needs the target's
        # one batch. Keep the full sampled prefix when a Filter may remove rows.
        has_filter = any(issubclass(dependency["op_class"], Filter) for dependency in job["dependencies"])
        rows = list(source_rows if has_filter else source_rows[:target_batch_size])
        for dependency in job["dependencies"]:
            dependency_name = dependency["op_name"]
            dependency_started = time.monotonic()
            logger.info(
                f"GPU preflight worker Op[{target_name}] starting dependency "
                f"Op[{dependency_name}] with {len(rows)} row(s)."
            )
            rows = _run_probe_op_rows(dependency, rows)
            dependency_seconds = time.monotonic() - dependency_started
            dependency_timings[dependency_name] = dependency_seconds
            logger.info(
                f"GPU preflight worker Op[{target_name}] finished dependency "
                f"Op[{dependency_name}] in {dependency_seconds:.2f}s; "
                f"output_rows={len(rows)}."
            )
            if not rows:
                raise RuntimeError(
                    f"GPU preflight has no samples left after dependency Op[{dependency_name}]. "
                    "A strict filter or errors skipped by skip_op_error removed the whole sample; "
                    "move the sample with partition.gpu_probe_sample_offset or "
                    "partition.gpu_probe_sample_shuffle."
                )

        target_rows = fill_to_batch(rows, target_batch_size)

        warmup_batches = max(0, int(job.get("warmup_batches", 1)))
        steady_batches = max(1, int(job.get("steady_batches", 3)))

        def run_target():
            # Keep operator execution identical to the formal Ray actor.  A
            # diagnostic marker used here in the past enabled extra CUDA
            # synchronizations in custom operators and could turn a normal
            # model transfer into a multi-minute preflight stall.
            previous_marker = os.environ.pop(_PREFLIGHT_OP_ENV_VAR, None)
            try:
                return _profile_probe_target(target, target_rows, warmup_batches, steady_batches)
            finally:
                if previous_marker is None:
                    os.environ.pop(_PREFLIGHT_OP_ENV_VAR, None)
                else:
                    os.environ[_PREFLIGHT_OP_ENV_VAR] = previous_marker

        target_started = time.monotonic()
        logger.info(
            f"GPU preflight worker Op[{target_name}] starting measured target " f"with {len(target_rows)} row(s)."
        )
        (output_rows, profile), metrics = _measure_cuda_call(run_target)
        target_seconds = time.monotonic() - target_started
        total_seconds = time.monotonic() - started
        logger.info(
            f"GPU preflight worker completed Op[{target_name}] at recipe index {op_index}: "
            f"target={target_seconds:.2f}s, total={total_seconds:.2f}s, "
            f"peak={metrics['measured_memory_mb']:.0f} MiB."
        )
        return {
            "op_index": op_index,
            "sample_count": len(target_rows),
            "output_count": len(output_rows),
            "metrics": metrics,
            "profile": profile,
            "timing_seconds": {
                "dependencies": dependency_timings,
                "target": target_seconds,
                "total": total_seconds,
            },
        }
    except Exception:
        logger.exception(
            f"GPU preflight worker failed Op[{target_name}] at recipe index {op_index} "
            f"after {time.monotonic() - started:.2f}s."
        )
        raise


def _run_probe_stage(
    op_class,
    init_args,
    init_kwargs,
    rows: List[Dict],
    measure_memory: bool,
    warmup_batches: int = 0,
    steady_batches: int = 1,
    op_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Run one recipe stage in a disposable Ray worker."""
    from datasets import Dataset, disable_caching

    disable_caching()
    # Hugging Face Datasets treats ``num_proc=1`` as multiprocessing and
    # starts a forked child.  CUDA has already been initialized in this
    # disposable Ray worker so that model construction is included in the
    # peak; using a fork here both fails CUDA re-initialization and would hide
    # the child's allocator peak from this process.  ``None`` keeps the whole
    # probe stage in the Ray worker while still processing batches serially.
    kwargs = _probe_execution_kwargs(init_kwargs)

    def run_stage_once():
        op = op_class(*(init_args or ()), **kwargs)
        array_columns = _array_columns_from_rows(rows)
        input_dataset = _dataset_with_array_format(Dataset.from_list(rows), array_columns)
        output = op.run(input_dataset)
        return _rows_with_numpy_arrays(output, array_columns)

    def profile_stage():
        target_name = str(op_name or getattr(op_class, "_name", None) or op_class.__name__)
        previous_marker = os.environ.pop(_PREFLIGHT_OP_ENV_VAR, None)
        try:
            init_started = time.monotonic()
            logger.info(f"GPU preflight profile Op[{target_name}] constructing operator instance.")
            op = op_class(*(init_args or ()), **kwargs)
            initialization = time.monotonic() - init_started
            logger.info(
                f"GPU preflight profile Op[{target_name}] constructed operator instance " f"in {initialization:.2f}s."
            )
            array_columns = _array_columns_from_rows(rows)

            def execute_once():
                input_dataset = _dataset_with_array_format(Dataset.from_list(rows), array_columns)
                return _rows_with_numpy_arrays(op.run(input_dataset), array_columns)

            warmup_started = time.monotonic()
            for batch_index in range(warmup_batches):
                batch_started = time.monotonic()
                logger.info(
                    f"GPU preflight profile Op[{target_name}] starting warmup batch "
                    f"{batch_index + 1}/{warmup_batches}."
                )
                execute_once()
                logger.info(
                    f"GPU preflight profile Op[{target_name}] finished warmup batch "
                    f"{batch_index + 1}/{warmup_batches} in "
                    f"{time.monotonic() - batch_started:.2f}s."
                )
            warmup = time.monotonic() - warmup_started

            durations = []
            output_counts = []
            output_rows = []
            repeats = max(1, steady_batches)
            for batch_index in range(repeats):
                batch_started = time.monotonic()
                logger.info(
                    f"GPU preflight profile Op[{target_name}] starting steady batch " f"{batch_index + 1}/{repeats}."
                )
                output_rows = execute_once()
                batch_seconds = time.monotonic() - batch_started
                durations.append(batch_seconds)
                output_counts.append(len(output_rows))
                logger.info(
                    f"GPU preflight profile Op[{target_name}] finished steady batch "
                    f"{batch_index + 1}/{repeats} in {batch_seconds:.2f}s; "
                    f"output_rows={len(output_rows)}."
                )
            steady_total = sum(durations)
            input_count = len(rows) * repeats
            return output_rows, {
                "construction": initialization,
                "initialization": initialization + max(0.0, warmup - warmup_batches * steady_total / repeats),
                "warmup": warmup,
                "steady_total": steady_total,
                "steady_batch_seconds": steady_total / repeats,
                "steady_rows_per_second": input_count / steady_total if steady_total > 0 else 0.0,
                "output_ratio": sum(output_counts) / input_count if input_count else 0.0,
                "warmup_batches": warmup_batches,
                "steady_batches": repeats,
            }
        finally:
            if previous_marker is None:
                os.environ.pop(_PREFLIGHT_OP_ENV_VAR, None)
            else:
                os.environ[_PREFLIGHT_OP_ENV_VAR] = previous_marker

    if measure_memory:
        (output_rows, profile), metrics = _measure_cuda_call(profile_stage)
    else:
        output_rows = run_stage_once()
        metrics = None
    result = {"rows": output_rows}
    if measure_memory:
        result["metrics"] = metrics
        result["profile"] = profile
    return result


class GPUMemoryProbe:
    """Resolve missing GPU resources before formal partitioned execution."""

    def __init__(
        self,
        work_dir: str,
        *,
        max_gpu_workers_per_device: int = _DEFAULT_MAX_GPU_WORKERS_PER_DEVICE,
        max_concurrent_probes: Optional[int] = None,
        probe_timeout_seconds: Optional[float] = None,
        reuse_report: bool = True,
        strict_cache: bool = False,
        oom_policy: str = "fail",
        profile_configured_ops: bool = True,
        warmup_batches: int = 1,
        steady_batches: int = 3,
        sample_offset: int = 0,
        sample_shuffle: bool = False,
        sample_seed: Optional[int] = None,
        resident_tuning: Optional[Dict] = None,
        profile_cache_dir: Optional[str] = None,
        stage_runner: Optional[Callable] = None,
        parallel_runner: Optional[Callable] = None,
        hardware_reader: Optional[Callable] = None,
    ):
        if isinstance(max_gpu_workers_per_device, bool) or max_gpu_workers_per_device < 1:
            raise ValueError("max_gpu_workers_per_device must be a positive integer")
        if max_concurrent_probes is not None and (
            isinstance(max_concurrent_probes, bool) or int(max_concurrent_probes) < 1
        ):
            raise ValueError("max_concurrent_probes must be a positive integer or None")
        if probe_timeout_seconds is not None and (
            isinstance(probe_timeout_seconds, bool)
            or not math.isfinite(float(probe_timeout_seconds))
            or float(probe_timeout_seconds) <= 0
        ):
            raise ValueError("probe_timeout_seconds must be a positive number or None")
        if isinstance(warmup_batches, bool) or int(warmup_batches) < 0:
            raise ValueError("warmup_batches must be a non-negative integer")
        if isinstance(steady_batches, bool) or int(steady_batches) < 1:
            raise ValueError("steady_batches must be a positive integer")
        if isinstance(sample_offset, bool) or int(sample_offset) < 0:
            raise ValueError("sample_offset must be a non-negative integer")
        if sample_seed is not None and isinstance(sample_seed, bool):
            raise ValueError("sample_seed must be an integer or None")
        if oom_policy not in ("fail", "adaptive"):
            raise ValueError("gpu_probe_oom_policy must be fail or adaptive")
        if type(profile_configured_ops) is not bool:
            raise ValueError("gpu_probe_profile_configured_ops must be a boolean")
        self.reuse_report = reuse_report
        # Shared resident measurements must never rely on a job-local config match.
        self.strict_cache = strict_cache or resident_tuning is not None
        self.resident_tuning = resident_tuning
        self.profile_cache_dir = profile_cache_dir or os.path.join(os.path.dirname(work_dir), ".ej-resident-profiles")
        self.shared_report = None
        self.reused_stages = 0
        self.profile_configured_ops = profile_configured_ops
        self.oom_policy = oom_policy
        self.work_dir = work_dir
        self.report_path = os.path.join(work_dir, _REPORT_NAME)
        self.max_gpu_workers_per_device = int(max_gpu_workers_per_device)
        self.max_concurrent_probes = int(max_concurrent_probes) if max_concurrent_probes is not None else None
        self.probe_timeout_seconds = float(probe_timeout_seconds) if probe_timeout_seconds is not None else None
        self.warmup_batches = int(warmup_batches)
        self.steady_batches = int(steady_batches)
        self.sample_offset = int(sample_offset)
        self.sample_shuffle = bool(sample_shuffle)
        self.sample_seed = int(sample_seed) if sample_seed is not None else None
        # Where the sample actually came from, which is not always what was
        # asked for once a sampling preference degrades back to the head.
        self._sample_source = "the dataset head"
        self._stage_runner = stage_runner or self._run_stage_with_ray
        self._parallel_runner = parallel_runner or self._run_parallel_jobs_with_ray
        self._hardware_reader = hardware_reader or self._read_hardware_with_ray

    def resolve_admission(self, dataset, ops, *, allow_measurement):
        """Skip performance sampling, retaining the resident pool's memory admission contract."""
        from .resident_probe import run_resident_probe

        candidates = {i: op for i, op in enumerate(ops) if getattr(op, "accelerator", None) == "cuda"}
        if not candidates or not all(needs_gpu_profile(op) for op in candidates.values()):
            raise ValueError("auto_plan requires single-device CUDA mapper stages")
        for op in candidates.values():
            # A public caller may reuse an operator from an earlier profiled job.
            # Its input mix and rate are specific to that job.
            op._ej_resident_profile = None
            op._gpu_rows_per_second = 0.0
        unknown = [op for op in candidates.values() if not _positive_number(getattr(op, "_gpu_memory_fraction", None))]
        density = self.resident_tuning["actors_per_gpu"]
        if not unknown or density == 1:
            for op in unknown:
                # The actor has an entire GPU and loads at most one model. Check
                # its real work in-band instead of running a duplicate input.
                op._ej_runtime_memory_limit = self.resident_tuning["memory_fraction_limit"]
                op._ej_runtime_batch_ceiling = getattr(op, "_ej_runtime_batch_ceiling", op.batch_size)
                op.batch_size = 1
                op._init_kwargs["batch_size"] = 1
            for op in candidates.values():
                if not op.num_gpus:
                    op.num_gpus = 1 / density
                    op._init_kwargs["num_gpus"] = op.num_gpus
            return []
        if not allow_measurement:
            raise ValueError("GPU preflight is disabled and a resident stage has no calibrated memory fraction")
        rows, _ = self._collect_probe_rows(dataset, self.resident_tuning["probe_rows"])
        if not rows:
            raise ValueError("Cannot determine GPU memory admission on empty input")
        records = run_resident_probe(self, ops, candidates, rows, admission_only=True)
        for record in records:
            self._accept_record(ops[record["op_index"]], record)
        self._save_report(records)
        return records

    def _probe_input(self, dataset, ops, targets):
        barriers = [
            getattr(op, "_name", type(op).__name__) for op in ops[: max(targets) + 1] if isinstance(op, Pipeline)
        ]
        if barriers:
            raise RuntimeError(
                "GPU preflight cannot replay recipe stages across Pipeline operator(s): "
                f"{', '.join(barriers)}. Configure downstream GPU operators' memory and num_gpus "
                "explicitly and set partition.gpu_probe_profile_configured_ops=false. "
                "To disable all probing instead, also configure actor counts and set "
                "partition.gpu_preflight_enabled=false. Explicit resources alone do not disable profiling."
            )

        count = (
            self.resident_tuning["probe_rows"] if self.resident_tuning else probe_sample_count(list(targets.values()))
        )
        rows, source = self._collect_probe_rows(dataset, count)
        if not rows:
            raise RuntimeError("GPU preflight cannot run because the input dataset is empty.")
        return rows, source

    def _strict_records(self, dataset, ops, candidates, rows):
        """Validate expensive identities only for explicitly requested, reusable measurements."""
        from data_juicer.core.executor.probe_fingerprint import cache_contexts

        try:
            self._cache_contexts = cache_contexts(
                dataset, ops, rows, extra_runtime=("resident_probe.py",) if self.resident_tuning else ()
            )
        except Exception as error:
            logger.warning(f"GPU probe cache disabled: input/dependency identity unavailable: {error}")
            return {}
        if not set(candidates) <= self._cache_contexts.keys():
            return {}
        if not self.resident_tuning:
            return self._select_reusable_records(candidates, self._load_report())

        # The job report may describe a different interval. Look up the shared
        # report by identity even when a previous interval wrote a local report.
        identity = [self._cache_contexts[i] for i in candidates]
        key = json.dumps(
            [
                identity,
                self.resident_tuning,
                self._sample_policy(),
                self.warmup_batches,
                self.steady_batches,
                self.max_gpu_workers_per_device,
                self.oom_policy,
            ],
            sort_keys=True,
        )
        self.shared_report = os.path.join(self.profile_cache_dir, hashlib.sha256(key.encode()).hexdigest() + ".json")
        for path in (self.report_path, self.shared_report):
            matches = self._select_reusable_records(candidates, self._load_report(path))
            if set(matches) == set(candidates) and all(
                r.get("resident_profile", {}).get("trials") for r in matches.values()
            ):
                return matches
        return {}

    def resolve(self, dataset, ops: Sequence) -> List[Dict[str, Any]]:
        """Load reusable measurements, then probe all remaining target ops."""
        candidates = {
            index: op
            for index, op in enumerate(ops)
            if needs_gpu_probe(op) or (self.profile_configured_ops and needs_gpu_profile(op))
        }
        if self.resident_tuning:
            gpu_indices = {i for i, op in enumerate(ops) if getattr(op, "accelerator", None) == "cuda"}
            if not candidates or set(candidates) != gpu_indices:
                raise ValueError("auto_plan requires all CUDA stages to support single-device profiling")
        if not candidates:
            return []

        pipeline_targets = [op for op in candidates.values() if isinstance(op, Pipeline)]
        if pipeline_targets:
            names = ", ".join(getattr(op, "_name", type(op).__name__) for op in pipeline_targets)
            raise RuntimeError(
                f"GPU preflight does not support Pipeline operators ({names}). "
                "Configure their memory and num_gpus explicitly."
            )

        self._cache_contexts = {}
        self.shared_report = None
        self.reused_stages = 0
        rows = None
        reusable = {}
        if self.reuse_report and self._sample_is_reproducible():
            if self.strict_cache:
                # Use the same snapshot for sampling and validation.
                if callable(getattr(getattr(dataset, "data", None), "materialize", None)):
                    dataset.data = dataset.data.materialize()
                rows, sample_source = self._probe_input(dataset, ops, candidates)
                reusable = self._strict_records(dataset, ops, candidates, rows)
            else:
                # Preserve ordinary preflight: a local hit needs no dataset reads.
                reusable = self._select_reusable_records(candidates, self._load_report())

        pending = {index: op for index, op in candidates.items() if index not in reusable}
        if pending and rows is None:
            rows, sample_source = self._probe_input(dataset, ops, pending)
        if self.resident_tuning and pending:
            from .resident_probe import run_resident_probe

            records = run_resident_probe(self, ops, candidates, rows)
            for record in records:
                self._accept_record(ops[record["op_index"]], record)
            self._save_report(records)
            return records
        self.reused_stages = len(reusable)
        if self.resident_tuning and reusable:
            self._save_report(list(reusable.values()))
        for index, record in reusable.items():
            self._apply_record(ops[index], record)
            logger.info(f"Reusing GPU preflight result for Op[{record['op_name']}]")
        if not pending:
            return [reusable[index] for index in sorted(reusable)]

        last_target = max(pending)
        logger.info(
            f"Running GPU memory preflight for {len(pending)} operator(s) "
            f"with {len(rows)} sample(s) taken from {sample_source}."
        )
        new_records: Dict[int, Dict[str, Any]] = {}

        parallel_jobs, fallback_reasons = plan_parallel_probe_jobs(ops[: last_target + 1], pending)
        if self.oom_policy == "adaptive":
            # Each retry uses a fresh disposable worker. Keep ordered lineage
            # and prevent concurrent failed attempts from retaining GPU state.
            parallel_jobs = []
        parallel_indices = {job["op_index"] for job in parallel_jobs}
        for index, reason in fallback_reasons.items():
            logger.info(
                "GPU preflight keeps Op[{}] at recipe index {} on ordered replay: {}".format(
                    getattr(ops[index], "_name", type(ops[index]).__name__), index, reason
                )
            )

        if parallel_jobs:
            names = [getattr(job["target"], "_name", type(job["target"]).__name__) for job in parallel_jobs]
            logger.info(
                f"GPU preflight is launching {len(parallel_jobs)} dependency-safe target(s) "
                f"in parallel with one full GPU each: {names}"
            )
            try:
                parallel_results = self._parallel_runner(parallel_jobs, rows)
            except Exception as error:
                raise RuntimeError(
                    "Parallel GPU preflight failed. The formal Ray experiment was not started."
                ) from error

            for job in parallel_jobs:
                index = job["op_index"]
                try:
                    result = parallel_results[index]
                    dependencies = [getattr(op, "_name", type(op).__name__) for op in job["dependencies"]]
                    record = self._record_from_metrics(
                        index,
                        ops[index],
                        result.get("metrics") or {},
                        int(result.get("sample_count", _normalized_batch_size(ops[index]))),
                        probe_mode="parallel",
                        dependencies=dependencies,
                        profile=result.get("profile"),
                    )
                    timing_seconds = result.get("timing_seconds")
                    if isinstance(timing_seconds, Mapping):
                        record["timing_seconds"] = dict(timing_seconds)
                except Exception as error:
                    name = getattr(ops[index], "_name", type(ops[index]).__name__)
                    raise RuntimeError(
                        f"GPU preflight failed while measuring Op[{name}] at recipe index {index}. "
                        "The formal Ray experiment was not started."
                    ) from error
                _validate_measured_sample(ops[index], result.get("sample_count"), result.get("output_count"))
                self._accept_record(ops[index], record)
                new_records[index] = record

        serial_pending = {index: op for index, op in pending.items() if index not in parallel_indices}
        if serial_pending:
            serial_rows = rows
            last_serial_target = max(serial_pending)
            for index, op in enumerate(ops[: last_serial_target + 1]):
                is_target = index in serial_pending
                batch_size = _normalized_batch_size(op)
                # A measured batch may truncate or pad the representative rows.
                # Neither operation describes this stage's actual row lineage:
                # later targets must see all surviving original rows, without
                # duplicates introduced solely to fill a measurement batch.
                replay_rows = (
                    deepcopy(serial_rows)
                    if is_target and index < last_serial_target and len(serial_rows) != batch_size
                    else None
                )
                stage_rows = (
                    [deepcopy(row) for row in fill_to_batch(serial_rows, batch_size)] if is_target else serial_rows
                )
                if is_target and self.oom_policy == "adaptive":
                    stage_rows = deepcopy(fill_to_batch(serial_rows, max(batch_size, len(serial_rows))))
                    replay_rows = deepcopy(serial_rows) if len(serial_rows) < batch_size else None
                try:
                    result = (
                        self._run_target_with_backoff(op, stage_rows)
                        if is_target
                        else self._stage_runner(op, stage_rows, False)
                    )
                except Exception as error:
                    name = getattr(op, "_name", type(op).__name__)
                    raise RuntimeError(
                        f"GPU preflight failed while replaying Op[{name}] at recipe index {index}. "
                        "The formal Ray experiment was not started."
                    ) from error
                serial_rows = list(result["rows"])

                if is_target:
                    _validate_measured_sample(op, len(stage_rows), len(serial_rows))
                    record = self._record_from_metrics(
                        index,
                        op,
                        result.get("metrics") or {},
                        len(stage_rows),
                        probe_mode="ordered",
                        dependencies=[getattr(item, "_name", type(item).__name__) for item in ops[:index]],
                        profile=result.get("profile"),
                    )
                    if "probe_batch_size" in result:
                        record["requested_batch_size"] = batch_size
                        record["batch_size"] = result["probe_batch_size"]
                        record["probe_attempts"] = result["probe_attempts"]
                        record["batch_limited_by_probe"] = result["probe_batch_size"] < batch_size
                    self._accept_record(op, record)
                    new_records[index] = record

                if replay_rows is not None:
                    # Keep replay outside the measured call so its additional
                    # batches do not change the target's batch-size profile.
                    # Re-run the complete input (not just a tail): filters and
                    # batch-sensitive operators must retain recipe semantics.
                    name = getattr(op, "_name", type(op).__name__)
                    logger.info(
                        f"GPU preflight replaying all {len(replay_rows)} representative row(s) "
                        f"through Op[{name}] for downstream targets, outside its measured batch."
                    )
                    try:
                        serial_rows = list(self._stage_runner(op, replay_rows, False)["rows"])
                    except Exception as error:
                        raise RuntimeError(
                            f"GPU preflight failed while replaying representative rows through "
                            f"Op[{name}] at recipe index {index}. The formal Ray experiment was not started."
                        ) from error

        merged = {**reusable, **new_records}
        self._save_report([merged[index] for index in sorted(merged)])
        return [merged[index] for index in sorted(merged)]

    def _run_target_with_backoff(self, op, rows):
        from data_juicer.core.elasticjuicer.oom import is_oom_error
        from data_juicer.core.elasticjuicer.ray_adaptive_mapper import (
            adaptive_batching_enabled,
        )

        eligible = (
            self.oom_policy == "adaptive"
            and adaptive_batching_enabled(op, True)
            and not getattr(op, "skip_op_error", False)
        )
        if not eligible:
            return self._stage_runner(op, rows, True)
        requested = _normalized_batch_size(op)
        size, attempts = requested, []
        while True:
            attempts.append(size)
            trial = copy(op)
            trial.batch_size = size
            trial._init_kwargs = deepcopy(getattr(op, "_init_kwargs", {}))
            trial._init_kwargs.update(batch_size=size, skip_op_error=False)
            try:
                # Re-measure the same complete window at the smaller physical
                # batch size. Failed mutations cannot enter the next attempt.
                result = self._stage_runner(trial, deepcopy(rows), True)
                if len(result["rows"]) != len(rows):
                    raise RuntimeError("Adaptive GPU probe requires row-preserving results")
                result["probe_batch_size"] = size
                result["probe_attempts"] = attempts
                if isinstance(result.get("profile"), Mapping):
                    result["profile"] = dict(result["profile"])
                    seconds = result["profile"].get("steady_batch_seconds")
                    if seconds is not None:
                        result["profile"]["steady_batch_seconds"] = seconds / math.ceil(len(rows) / size)
                return result
            except Exception as error:
                cause = getattr(error, "cause", None)
                oom = is_oom_error(error) or (isinstance(cause, BaseException) and is_oom_error(cause))
                if not oom or size == 1 or len(attempts) >= 16:
                    raise
                import traceback

                traceback.clear_frames(error.__traceback__)
                size = max(1, size // 2)
                logger.warning(f"GPU preflight Op[{op._name}] OOM; retrying unchanged sample with batch_size={size}")

    def _collect_probe_rows(self, dataset, sample_count: int) -> Tuple[List[Dict], str]:
        """Collect the preflight sample under the configured sampling policy.

        The head of a dataset is not representative when rows arrive sorted by
        length, resolution or source, which biases both the measured peak memory
        and the measured throughput.  A shuffle or an offset lets the sample come
        from elsewhere; both degrade back to the head so preflight never fails
        over a sampling preference.  The source that actually produced the sample
        is remembered, because a degraded policy would otherwise leave the report
        describing a sample it does not contain.
        """
        if self.sample_shuffle:
            rows = self._shuffled_rows(dataset, sample_count)
            if rows:
                if self.sample_offset > 0:
                    logger.warning(
                        f"GPU preflight ignores gpu_probe_sample_offset={self.sample_offset} "
                        "because gpu_probe_sample_shuffle already moved the sample off the "
                        "dataset head. Drop one of the two options to make the sample explicit."
                    )
                self._sample_source = f"randomized blocks (seed={self.sample_seed})"
                return rows, self._sample_source
        if self.sample_offset > 0:
            rows = self._offset_rows(dataset, sample_count)
            if rows:
                self._sample_source = f"row offset {self.sample_offset}"
                return rows, self._sample_source
            logger.warning(
                f"GPU preflight found no sample at row offset {self.sample_offset}; "
                "the dataset is likely smaller than the offset. Sampling the head instead."
            )
        self._sample_source = "the dataset head"
        return list(dataset.get(sample_count)), self._sample_source

    def _shuffled_rows(self, dataset, sample_count: int) -> List[Dict]:
        """Read the sample from a randomly chosen block instead of the first one.

        Only block references are reordered.  A full ``random_shuffle`` would
        move the whole dataset before the job even starts, so this trades exact
        row-level randomness for a preflight cost that stays proportional to the
        sample: rows within the sample remain neighbours, but a globally ordered
        dataset no longer decides the measurement.

        Returning no rows hands the decision back to the offset and head paths,
        which is also the honest answer when there is only one block to reorder.
        """
        data = getattr(dataset, "data", None)
        randomize = getattr(data, "randomize_block_order", None)
        if not callable(randomize):
            logger.warning(
                f"GPU preflight cannot randomize blocks of {type(dataset).__name__}; sampling the head instead."
            )
            return []
        if self._block_count(data) == 1:
            logger.warning(
                "GPU preflight cannot move the sample of a single-block dataset by reordering "
                "block references; honoring gpu_probe_sample_offset or sampling the head instead."
            )
            return []
        try:
            return list(randomize(seed=self.sample_seed).take(sample_count))
        except Exception as error:
            logger.warning(f"GPU preflight could not shuffle the probe sample ({error}); sampling the head instead.")
            return []

    def _offset_rows(self, dataset, sample_count: int) -> List[Dict]:
        """Skip rows without pulling the skipped prefix onto the driver."""
        iter_rows = getattr(getattr(dataset, "data", None), "iter_rows", None)
        if callable(iter_rows):
            try:
                window = islice(iter_rows(), self.sample_offset, self.sample_offset + sample_count)
                return [dict(row) for row in window]
            except Exception as error:
                logger.warning(
                    f"GPU preflight could not stream to row offset {self.sample_offset} ({error}); "
                    "sampling the head instead."
                )
                return []
        # Datasets without row streaming can only be read from the front, so the
        # skipped prefix reaches the driver and the offset must stay modest.
        rows = list(dataset.get(self.sample_offset + sample_count))
        return rows[self.sample_offset :]

    @staticmethod
    def _block_count(data) -> Optional[int]:
        """Best-effort block count, or ``None`` when Ray will not say cheaply.

        ``num_blocks()`` is only answerable for a materialized dataset, and the
        plan accessor is private, so an unknown count has to stay unknown rather
        than force a materialization the sample does not need.
        """
        for reader in (
            getattr(data, "num_blocks", None),
            getattr(getattr(data, "_plan", None), "initial_num_blocks", None),
        ):
            if not callable(reader):
                continue
            try:
                count = reader()
            except Exception:
                continue
            if isinstance(count, int) and count > 0:
                return count
        return None

    def _sample_policy(self) -> Dict[str, Any]:
        """Describe the sampling policy that produced the cached measurements."""
        return {
            "offset": self.sample_offset,
            "shuffle": self.sample_shuffle,
            "seed": self.sample_seed,
        }

    def _sample_is_reproducible(self) -> bool:
        """Whether the policy draws the same sample on every run.

        A seedless shuffle does not, and the policy alone cannot tell two such
        runs apart, so reusing its report would silently plan the job from rows
        this run never measured.
        """
        return not (self.sample_shuffle and self.sample_seed is None)

    def _record_from_metrics(
        self,
        index: int,
        op,
        metrics: Mapping[str, Any],
        sample_count: int,
        *,
        probe_mode: str,
        dependencies: Sequence[str],
        profile: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        measured_plan = calculate_resource_plan(
            float(metrics.get("measured_memory_mb", 0)),
            float(metrics.get("total_mb", 0)),
            self.max_gpu_workers_per_device,
        )
        configured_memory = _positive_number(getattr(op, "memory", None))
        configured_num_gpus = _positive_number(getattr(op, "num_gpus", None))
        plan = {
            **measured_plan,
            "memory": configured_memory or measured_plan["memory"],
            "num_gpus": scheduling_num_gpus(
                getattr(op, "_name", type(op).__name__),
                configured_num_gpus or measured_plan["num_gpus"],
                float(measured_plan["memory_fraction"]),
            ),
        }
        record = {
            "op_index": index,
            "stage_id": getattr(op, "_elastic_juicer_stage_identity", None),
            "op_name": getattr(op, "_name", type(op).__name__),
            "op_class": f"{type(op).__module__}.{type(op).__qualname__}",
            "config_hash": _config_hash(op),
            "cache_context": getattr(self, "_cache_contexts", {}).get(index),
            "batch_size": _normalized_batch_size(op),
            "sample_count": sample_count,
            "probe_mode": probe_mode,
            "replayed_dependencies": list(dependencies),
            "resource_mode": ("auto" if configured_memory is None and configured_num_gpus is None else "configured"),
            "gpu_name": metrics.get("gpu_name", "unknown"),
            "gpu_total_mb": float(metrics["total_mb"]),
            "baseline_used_mb": float(metrics.get("baseline_used_mb", 0)),
            "peak_used_mb": float(metrics.get("peak_used_mb", 0)),
            "torch_peak_reserved_mb": float(metrics.get("torch_peak_reserved_mb", 0)),
            "measured_memory_mb": float(metrics["measured_memory_mb"]),
            "memory_measurement_mode": metrics.get(
                "memory_measurement_mode",
                "legacy",
            ),
            **plan,
        }
        if isinstance(profile, Mapping):
            record["profile"] = {
                "construction": float(profile.get("construction", profile.get("initialization", 0)) or 0),
                "initialization": float(profile.get("initialization", 0) or 0),
                "warmup": float(profile.get("warmup", 0) or 0),
                "steady_total": float(profile.get("steady_total", 0) or 0),
                "steady_batch_seconds": float(profile.get("steady_batch_seconds", 0) or 0),
                "steady_rows_per_second": float(profile.get("steady_rows_per_second", 0) or 0),
                "output_ratio": float(profile.get("output_ratio", 1) or 0),
                "warmup_batches": int(profile.get("warmup_batches", self.warmup_batches)),
                "steady_batches": int(profile.get("steady_batches", self.steady_batches)),
            }
        return record

    def _accept_record(self, op, record: Dict[str, Any]) -> None:
        self._apply_record(op, record)
        logger.info(
            f"GPU preflight resolved Op[{record['op_name']}] via {record['probe_mode']} probe: "
            f"peak={record['measured_memory_mb']:.0f} MiB, "
            f"planned={record['planned_memory_mb']} MiB, "
            f"memory_fraction={record['memory_fraction']:.2f}, "
            f"scheduling_num_gpus={record['num_gpus']:.2f}, "
            f"steady_throughput={float(record.get('profile', {}).get('steady_rows_per_second', 0)):.2f} rows/s"
        )

    @staticmethod
    def _job_num_cpus(job: Mapping[str, Any]) -> float:
        members = [*job["dependencies"], job["target"]]
        return max((_positive_number(getattr(op, "num_cpus", None)) or 1 for op in members), default=1)

    def _parallel_probe_limit(self, jobs: Sequence[Mapping[str, Any]]) -> int:
        resources = ray.cluster_resources()
        gpu_slots = int(math.floor(float(resources.get("GPU", 0) or 0)))
        if gpu_slots < 1:
            raise RuntimeError("GPU preflight found no GPU resources in the Ray cluster.")
        max_job_cpus = max((self._job_num_cpus(job) for job in jobs), default=1)
        cpu_slots = int(math.floor(float(resources.get("CPU", 0) or 0) / max_job_cpus))
        if cpu_slots < 1:
            raise RuntimeError(f"GPU preflight has no CPU slot for a probe requiring {max_job_cpus:g} CPU(s).")
        limit = min(len(jobs), gpu_slots, cpu_slots)
        configured_limit = (
            self.max_concurrent_probes
            if self.max_concurrent_probes is not None
            else _DEFAULT_AUTO_MAX_CONCURRENT_PROBES
        )
        limit = min(limit, configured_limit)
        return max(1, limit)

    def _run_parallel_jobs_with_ray(
        self,
        jobs: Sequence[Mapping[str, Any]],
        rows: List[Dict],
    ) -> Dict[int, Dict[str, Any]]:
        """Run dependency-safe target probes with bounded Ray concurrency."""
        remote_probe = ray.remote(max_calls=1)(_run_parallel_probe_job)
        limit = self._parallel_probe_limit(jobs)
        logger.info(
            f"GPU preflight parallel concurrency={limit} "
            f"(targets={len(jobs)}, cluster_gpus={ray.cluster_resources().get('GPU', 0)})"
        )

        queue = list(jobs)
        running: Dict[Any, Dict[str, Any]] = {}
        results: Dict[int, Dict[str, Any]] = {}

        def submit(job):
            target = job["target"]
            wire_job = {
                "op_index": job["op_index"],
                "target": _op_spec(target),
                "dependencies": [_op_spec(op) for op in job["dependencies"]],
                "warmup_batches": self.warmup_batches,
                "steady_batches": self.steady_batches,
            }
            options = {"num_cpus": self._job_num_cpus(job), "num_gpus": 1}
            runtime_env = getattr(target, "runtime_env", None)
            if runtime_env is not None:
                options["runtime_env"] = runtime_env
            future = remote_probe.options(**options).remote(wire_job, rows)
            running[future] = {"job": job, "submitted_at": time.monotonic()}
            logger.info(
                "GPU preflight submitted Op[{}] at recipe index {} "
                "(running={}, queued={}).".format(
                    getattr(target, "_name", type(target).__name__),
                    job["op_index"],
                    len(running),
                    len(queue),
                )
            )

        while queue and len(running) < limit:
            submit(queue.pop(0))

        try:
            last_progress_log = time.monotonic()
            while running:
                wait_seconds = _PROGRESS_INTERVAL_SECONDS
                if self.probe_timeout_seconds is not None:
                    wait_seconds = min(wait_seconds, self.probe_timeout_seconds)
                ready, _ = ray.wait(list(running), num_returns=1, timeout=wait_seconds)
                now = time.monotonic()

                if ready:
                    # Drain futures that became ready together. Otherwise a
                    # completed task could be mistaken for an overdue running
                    # task when several probes finish near the timeout.
                    remaining = [future for future in running if future not in ready]
                    if remaining:
                        additionally_ready, _ = ray.wait(
                            remaining,
                            num_returns=len(remaining),
                            timeout=0,
                        )
                        ready.extend(additionally_ready)

                    for future in ready:
                        state = running.pop(future)
                        job = state["job"]
                        target = job["target"]
                        target_name = getattr(target, "_name", type(target).__name__)
                        result = ray.get(future)
                        elapsed = now - state["submitted_at"]
                        results[int(job["op_index"])] = result
                        logger.info(
                            f"GPU preflight received completed Op[{target_name}] at recipe index "
                            f"{job['op_index']} after {elapsed:.2f}s "
                            f"(completed={len(results)}/{len(jobs)}, running={len(running)}, queued={len(queue)})."
                        )
                        if queue:
                            submit(queue.pop(0))
                    last_progress_log = now

                if self.probe_timeout_seconds is not None:
                    overdue = [
                        state for state in running.values() if now - state["submitted_at"] >= self.probe_timeout_seconds
                    ]
                    if overdue:
                        state = max(overdue, key=lambda item: now - item["submitted_at"])
                        job = state["job"]
                        target = job["target"]
                        target_name = getattr(target, "_name", type(target).__name__)
                        elapsed = now - state["submitted_at"]
                        raise TimeoutError(
                            f"GPU preflight Op[{target_name}] at recipe index {job['op_index']} "
                            f"exceeded its {self.probe_timeout_seconds:g}s timeout "
                            f"(elapsed={elapsed:.1f}s)."
                        )

                if now - last_progress_log >= _PROGRESS_INTERVAL_SECONDS:
                    active = [
                        "{}:{:.0f}s".format(
                            getattr(state["job"]["target"], "_name", type(state["job"]["target"]).__name__),
                            now - state["submitted_at"],
                        )
                        for state in running.values()
                    ]
                    logger.info(
                        f"GPU preflight progress: completed={len(results)}/{len(jobs)}, "
                        f"running={active}, queued={len(queue)}."
                    )
                    last_progress_log = now
        except Exception:
            for future in running:
                try:
                    ray.cancel(future, force=True)
                except Exception:
                    pass
            raise
        return results

    def _run_stage_with_ray(self, op, rows: List[Dict], measure_memory: bool) -> Dict[str, Any]:
        num_cpus = _positive_number(getattr(op, "num_cpus", None)) or 1
        if measure_memory:
            num_gpus = 1
        elif getattr(op, "accelerator", None) == "cuda":
            # Earlier configured CUDA stages must run in recipe order. Reserve
            # a full card when only a memory hint exists.
            num_gpus = _positive_number(getattr(op, "num_gpus", None)) or 1
        else:
            num_gpus = 0

        remote_stage = ray.remote(max_calls=1)(_run_probe_stage)
        options = {"num_cpus": num_cpus, "num_gpus": num_gpus}
        runtime_env = getattr(op, "runtime_env", None)
        if runtime_env is not None:
            options["runtime_env"] = runtime_env
        future = remote_stage.options(**options).remote(
            type(op),
            getattr(op, "_init_args", ()),
            getattr(op, "_init_kwargs", {}),
            rows,
            measure_memory,
            self.warmup_batches if measure_memory else 0,
            self.steady_batches if measure_memory else 1,
            getattr(op, "_name", None) or type(op).__name__,
        )
        return self._get_probe_result(future, getattr(op, "_name", None) or type(op).__name__)

    def _get_probe_result(self, future, label):
        """Bound queueing and execution, including ordered replay and cache checks."""
        started = time.monotonic()
        try:
            while True:
                elapsed = time.monotonic() - started
                remaining = None if self.probe_timeout_seconds is None else self.probe_timeout_seconds - elapsed
                if remaining is not None and remaining <= 0:
                    raise TimeoutError(
                        f"GPU preflight {label!r} exceeded its {self.probe_timeout_seconds:g}s timeout "
                        "including resource wait. Check available resources and model loading, or adjust "
                        "partition.gpu_probe_timeout_seconds."
                    )
                try:
                    return ray.get(future, timeout=30 if remaining is None else min(30, remaining))
                except ray.exceptions.GetTimeoutError:
                    logger.info(f"GPU preflight {label!r} still waiting after {time.monotonic() - started:.1f}s")
        except BaseException:
            # This is a disposable max_calls=1 task owned by this probe only.
            try:
                ray.cancel(future, force=True)
            except Exception:
                pass
            raise

    def _read_hardware_with_ray(self) -> Dict[str, Any]:
        remote_reader = ray.remote(max_calls=1)(_read_gpu_hardware)
        return self._get_probe_result(
            remote_reader.options(num_cpus=0, num_gpus=1).remote(), "cache hardware verification"
        )

    @staticmethod
    def _valid_cached_record(record):
        try:
            for name in ("memory", "num_gpus", "gpu_total_mb", "measured_memory_mb", "memory_fraction"):
                value = float(record[name])
                if not math.isfinite(value) or value <= 0:
                    return False
            resident = record.get("resident_profile")
            if resident is not None or record.get("batch_limited_by_probe"):
                if (
                    type(record.get("batch_size")) is not int
                    or type(record.get("requested_batch_size")) is not int
                    or not 1 <= record["batch_size"] <= record["requested_batch_size"]
                ):
                    return False
            if resident is not None:
                if not 0 < float(resident["input_share"]) <= 1:
                    return False
                if any(
                    not math.isfinite(float(resident[k])) or float(resident[k]) < 0
                    for k in ("cold", "release", "reload")
                ):
                    return False
                rate = float(record["profile"]["steady_rows_per_second"])
                if rate <= 0 or not any(
                    t["status"] == "eligible"
                    and t["batch"] == record["batch_size"]
                    and float(t["rows_per_second"]) == rate
                    for t in resident["trials"]
                ):
                    return False
            for value in (record.get("profile") or {}).values():
                if not math.isfinite(float(value)) or float(value) < 0:
                    return False
            return True
        except (KeyError, TypeError, ValueError, AttributeError):
            return False

    def _select_reusable_records(self, candidates, records) -> Dict[int, Dict[str, Any]]:
        if not records:
            return {}
        by_index = {record.get("op_index"): record for record in records}
        matches = {
            index: by_index[index]
            for index, op in candidates.items()
            if index in by_index
            and by_index[index].get("op_name") == getattr(op, "_name", type(op).__name__)
            and by_index[index].get("op_class") == f"{type(op).__module__}.{type(op).__qualname__}"
            and by_index[index].get("config_hash") == _config_hash(op)
            and (
                not self.strict_cache
                or (
                    isinstance(by_index[index].get("cache_context"), str)
                    and by_index[index]["cache_context"] == self._cache_contexts.get(index)
                )
            )
            and self._valid_cached_record(by_index[index])
        }
        if not matches:
            return {}

        try:
            hardware = self._hardware_reader()
            total_mb = float(hardware["total_mb"])
            if not math.isfinite(total_mb) or total_mb <= 0:
                raise ValueError("invalid device memory capacity")
        except Exception as error:
            logger.warning(f"Could not validate cached GPU preflight hardware; re-probing: {error}")
            return {}

        return {
            index: record
            for index, record in matches.items()
            if record.get("gpu_name") == hardware.get("gpu_name")
            and abs(float(record.get("gpu_total_mb", 0)) - float(hardware.get("total_mb", 0))) <= 16
        }

    @staticmethod
    def _apply_record(op, record: Mapping[str, Any]) -> None:
        if record.get("resident_profile") or record.get("probe_mode") == "resident_admission":
            op._ej_runtime_memory_limit = None
        if record.get("resident_profile"):
            op._ej_resident_profile = record["resident_profile"]
            op.batch_size = int(record["batch_size"])
            op._init_kwargs["batch_size"] = op.batch_size
        if record.get("batch_limited_by_probe"):
            op.batch_size = int(record["batch_size"])
            logger.warning(
                f"Op[{record['op_name']}] runtime batch cap reduced from "
                f"{record['requested_batch_size']} to measured-safe {op.batch_size}; "
                "larger batches require a new probe"
            )
        op.memory = float(record["memory"])
        op._gpu_memory_fraction = float(record.get("memory_fraction", record["num_gpus"]))
        # A cached record carries the num_gpus it was saved with, and an explicit
        # num_gpus below the measured memory share would let Ray pack more actors
        # onto a GPU than the plan sized for. Reconciling here keeps a reused
        # report equivalent to a fresh measurement, which `_record_from_metrics`
        # has already reconciled.
        op.num_gpus = scheduling_num_gpus(
            getattr(op, "_name", type(op).__name__),
            float(record["num_gpus"]),
            op._gpu_memory_fraction,
        )
        op._planned_gpu_memory_mb = int(record.get("planned_memory_mb", 0))
        op._gpu_total_mb = float(record.get("gpu_total_mb", 0))
        profile = record.get("profile") or {}
        op._gpu_init_seconds = float(profile.get("initialization", 0) or 0)
        op._gpu_warmup_seconds = float(profile.get("warmup", 0) or 0)
        op._gpu_steady_batch_seconds = float(profile.get("steady_batch_seconds", 0) or 0)
        op._gpu_rows_per_second = float(profile.get("steady_rows_per_second", 0) or 0)
        op._gpu_output_ratio = float(profile.get("output_ratio", 1) or 0)
        init_kwargs = getattr(op, "_init_kwargs", None)
        if isinstance(init_kwargs, dict):
            init_kwargs.update(memory=op.memory, num_gpus=op.num_gpus)
            if record.get("batch_limited_by_probe"):
                init_kwargs["batch_size"] = op.batch_size

        op_cfg = getattr(op, "_op_cfg", None)
        if isinstance(op_cfg, Mapping) and len(op_cfg) == 1:
            args = next(iter(op_cfg.values()))
            try:
                args["memory"] = op.memory
                args["num_gpus"] = op.num_gpus
                if record.get("batch_limited_by_probe"):
                    args["batch_size"] = op.batch_size
            except TypeError:
                setattr(args, "memory", op.memory)
                setattr(args, "num_gpus", op.num_gpus)
                if record.get("batch_limited_by_probe"):
                    setattr(args, "batch_size", op.batch_size)

    def _load_report(self, path=None) -> List[Dict[str, Any]]:
        path = path or self.report_path
        if not os.path.exists(path):
            return []
        if not self._sample_is_reproducible():
            logger.info(
                "Ignoring the cached GPU preflight report because gpu_probe_sample_shuffle is "
                "enabled without gpu_probe_sample_seed: every run samples different rows, so the "
                "cached numbers do not describe the sample this run would measure. Set "
                "gpu_probe_sample_seed to make the sample, and therefore the cache, reusable."
            )
            return []
        try:
            with open(path, "r", encoding="utf-8") as stream:
                report = json.load(stream)
            if (
                report.get("version") != _REPORT_VERSION
                or report.get("strict_cache") is not self.strict_cache
                or report.get("resident_tuning") != self.resident_tuning
                or report.get("memory_headroom") != _MEMORY_HEADROOM
                or report.get("max_gpu_workers_per_device") != self.max_gpu_workers_per_device
                or report.get("profile_configured_ops", True) != self.profile_configured_ops
                or report.get("oom_policy", "fail") != self.oom_policy
                or report.get("warmup_batches") != self.warmup_batches
                or report.get("steady_batches") != self.steady_batches
                # Measurements taken from a different part of the dataset are not
                # comparable, so a changed sampling policy has to re-probe.
                or report.get("sample_policy") != self._sample_policy()
            ):
                return []
            return [
                record
                for record in report.get("operators", [])
                if isinstance(record, dict) and type(record.get("op_index")) is int
            ]
        except Exception as error:
            logger.warning(f"Ignoring invalid GPU preflight report {path}: {error}")
            return []

    def _save_report(self, records: List[Dict[str, Any]]) -> None:
        os.makedirs(self.work_dir, exist_ok=True)
        report = {
            "version": _REPORT_VERSION,
            "observability_version": _OBSERVABILITY_VERSION,
            "strict_cache": self.strict_cache,
            "resident_tuning": self.resident_tuning,
            "profile_configured_ops": self.profile_configured_ops,
            "oom_policy": self.oom_policy,
            "memory_headroom": _MEMORY_HEADROOM,
            "max_gpu_workers_per_device": self.max_gpu_workers_per_device,
            "warmup_batches": self.warmup_batches,
            "steady_batches": self.steady_batches,
            "sample_policy": self._sample_policy(),
            # The policy above is what was requested and gates cache reuse; this
            # is where the sample came from once fallbacks were applied.
            "sample_source": self._sample_source,
            "operators": records,
        }
        paths = [self.report_path]
        if self.shared_report:
            paths.append(self.shared_report)
        for path in paths:
            try:
                directory = os.path.dirname(path)
                os.makedirs(directory, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=directory, prefix=f".{_REPORT_NAME}.", delete=False
                ) as stream:
                    json.dump(report, stream, ensure_ascii=False, indent=2, sort_keys=True)
                os.replace(stream.name, path)
            except OSError as error:
                if path == self.report_path:
                    raise
                logger.warning(f"Could not publish reusable resident profile at {path}: {error}")
        logger.info(f"Saved GPU preflight results to {self.report_path}")
