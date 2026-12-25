"""Choose a feasible fixed resident pool using sampled work per source row."""

import math
from collections.abc import Mapping
from dataclasses import replace

from .compute_flow import ComputeFlowError

_RAY_GPU_SCALE = 10_000


def is_positive_finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value > 0


def ray_gpu_units(gpus):
    """Convert a GPU quantity into Ray's 1e-4 fixed-point resource units."""
    if not isinstance(gpus, (int, float)) or isinstance(gpus, bool) or not math.isfinite(gpus) or gpus <= 0:
        return 0
    return math.floor(gpus * _RAY_GPU_SCALE + 1e-6)


def ray_gpu_slots(free_gpus, actors_per_gpu):
    """Return resident worker slots fitting in free_gpus under Ray's 1e-4 fixed-point rounding."""
    if (
        not isinstance(free_gpus, (int, float))
        or isinstance(free_gpus, bool)
        or not math.isfinite(free_gpus)
        or free_gpus <= 0
    ):
        return 0
    per_worker_units = _RAY_GPU_SCALE // actors_per_gpu
    if per_worker_units <= 0:
        return math.floor(free_gpus * actors_per_gpu)
    return ray_gpu_units(free_gpus) // per_worker_units


def _stage_demand(op):
    profile = getattr(op, "_ej_resident_profile", None)
    if not isinstance(profile, Mapping):
        return 1
    share = profile.get("input_share")
    rps = getattr(op, "_gpu_rows_per_second", None)
    if not (is_positive_finite(share) and is_positive_finite(rps)):
        return 1
    demand = share / rps
    return demand if math.isfinite(demand) and demand > 0 else 1


def performance_probe_reason(options, source_rows):
    if options.probe_policy != "auto":
        return options.probe_policy
    if source_rows is None:
        return "unknown_size"
    return "below_min_rows" if source_rows < options.probe_min_rows else "at_or_above_min_rows"


def resolve_pool(options, ops, nodes, cpu_reserve, source_rows=None, free=None):
    nodes = [node["Resources"] for node in nodes if node["Alive"] and node["Resources"].get("GPU", 0) >= 1]
    if len(nodes) != 1:
        raise ComputeFlowError("auto_plan requires a single GPU node")
    node = nodes[0]
    density = options.actors_per_gpu
    cpus = max(float(op.num_cpus or 1) for op in ops)
    available = min(int(node["GPU"]) * density, math.floor((node.get("CPU", 0) - cpu_reserve) / cpus))
    if free is not None:
        available = min(
            available,
            ray_gpu_slots(free.get("GPU", 0), density),
            math.floor((free.get("CPU", 0) - cpu_reserve) / cpus),
        )
    if options.max_gpus is not None:
        available = min(available, options.max_gpus * density)
    workers = options.workers
    if workers == "auto":
        workers = sum(options.stage_slots) if options.stage_slots else available
        if source_rows is not None and not options.stage_slots:
            minimum = len(ops) if options.mode == "static" else 1
            workers = min(workers, max(minimum, source_rows))
    if workers < 1 or workers > available:
        raise ComputeFlowError(f"Resident worker budget {workers} does not fit available capacity {available}")
    if options.mode == "static" and workers < len(ops):
        raise ComputeFlowError("Static allocation requires one available worker per stage")
    # With no performance sample, start from equal weights. The live queues and
    # observed service times will update allocations after inputs become ready.
    demand = [_stage_demand(op) for op in ops]
    if options.stage_slots:
        slots = options.stage_slots
    else:
        # Per-source demand / slots is the inverse of source-equivalent throughput (#1054).
        slots = [0] * len(ops)
        # No downstream task can become ready until the root processes its first input.
        slots[0] = 1
        for i in sorted(range(1, len(ops)), key=demand.__getitem__, reverse=True)[: workers - 1]:
            slots[i] = 1
        for _ in range(workers - sum(slots)):
            i = max(range(len(ops)), key=lambda s: demand[s] / slots[s])
            slots[i] += 1
    if len(slots) != len(ops) or sum(slots) != workers:
        raise ComputeFlowError("stage_slots must cover the execution interval and sum to its worker count")
    inflight = max(2, workers * 2) if options.max_inflight_batches == "auto" else options.max_inflight_batches
    transport = options.batch_size
    in_band = any(getattr(op, "_ej_runtime_batch_ceiling", 1) > 1 for op in ops)
    if transport == "auto" and (workers < len(ops) or in_band) and source_rows:
        # A single-row transport forces a scarce worker to reload models for tiny
        # groups even when microbatch one is the safest on-device batch. Keep
        # several independently schedulable groups per worker and slice locally.
        groups_per_worker = len(ops) if workers < len(ops) else 2
        rows_per_group = math.ceil(source_rows / (workers * groups_per_worker))
        largest_microbatch = max((getattr(op, "batch_size", 1) or 1) for op in ops)
        transport = max(largest_microbatch, min(32, rows_per_group))
    return replace(
        options, workers=workers, stage_slots=tuple(slots), max_inflight_batches=inflight, batch_size=transport
    )
