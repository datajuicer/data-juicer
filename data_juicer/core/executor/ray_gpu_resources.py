"""Ray GPU probe settings and admission checks shared by both executors."""

import math
from typing import Any, Dict, List

from data_juicer.utils.config_utils import ConfigAccessor

_DEFAULT_MAX_GPU_WORKERS_PER_DEVICE = 5
_DEFAULT_GPU_PROBE_WARMUP_BATCHES = 1
_DEFAULT_GPU_PROBE_STEADY_BATCHES = 3
_DEFAULT_GPU_PROBE_SAMPLE_SEED = 42
_COMPUTE_FLOW_PROBE_TIMEOUT_SECONDS = 600


class _IntervalResourceError(RuntimeError):
    """Ordinary Ray actor minimums exceed the available resources."""


def validate_gpu_probe_oom_policy(cfg, settings, options):
    """Resolve the OOM policy for an active probe without initializing Ray or a probe."""
    oom_policy = ConfigAccessor.get(settings, "gpu_probe_oom_policy", "fail")
    if (
        oom_policy == "adaptive"
        and not options.auto_plan
        and not ConfigAccessor.get(cfg, "elastic_juicer_adaptive_batching", False)
    ):
        raise ValueError("Adaptive preflight requires elastic_juicer_adaptive_batching=true")
    return oom_policy


def make_gpu_probe(cfg, work_dir, settings, options, *, fresh_probe=False):
    """Use the same probe policy for a Ray job or one partitioned interval."""
    from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe

    def get(name, default=None):
        return ConfigAccessor.get(settings, name, default)

    concurrency = get("max_concurrent_gpu_probes")
    if concurrency == "auto":
        concurrency = None
    timeout = get("gpu_probe_timeout_seconds")
    if timeout is None and (fresh_probe or options.auto_plan):
        timeout = _COMPUTE_FLOW_PROBE_TIMEOUT_SECONDS
    oom_policy = validate_gpu_probe_oom_policy(cfg, settings, options)
    tuning = None
    if options.auto_plan:
        tuning = dict(
            probe_rows=options.probe_rows,
            actors_per_gpu=options.actors_per_gpu,
            memory_fraction_limit=options.memory_fraction_limit,
        )
    return GPUMemoryProbe(
        work_dir=work_dir,
        resident_tuning=tuning,
        profile_cache_dir=options.profile_cache_dir,
        oom_policy=oom_policy,
        profile_configured_ops=options.auto_plan or get("gpu_probe_profile_configured_ops", True),
        max_gpu_workers_per_device=get("max_gpu_workers_per_device", _DEFAULT_MAX_GPU_WORKERS_PER_DEVICE),
        max_concurrent_probes=concurrency,
        probe_timeout_seconds=timeout,
        reuse_report=not fresh_probe and (not options.auto_plan or options.reuse_profile),
        warmup_batches=get("gpu_probe_warmup_batches", _DEFAULT_GPU_PROBE_WARMUP_BATCHES),
        steady_batches=get("gpu_probe_steady_batches", _DEFAULT_GPU_PROBE_STEADY_BATCHES),
        sample_offset=get("gpu_probe_sample_offset", 0),
        sample_shuffle=get("gpu_probe_sample_shuffle", False),
        sample_seed=get("gpu_probe_sample_seed", _DEFAULT_GPU_PROBE_SAMPLE_SEED),
    )


def validate_ray_fallback(ops, settings):
    """Reject an ordinary fallback with unschedulable minimum actor pools."""
    from data_juicer.utils.ray_cluster_utils import detect_cluster_topology

    specs, counts, cpus = [], [], 0.0
    for op in ops:
        if not op.use_ray_actor():
            continue
        count = op.num_proc[0] if isinstance(op.num_proc, (tuple, list)) else op.num_proc
        minimum = max(1, int(count or 1))
        cpus += minimum * float(op.num_cpus or 1)
        if getattr(op, "accelerator", None) != "cuda":
            continue
        counts.append(minimum)
        gpu_fraction = float(op.num_gpus or 1)
        specs.append(
            {
                "num_gpus": gpu_fraction,
                "memory_fraction": float(getattr(op, "_gpu_memory_fraction", 0) or gpu_fraction),
                "max_per_device": ConfigAccessor.get(
                    settings, "max_gpu_workers_per_device", _DEFAULT_MAX_GPU_WORKERS_PER_DEVICE
                ),
            }
        )
    if not specs:
        return
    topology = detect_cluster_topology()
    if cpus + 1 > topology.total_cpus or not gpu_actor_requests_fit(
        specs, counts, topology.total_gpus, getattr(topology, "gpu_devices_per_node", ()) or None
    ):
        raise _IntervalResourceError("Ray Data actor minimums plus one input CPU exceed the cluster budget.")


def gpu_actor_requests_fit(
    stage_specs: List[Dict[str, Any]], counts: List[int], total_gpus: float, gpu_devices_per_node=None
) -> bool:
    """Check scheduling and measured-memory fractions on individual GPUs.

    Requests are processed largest first and placed with a best-fit policy,
    preserving the largest remaining contiguous shares for later requests.
    """
    device_count = int(math.floor(total_gpus + 1e-9))
    if device_count < 1:
        return False
    requests = []
    for spec, count in zip(stage_specs, counts):
        requests.extend([(spec["num_gpus"], spec["memory_fraction"], spec["max_per_device"])] * count)
    requests.sort(key=lambda item: (max(item[0], item[1]), item[1]), reverse=True)
    node_sizes = gpu_devices_per_node if gpu_devices_per_node is not None else (device_count,)
    devices = [
        {"gpu": 0.0, "memory": 0.0, "workers": 0, "node": node}
        for node, size in enumerate(node_sizes)
        for _ in range(size)
    ]
    for gpu_fraction, memory_fraction, max_per_device in requests:
        if gpu_fraction > 1:
            if not float(gpu_fraction).is_integer():
                return False
            # Ray reserves whole, same-node devices for integer requests.
            for node in range(len(node_sizes)):
                free = [device for device in devices if device["node"] == node and device["workers"] == 0]
                if len(free) >= int(gpu_fraction):
                    for device in free[: int(gpu_fraction)]:
                        device.update(gpu=1.0, memory=1.0, workers=1)
                    break
            else:
                return False
            continue
        eligible = [
            device
            for device in devices
            if (
                device["gpu"] + gpu_fraction <= 1.0 + 1e-9
                and device["memory"] + memory_fraction <= 1.0 + 1e-9
                and device["workers"] < max_per_device
            )
        ]
        if not eligible:
            return False

        # Best fit avoids fragmenting devices by putting the request in the
        # eligible device with the least remaining dominant resource share.
        device = min(
            eligible,
            key=lambda item: (
                max(1.0 - item["gpu"] - gpu_fraction, 1.0 - item["memory"] - memory_fraction),
                2.0 - item["gpu"] - gpu_fraction - item["memory"] - memory_fraction,
                max_per_device - item["workers"] - 1,
            ),
        )
        device["gpu"] += gpu_fraction
        device["memory"] += memory_fraction
        device["workers"] += 1
    return True
