import os
import subprocess

import psutil
from loguru import logger

from data_juicer.utils.constant import RAY_JOB_ENV_VAR
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.mm_utils import SPECIAL_TOKEN_ENV_PREFIX

ray = LazyLoader("ray")

_RAY_NODES_INFO = None


def is_ray_mode():
    if int(os.environ.get(RAY_JOB_ENV_VAR, "0")):
        return True

    return False


_INITIALIZED_PY_MODULES = set()


def _collect_py_modules(cfg):
    py_modules = []
    if cfg:
        for key in ("custom_operator_paths", "plan_optimizer_paths"):
            raw_paths = cfg.get(key) if hasattr(cfg, "get") else getattr(cfg, key, None)
            if isinstance(raw_paths, (str, os.PathLike)):
                raw_paths = [raw_paths]
            for path in raw_paths or ():
                path_str = os.fspath(path)
                if path_str not in py_modules:
                    py_modules.append(path_str)
    return py_modules


def initialize_ray(cfg=None, force=False):
    py_modules = _collect_py_modules(cfg)
    already_initialized = ray.is_initialized()
    if already_initialized:
        missing = [p for p in py_modules if os.path.abspath(p) not in _INITIALIZED_PY_MODULES]
        if missing:
            logger.warning(
                "Ray is already initialized; runtime_env['py_modules'] cannot be updated for an existing session. "
                f"Local plugin paths {missing} may fail to deserialize on Ray workers unless Ray is initialized "
                "with these paths configured beforehand."
            )
        if not force:
            return
    else:
        _INITIALIZED_PY_MODULES.clear()

    if cfg is None:
        ray_address = "auto"
        logger.warning("No ray config provided, using default ray address 'auto'.")
    else:
        ray_address = getattr(cfg, "ray_address", None) or (
            cfg.get("ray_address", "auto") if hasattr(cfg, "get") else "auto"
        )

    # collect ray envs
    env_vars = {RAY_JOB_ENV_VAR: os.environ.get(RAY_JOB_ENV_VAR, "0")}
    for k, v in dict(os.environ).items():
        if k.startswith(SPECIAL_TOKEN_ENV_PREFIX):
            env_vars.update({k: v})

    ray.init(
        ray_address,
        ignore_reinit_error=True,
        runtime_env=dict(
            py_modules=py_modules or None,
            env_vars=env_vars,
        ),
    )
    if not already_initialized:
        _INITIALIZED_PY_MODULES.update(os.path.abspath(p) for p in py_modules)


def check_and_initialize_ray(cfg=None):
    if is_ray_mode():
        try:
            initialize_ray(cfg)
            return True
        except:  # noqa: E722
            return False

    return False


def get_ray_nodes_info(cfg=None):
    global _RAY_NODES_INFO

    if _RAY_NODES_INFO is not None:
        return _RAY_NODES_INFO

    @ray.remote
    def collect_node_info(probe_gpus):
        mem_info = psutil.virtual_memory()
        free_mem = int(mem_info.available / (1024**2))  # MB
        cpu_count = psutil.cpu_count()

        gpus_memory, free_gpus_memory = [], []
        if probe_gpus:
            try:
                output = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"], text=True
                )
                for line in output.strip().splitlines():
                    free_mem_str, total_mem_str = line.split(", ")
                    free_gpus_memory.append(int(free_mem_str))
                    gpus_memory.append(int(total_mem_str))
            except (OSError, subprocess.SubprocessError, ValueError):
                gpus_memory, free_gpus_memory = [], []

        return {
            "free_memory": free_mem,  # MB
            "cpu_count": cpu_count,
            "gpu_count": len(free_gpus_memory),
            "gpus_memory": gpus_memory,
            "free_gpus_memory": free_gpus_memory,  # MB
        }

    initialize_ray(cfg)

    nodes = ray.nodes()
    logger.info(f"Ray nodes:\n{nodes}")

    from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy

    node_gpu_counts = {}
    futures = []
    for node in nodes:
        if not node["Alive"]:
            continue
        resources = node["Resources"]
        gpu_count = resources.get("GPU", 0)
        if gpu_count <= 0 and resources.get("CPU", 0) <= 0:
            continue
        node_id = node["NodeID"]
        strategy = NodeAffinitySchedulingStrategy(node_id=node_id, soft=False)
        node_gpu_counts[node_id] = gpu_count
        futures.append(collect_node_info.options(num_cpus=0, scheduling_strategy=strategy).remote(gpu_count > 0))

    _RAY_NODES_INFO = {
        node_id: {**info, "ray_gpu_count": count}
        for (node_id, count), info in zip(node_gpu_counts.items(), ray.get(futures))
    }

    logger.info(f"Ray cluster info:\n{_RAY_NODES_INFO}")

    return _RAY_NODES_INFO


def ray_cpu_count():
    cluster_resources = ray.cluster_resources()
    available_cpu = cluster_resources.get("CPU", 0)
    return available_cpu


def ray_gpu_count():
    cluster_resources = ray.cluster_resources()
    available_gpu = cluster_resources.get("GPU", 0)
    return available_gpu


def ray_available_memories():
    """Available memory for each alive node in MB."""
    ray_nodes_info = get_ray_nodes_info()

    available_mems = []
    for nodeid, info in ray_nodes_info.items():
        available_mems.append(info["free_memory"])

    return available_mems


def ray_available_gpu_memories(*, require_complete=False):
    """Return free GPU memory in MB, optionally requiring readings for every Ray GPU on each node."""
    ray_nodes_info = get_ray_nodes_info()

    available_gpu_mems = []
    for node_id, info in ray_nodes_info.items():
        readings = info["free_gpus_memory"]
        if require_complete and len(readings) < info["ray_gpu_count"]:
            raise RuntimeError(
                f"Incomplete GPU memory telemetry on Ray node {node_id}. "
                "Check GPU memory probing or set num_gpus explicitly."
            )
        available_gpu_mems.extend(readings)

    return available_gpu_mems


def ray_gpu_memories():
    """Total gpu memory of each gpu card for each alive node in MB."""
    ray_nodes_info = get_ray_nodes_info()

    gpu_mems = []
    for nodeid, info in ray_nodes_info.items():
        gpu_mems.extend(info["gpus_memory"])

    return gpu_mems
