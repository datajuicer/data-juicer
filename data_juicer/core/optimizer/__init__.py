"""Pluggable execution-plan optimizer registry and discovery."""

import importlib.util
import os
import sys
from contextlib import contextmanager
from importlib.machinery import PathFinder
from importlib.metadata import entry_points
from typing import Any, List, Optional, Sequence, Union, cast

from loguru import logger

from data_juicer.core.optimizer.base import (
    PlanOptimizationContext,
    PlanOptimizer,
    _cfg_get,
)
from data_juicer.core.optimizer.default_optimizer import DefaultPlanOptimizer
from data_juicer.ops.base_op import OP
from data_juicer.utils.registry import Registry

# Entry-point group name that external plan-optimizer plugin packages declare
# under [project.entry-points] in their pyproject.toml to be auto-discovered.
PLAN_OPTIMIZER_ENTRY_POINT_GROUP = "data_juicer.plan_optimizers"

PLAN_OPTIMIZERS = Registry("PlanOptimizers")
PLAN_OPTIMIZERS.register_module("default", module_cls=DefaultPlanOptimizer)


@contextmanager
def _plugin_import(module_name: Optional[str] = None):
    """Undo registrations and newly imported package modules on failure."""
    registry = PLAN_OPTIMIZERS.modules
    previous = registry.copy()
    modules_before = set(sys.modules) if module_name else set()
    try:
        yield
    except Exception:
        registry.clear()
        registry.update(previous)
        if module_name:
            for name in set(sys.modules) - modules_before:
                if name == module_name or name.startswith(module_name + "."):
                    sys.modules.pop(name, None)
        raise


def load_plan_optimizer_plugins(group: str = PLAN_OPTIMIZER_ENTRY_POINT_GROUP) -> List[str]:
    """Discover and load external plan-optimizer plugin packages via entry points.

    Any installed distribution declaring an entry point under ``group``
    (default ``data_juicer.plan_optimizers``) is loaded here. An entry point
    may either:
    - point to a module whose import triggers ``@PLAN_OPTIMIZERS.register_module(...)``, or
    - point directly to a :class:`PlanOptimizer` subclass, which is
      automatically registered under the entry point's name if not already
      registered.

    A failing plugin emits a warning and is skipped so it never crashes the
    pipeline.

    :param group: Entry point group name to scan.
    :return: List of successfully loaded entry point names.
    """
    loaded: List[str] = []
    try:
        try:
            eps = entry_points(group=group)
        except TypeError:  # legacy importlib.metadata dict API
            eps = cast(Any, entry_points()).get(group, [])
    except Exception as e:
        logger.warning(f"Failed to discover plan optimizer plugins in group [{group}]: {e}.")
        return []

    for ep in eps:
        try:
            with _plugin_import(getattr(ep, "module", None)):
                obj = ep.load()
                if isinstance(obj, type) and issubclass(obj, PlanOptimizer) and ep.name not in PLAN_OPTIMIZERS.modules:
                    PLAN_OPTIMIZERS.register_module(ep.name, module_cls=obj)
            loaded.append(ep.name)
            logger.debug(f"Loaded plan optimizer plugin [{ep.name}] from entry point group [{group}].")
        except Exception as e:  # noqa: BLE001 - a bad plugin must not crash dj
            logger.warning(f"Failed to load plan optimizer plugin [{ep.name}] from entry point group [{group}]: {e}.")
    if loaded:
        logger.info(f"Discovered {len(loaded)} plan optimizer plugin(s) via entry points: {loaded}")
    return loaded


def load_plan_optimizer_paths(
    paths: Optional[Union[str, os.PathLike, Sequence[Union[str, os.PathLike]]]],
) -> None:
    """Dynamically load local plan-optimizer modules or packages from file paths.

    Mirrors :func:`data_juicer.config.config.load_custom_operators`. Loading
    the same resolved path more than once is a no-op; loading a different file
    with a conflicting module name raises :class:`RuntimeError`.
    """
    if not paths:
        return
    if isinstance(paths, (str, os.PathLike)):
        paths = [paths]

    for path in paths:
        abs_path = os.path.abspath(os.fspath(path))
        if os.path.isfile(abs_path):
            module_name = os.path.splitext(os.path.basename(abs_path))[0]
            source_file = abs_path
        elif os.path.isdir(abs_path):
            module_name = os.path.basename(abs_path)
            source_file = os.path.join(abs_path, "__init__.py")
            if not os.path.isfile(source_file):
                raise ValueError(f"Package directory '{abs_path}' must contain __init__.py")
        else:
            raise ValueError(f"Path '{abs_path}' is neither a file nor a directory")

        if module_name in sys.modules:
            existing_path = getattr(sys.modules[module_name], "__file__", None)
            if existing_path and os.path.realpath(existing_path) == os.path.realpath(source_file):
                continue
            raise RuntimeError(
                f"Module '{module_name}' already loaded from '{existing_path}'. "
                f"Conflict detected while loading '{abs_path}'."
            )

        import_root = os.path.dirname(abs_path)
        root_added = import_root not in sys.path
        search_path = [*sys.path, import_root] if root_added else sys.path
        spec = PathFinder.find_spec(module_name, search_path)
        if (
            spec is None
            or spec.origin is None
            or spec.loader is None
            or os.path.realpath(spec.origin) != os.path.realpath(source_file)
        ):
            origin = spec.origin if spec else None
            raise RuntimeError(f"Cannot import plan optimizer '{abs_path}' as '{module_name}': resolved to {origin!r}")

        if root_added:
            sys.path.append(import_root)
        try:
            with _plugin_import(module_name):
                module = importlib.util.module_from_spec(spec)
                sys.modules[module_name] = module
                spec.loader.exec_module(module)
        except Exception as e:
            if root_added and import_root in sys.path:
                sys.path.remove(import_root)
            raise RuntimeError(f"Error loading '{abs_path}' as '{module_name}': {e}") from e


def resolve_plan_optimizer(cfg: Any) -> PlanOptimizer:
    """Resolve and instantiate the configured :class:`PlanOptimizer`.

    Defaults to ``DefaultPlanOptimizer`` when ``cfg.plan_optimizer`` is unset
    or ``"default"``.
    """
    paths = _cfg_get(cfg, "plan_optimizer_paths", None)
    if paths:
        load_plan_optimizer_paths(paths)

    name = _cfg_get(cfg, "plan_optimizer", None) or "default"
    opt_config = _cfg_get(cfg, "plan_optimizer_config", None)
    if opt_config is None:
        opt_config = {}
    elif hasattr(opt_config, "as_dict") and callable(opt_config.as_dict):
        opt_config = opt_config.as_dict()
    if not isinstance(opt_config, dict):
        raise TypeError(f"plan_optimizer_config must be a dict, got {type(opt_config).__name__}")

    optimizer_cls = PLAN_OPTIMIZERS.modules.get(name)
    if optimizer_cls is None:
        available = sorted(PLAN_OPTIMIZERS.modules.keys())
        raise ValueError(
            f"Unknown plan_optimizer '{name}'. Available plan optimizers: {available}. "
            f"Ensure the plugin package is installed (entry point group '{PLAN_OPTIMIZER_ENTRY_POINT_GROUP}') "
            f"or listed in 'plan_optimizer_paths'."
        )
    if not (isinstance(optimizer_cls, type) and issubclass(optimizer_cls, PlanOptimizer)):
        raise TypeError(f"Registered plan_optimizer '{name}' ({optimizer_cls!r}) must be a subclass of PlanOptimizer.")
    return optimizer_cls(config=opt_config)


def optimize_plan(
    cfg: Any,
    dataset: Optional[Any],
    operators: List[OP],
    context: PlanOptimizationContext,
) -> List[OP]:
    """Resolve the configured optimizer, execute it, and validate its return value."""
    name = _cfg_get(cfg, "plan_optimizer") or "default"
    opt_config = _cfg_get(cfg, "plan_optimizer_config")
    is_empty_config = opt_config is None or (isinstance(opt_config, dict) and not opt_config)
    if (
        name == "default"
        and PLAN_OPTIMIZERS.modules.get("default") is DefaultPlanOptimizer
        and not _cfg_get(cfg, "op_fusion", False)
        and not (context.executor_type == "default" and _cfg_get(cfg, "adaptive_batch_size", False))
        and not _cfg_get(cfg, "plan_optimizer_paths")
        and is_empty_config
    ):
        return operators
    optimizer = resolve_plan_optimizer(cfg)
    optimized = optimizer.optimize(dataset, operators, context)
    if not isinstance(optimized, list):
        raise TypeError(
            f"PlanOptimizer '{type(optimizer).__name__}.optimize()' must return a list of OP, "
            f"got {type(optimized).__name__}."
        )
    for idx, op in enumerate(optimized):
        if not isinstance(op, OP):
            raise TypeError(
                f"PlanOptimizer '{type(optimizer).__name__}.optimize()' returned a non-OP item "
                f"at index {idx}: {type(op).__name__}."
            )
    return optimized


def validate_execution_plan(
    cfg: Any,
    operators: Sequence[OP],
    executor_type: str,
) -> None:
    """Validate framework execution invariants on the finalized operator plan."""
    if executor_type in ("ray", "ray_partitioned") and not _cfg_get(cfg, "auto_op_parallelism", True):
        for idx, op in enumerate(operators):
            if getattr(op, "num_proc", None) == -1:
                raise ValueError(
                    f"Execution plan left unresolved num_proc=-1 on "
                    f"{type(op).__name__} at index {idx} with auto_op_parallelism=False. "
                    "Set an explicit positive num_proc or enable automatic parallelism."
                )


# Eagerly discover installed external plan-optimizer plugins at import time.
load_plan_optimizer_plugins()

__all__ = [
    "DefaultPlanOptimizer",
    "PLAN_OPTIMIZERS",
    "PLAN_OPTIMIZER_ENTRY_POINT_GROUP",
    "PlanOptimizationContext",
    "PlanOptimizer",
    "load_plan_optimizer_paths",
    "load_plan_optimizer_plugins",
    "optimize_plan",
    "resolve_plan_optimizer",
    "validate_execution_plan",
]
