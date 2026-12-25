"""Pluggable execution-plan optimizer registry and discovery."""

import importlib.util
import os
import sys
from importlib.machinery import PathFinder
from importlib.metadata import entry_points
from typing import Any, List, Optional

from loguru import logger

from data_juicer.core.optimizer.base import PlanOptimizationContext, PlanOptimizer
from data_juicer.core.optimizer.default_optimizer import DefaultPlanOptimizer
from data_juicer.utils.registry import Registry

# Entry-point group name that external plan-optimizer plugin packages declare
# under [project.entry-points] in their pyproject.toml to be auto-discovered.
PLAN_OPTIMIZER_ENTRY_POINT_GROUP = "data_juicer.plan_optimizers"

PLAN_OPTIMIZERS = Registry("PlanOptimizers")
PLAN_OPTIMIZERS.register_module("default", module_cls=DefaultPlanOptimizer)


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
        eps = entry_points(group=group)
    except TypeError:  # pragma: no cover - legacy importlib.metadata dict API
        eps = entry_points().get(group, [])

    for ep in eps:
        try:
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


def load_plan_optimizer_paths(paths: Optional[List[str]]) -> None:
    """Dynamically load local plan-optimizer modules or packages from file paths.

    Mirrors :func:`data_juicer.config.config.load_custom_operators`. Loading
    the same resolved path more than once is a no-op; loading a different file
    with a conflicting module name raises :class:`RuntimeError`.
    """
    if not paths:
        return

    for path in paths:
        abs_path = os.path.abspath(path)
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
        if spec is None or spec.origin is None or os.path.realpath(spec.origin) != os.path.realpath(source_file):
            origin = spec.origin if spec else None
            raise RuntimeError(
                f"Cannot import plan optimizer '{abs_path}' as '{module_name}': resolved to {origin!r}"
            )

        if root_added:
            sys.path.append(import_root)
        try:
            module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = module
            spec.loader.exec_module(module)
        except Exception as e:
            sys.modules.pop(module_name, None)
            if root_added:
                sys.path.remove(import_root)
            raise RuntimeError(f"Error loading '{abs_path}' as '{module_name}': {e}") from e


def resolve_plan_optimizer(cfg: Any) -> PlanOptimizer:
    """Resolve and instantiate the configured :class:`PlanOptimizer`.

    Defaults to ``DefaultPlanOptimizer`` when ``cfg.plan_optimizer`` is unset
    or ``"default"``.
    """
    paths = getattr(cfg, "plan_optimizer_paths", None) if cfg is not None else None
    if paths:
        load_plan_optimizer_paths(paths)

    name = (getattr(cfg, "plan_optimizer", None) if cfg is not None else None) or "default"
    opt_config = (getattr(cfg, "plan_optimizer_config", None) if cfg is not None else None) or {}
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
    return optimizer_cls(config=opt_config)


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
    "resolve_plan_optimizer",
]
