"""Base abstractions for pluggable execution-plan optimizers."""

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from data_juicer.ops.base_op import OP


def _cfg_get(cfg: Any, key: str, default: Any = None) -> Any:
    """Safely fetch ``key`` from either a mapping or a Namespace/object."""
    if cfg is None:
        return default
    if isinstance(cfg, Mapping):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


@dataclass
class PlanOptimizationContext:
    """Execution metadata passed to a :class:`PlanOptimizer`."""

    cfg: Any
    executor_type: str
    stats_only: bool = False
    tracer: Optional[Any] = None
    adapter: Optional[Any] = None
    extra: Dict[str, Any] = field(default_factory=dict)


class PlanOptimizer(ABC):
    """Abstract base class for pluggable execution-plan optimizers.

    Implementations transform a logical operator sequence (``List[OP]``) into
    an optimized operator sequence (``List[OP]``) via reordering, wrapping or
    fusing adjacent operators, or tuning operator-level attributes such as
    ``num_proc``, ``num_cpus``, and ``batch_size``.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config: Dict[str, Any] = dict(config) if config else {}

    @abstractmethod
    def optimize(
        self,
        dataset: Optional[Any],
        operators: List[OP],
        context: PlanOptimizationContext,
    ) -> List[OP]:
        """Rewrite ``operators`` and return the optimized operator list.

        :param dataset: Dataset instance (``NestedDataset`` or ``RayDataset``),
            or ``None`` when invoked before dataset materialization (e.g.,
            during partitioned job preparation).
        :param operators: Ordered list of instantiated operators.
        :param context: Execution context carrying config and executor metadata.
        :return: Optimized list of operators to execute.
        """
        raise NotImplementedError
