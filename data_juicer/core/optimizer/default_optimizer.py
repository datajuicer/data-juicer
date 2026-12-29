"""Built-in default plan optimizer unifying Data-Juicer's existing plan optimizations."""

from typing import Any, List, Optional

from loguru import logger

from data_juicer.core.optimizer.base import (
    PlanOptimizationContext,
    PlanOptimizer,
    _cfg_get,
)
from data_juicer.ops.base_op import OP
from data_juicer.ops.op_fusion import fuse_operators


class DefaultPlanOptimizer(PlanOptimizer):
    """Default plan optimizer encapsulating Data-Juicer's built-in plan rewrites.

    Preserves existing behavior across all executors:
    - Operator fusion (and probe-based reordering in ``default`` executor)
      when ``cfg.op_fusion`` is enabled.
    - Adaptive batch-size tuning in ``default`` executor when
      ``cfg.adaptive_batch_size`` is enabled.

    Ray automatic operator parallelism (``calculate_ray_np``) intentionally runs
    after plan optimization on the finalized operator list so composite plugins
    can compose with ``DefaultPlanOptimizer`` and still get accurate whole-plan
    resource allocation while preserving any explicit ``op.num_proc`` overrides.
    """

    def optimize(
        self,
        dataset: Optional[Any],
        operators: List[OP],
        context: PlanOptimizationContext,
    ) -> List[OP]:
        cfg = context.cfg
        ops = operators if operators is not None else []
        if not ops:
            return ops

        # 1. Built-in OP fusion (with probe reordering on the default executor)
        if _cfg_get(cfg, "op_fusion", False):
            probe_res = None
            fusion_strategy = _cfg_get(cfg, "fusion_strategy", "probe")
            if (
                context.executor_type == "default"
                and fusion_strategy == "probe"
                and context.adapter is not None
                and dataset is not None
            ):
                logger.info("Probe the OP speed for OP reordering...")
                probe_res, _ = context.adapter.probe_small_batch(dataset, ops)

            logger.info(f"Start OP fusion and reordering with strategy [{fusion_strategy}]...")
            ops = fuse_operators(
                ops,
                probe_res,
                mapper_fusion=_cfg_get(cfg, "mapper_fusion", True),
                mapper_fusion_vram_limit=_cfg_get(cfg, "mapper_fusion_vram_limit", 0.9),
            )

        # 2. Built-in adaptive batch size (default executor only)
        if (
            context.executor_type == "default"
            and _cfg_get(cfg, "adaptive_batch_size", False)
            and context.adapter is not None
            and dataset is not None
        ):
            bs_per_op = context.adapter.adapt_workloads(dataset, ops)
            assert len(bs_per_op) == len(ops)
            logger.info(f"Adapt batch sizes for each OP to {bs_per_op}")
            for i, op in enumerate(ops):
                if op.is_batched_op():
                    op.batch_size = bs_per_op[i]

        return ops
