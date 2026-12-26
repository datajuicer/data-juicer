"""Built-in default plan optimizer unifying Data-Juicer's existing plan optimizations."""

from typing import Any, List, Optional

from loguru import logger

from data_juicer.core.optimizer.base import PlanOptimizationContext, PlanOptimizer
from data_juicer.ops.base_op import OP
from data_juicer.ops.op_fusion import fuse_operators


class DefaultPlanOptimizer(PlanOptimizer):
    """Default plan optimizer encapsulating Data-Juicer's built-in plan steps.

    Preserves existing behavior across all executors:
    - Operator fusion (and probe-based reordering in ``default`` executor)
      when ``cfg.op_fusion`` is enabled.
    - Adaptive batch-size tuning in ``default`` executor when
      ``cfg.adaptive_batch_size`` is enabled.
    - Automatic Ray operator parallelism calculation (``calculate_ray_np``)
      in ``ray`` executor when ``cfg.auto_op_parallelism`` is enabled.
    """

    def optimize(
        self,
        dataset: Optional[Any],
        operators: List[OP],
        context: PlanOptimizationContext,
    ) -> List[OP]:
        cfg = context.cfg
        ops = list(operators) if operators is not None else []
        if not ops:
            return ops

        # 1. Built-in OP fusion (with probe reordering on the default executor)
        if getattr(cfg, "op_fusion", False):
            probe_res = None
            fusion_strategy = getattr(cfg, "fusion_strategy", "probe")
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
                mapper_fusion=getattr(cfg, "mapper_fusion", True),
                mapper_fusion_vram_limit=getattr(cfg, "mapper_fusion_vram_limit", 0.9),
            )

        # 2. Built-in adaptive batch size (default executor only)
        if (
            context.executor_type == "default"
            and getattr(cfg, "adaptive_batch_size", False)
            and context.adapter is not None
            and dataset is not None
        ):
            bs_per_op = context.adapter.adapt_workloads(dataset, ops)
            assert len(bs_per_op) == len(ops)
            logger.info(f"Adapt batch sizes for each OP to {bs_per_op}")
            for i, op in enumerate(ops):
                if op.is_batched_op():
                    op.batch_size = bs_per_op[i]

        # 3. Built-in automatic Ray parallelism calculation
        if (
            context.executor_type == "ray"
            and getattr(cfg, "auto_op_parallelism", True)
            and not context.extra.get("skip_auto_parallelism", False)
        ):
            from data_juicer.utils.process_utils import calculate_ray_np

            calculate_ray_np(ops)

        return ops
