# Plan Optimizer Plugins

## Overview

Mirroring Data-Juicer's [Operator Plugins](OperatorPlugins.md) mechanism, Data-Juicer supports pluggable **execution-plan optimizers** via Python [entry points](https://packaging.python.org/en/latest/specifications/entry-points/) (`data_juicer.plan_optimizers`) and optional local `plan_optimizer_paths`.

A `PlanOptimizer` transforms an instantiated operator list (`List[OP] -> List[OP]`) prior to execution, enabling external packages to implement custom plan-level optimizations—such as operator reordering, custom operator fusion/wrapping, or per-operator attribute tuning (`num_proc`, `num_cpus`, `batch_size`)—without forking Data-Juicer core.

Data-Juicer's existing built-in plan optimizations (`op_fusion`, `adaptive_batch_size`, and Ray `auto_op_parallelism`) are encapsulated in the built-in `DefaultPlanOptimizer`, registered under `"default"`, preserving 100% backward compatibility when `plan_optimizer` is unset.

## How It Works

When `data_juicer.core.optimizer` is imported, `load_plan_optimizer_plugins()` scans installed distributions for entry points under the `data_juicer.plan_optimizers` group and registers them in `PLAN_OPTIMIZERS`:

- **Automatic discovery**: once a plugin package is installed via `pip`, it can be selected by name in any recipe via `plan_optimizer: <name>`.
- **Fault isolation**: broken plugins emit a warning and are skipped without disrupting the pipeline.
- **Pass-through configuration**: arbitrary plugin parameters can be passed through `plan_optimizer_config` without modifying Data-Juicer's core config schema.
- **Ray worker distribution**: local `plan_optimizer_paths` are forwarded to Ray `runtime_env["py_modules"]` alongside `custom_operator_paths`, ensuring composite `OP` subclasses deserialize cleanly on Ray workers.

## Authoring a Plan Optimizer Plugin

### 1. Implement `PlanOptimizer`

```python
from typing import Any, List, Optional

from data_juicer.core.optimizer import (
    DefaultPlanOptimizer,
    PLAN_OPTIMIZERS,
    PlanOptimizationContext,
    PlanOptimizer,
)
from data_juicer.ops.base_op import OP


@PLAN_OPTIMIZERS.register_module("my_custom_optimizer")
class MyCustomPlanOptimizer(PlanOptimizer):
    def optimize(
        self,
        dataset: Optional[Any],
        operators: List[OP],
        context: PlanOptimizationContext,
    ) -> List[OP]:
        # Optional: compose with built-in DefaultPlanOptimizer
        ops = DefaultPlanOptimizer().optimize(dataset, operators, context)

        # Custom plan-level transformation (e.g. reorder, wrap/fuse, tune attributes)
        if "batch_size" in self.config:
            for op in ops:
                if op.is_batched_op():
                    op.batch_size = self.config["batch_size"]
        return ops
```

### 2. Declare the Entry Point in `pyproject.toml`

```toml
[project.entry-points."data_juicer.plan_optimizers"]
my_custom_optimizer = "my_optimizer_pkg:MyCustomPlanOptimizer"
```

### 3. Enable in a Recipe YAML

```yaml
executor_type: ray
plan_optimizer: my_custom_optimizer
plan_optimizer_config:
  batch_size: 128
```

For local development without installing a wheel, you can also load local files or package directories directly:

```yaml
plan_optimizer: my_custom_optimizer
plan_optimizer_paths:
  - /path/to/my_optimizer_pkg
plan_optimizer_config:
  batch_size: 128
```

> **Note (Ray mode):** When returning custom composite `OP` classes from a local plugin via `plan_optimizer_paths`, pass a **package directory containing `__init__.py`** (rather than a bare `.py` file) so Ray `runtime_env["py_modules"]` distributes the package cleanly to remote workers.
