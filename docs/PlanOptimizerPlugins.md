# Plan Optimizer Plugins

## Overview

Data-Juicer discovers plan optimizers through the `data_juicer.plan_optimizers` entry point group. For local development, use `plan_optimizer_paths` to load a Python file or package. This follows the [Operator Plugins](OperatorPlugins.md) model.

A `PlanOptimizer` takes a list of instantiated operators and returns the list to execute. It can reorder operators, fuse them, or tune attributes such as `num_proc`, `num_cpus`, and `batch_size`.

Each executor instantiates the operators, optimizes the plan, and validates the returned list. Ordinary Ray execution resolves parallelism before building the DAG. Partitioned Ray uses the optimized operators for resource allocation, partition sizing, and DAG construction. Monitoring records the final operator count and order.

Compute Flow can allocate resources at runtime using the materialized input of each interval. If the plan is structurally incompatible and fallback is allowed, the executor selects ordinary Ray execution before building the DAG.

By default, `DefaultPlanOptimizer` applies the configured operator fusion and adaptive batch sizing. Ray calculates automatic parallelism after the optimizer returns, preserving explicit `num_proc` settings and allocating resources to the remaining operators.

> **Notes:**
> - The default executor disables `use_checkpoint` for custom optimizers. Partitioned Ray stores a fingerprint of the optimized operator order, classes, and initialization arguments. Resuming requires a matching fingerprint. A fresh run can reuse partition metadata alone if no checkpoint files remain. Disable `checkpoint.enabled` if plugin code or state outside those arguments can change the results.
> - When Ray runs with `auto_op_parallelism: false`, assign plugin-created operators an explicit concurrency rather than leaving `num_proc=-1`.

## How It Works

When `data_juicer.core.optimizer` is imported, `load_plan_optimizer_plugins()` scans installed distributions for entry points under the `data_juicer.plan_optimizers` group and registers them in `PLAN_OPTIMIZERS`:

- **Automatic discovery**: once a plugin package is installed via `pip`, it can be selected by name in any recipe via `plan_optimizer: <name>`.
- **Load failures**: if an installed entry point fails to load, Data-Juicer logs a warning and continues discovery. An invalid `plan_optimizer_paths` entry or an unknown optimizer name stops the job.
- **Pass-through configuration**: arbitrary plugin parameters can be passed through `plan_optimizer_config` without modifying Data-Juicer's core config schema.
- **Ray workers**: Data-Juicer passes `plan_optimizer_paths` and `custom_operator_paths` to `runtime_env["py_modules"]` when it starts Ray. An existing Ray session cannot pick up new paths through a second initialization.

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

> **Note (Ray modes):** In both `ray` and `ray_partitioned` executors, specify `plan_optimizer_paths` in the config/CLI before Ray starts so it is attached to the initial `runtime_env["py_modules"]`. When returning custom composite `OP` classes from a local plugin, pass a **package directory containing `__init__.py`** (rather than a bare `.py` file) so remote Ray workers deserialize the classes cleanly.
