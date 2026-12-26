# 执行计划优化器插件（Plan Optimizer Plugins）

## 概述

参照 Data-Juicer 的[算子插件机制](OperatorPlugins_ZH.md)，Data-Juicer 通过标准 Python [entry points](https://packaging.python.org/en/latest/specifications/entry-points/)（`data_juicer.plan_optimizers`）及可选本地路径 `plan_optimizer_paths` 支持可插拔的**执行计划优化器（Plan Optimizer）**。

`PlanOptimizer` 在执行前对已实例化的算子列表进行改写（`List[OP] -> List[OP]`），使外部包无需维护 Data-Juicer Fork 即可接入自定义计划级优化，例如算子重排、自定义融合包装，以及调整单算子执行属性（如 `num_proc`、`num_cpus`、`batch_size`）。

Data-Juicer 原有的内置计划优化（`op_fusion`、`adaptive_batch_size` 与 Ray `auto_op_parallelism`）已统一封装为内置的 `DefaultPlanOptimizer`（注册名为 `"default"`）；当未配置 `plan_optimizer` 时默认执行 `DefaultPlanOptimizer`，保持 100% 向后兼容。

## 工作原理

导入 `data_juicer.core.optimizer` 时，`load_plan_optimizer_plugins()` 会自动扫描已安装包在 `data_juicer.plan_optimizers` 组下声明的 entry points 并注册到全局 `PLAN_OPTIMIZERS` 注册表：

- **自动发现**：通过 `pip install` 安装插件包后，在配置中写 `plan_optimizer: <name>` 即可启用。
- **故障隔离**：单个插件加载失败仅打印 warning 并跳过，不影响主流程。
- **配置透传**：插件自定义参数可通过 `plan_optimizer_config` 字典原样透传，无需改动 Data-Juicer 核心配置 Schema。
- **Ray Worker 分发**：`plan_optimizer_paths` 会与 `custom_operator_paths` 一同注入 Ray `runtime_env["py_modules"]`，确保插件返回的复合融合算子类在远端 Worker 正常反序列化。

## 开发自定义执行计划优化器插件

### 1. 实现 `PlanOptimizer`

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
        # 可选：组合或复用内置 DefaultPlanOptimizer
        ops = DefaultPlanOptimizer().optimize(dataset, operators, context)

        # 执行自定义计划级改写（如重排、融合包装、调整算子属性等）
        if "batch_size" in self.config:
            for op in ops:
                if op.is_batched_op():
                    op.batch_size = self.config["batch_size"]
        return ops
```

### 2. 在 `pyproject.toml` 中声明 Entry Point

```toml
[project.entry-points."data_juicer.plan_optimizers"]
my_custom_optimizer = "my_optimizer_pkg:MyCustomPlanOptimizer"
```

### 3. 在配方 YAML 中启用

```yaml
executor_type: ray
plan_optimizer: my_custom_optimizer
plan_optimizer_config:
  batch_size: 128
```

本地开发调试阶段，也可不打包直接通过 `plan_optimizer_paths` 加载本地 `.py` 文件或包目录：

```yaml
plan_optimizer: my_custom_optimizer
plan_optimizer_paths:
  - /path/to/my_optimizer_pkg
plan_optimizer_config:
  batch_size: 128
```

> **提示（Ray 模式）：** 若本地插件通过 `plan_optimizer_paths` 返回自定义复合 `OP` 类，请传入**包含 `__init__.py` 的包目录**（而非单个 `.py` 文件），以确保 Ray `runtime_env["py_modules"]` 将该模块完整分发至远端 Worker。
