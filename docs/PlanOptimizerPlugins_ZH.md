# 执行计划优化器插件（Plan Optimizer Plugins）

## 概述

Data-Juicer 通过 `data_juicer.plan_optimizers` 入口点组发现已安装的优化器。本地开发时，可以用 `plan_optimizer_paths` 加载 Python 文件或包。加载方式与[算子插件](OperatorPlugins_ZH.md)类似。

`PlanOptimizer` 接收已实例化的算子列表，返回实际执行的算子列表。它可以重排或融合算子，也可以调整 `num_proc`、`num_cpus` 和 `batch_size` 等属性。

默认情况下，`DefaultPlanOptimizer` 按配置执行算子融合和批大小自适应调整。启用自动并行度后，Ray 根据优化后的计划分配资源，保留算子显式指定的 `num_proc`，并为其余算子计算并行度。

> **注意事项：**
> - 检查点说明：在 `default` 执行器下，配置自定义 `plan_optimizer` 时会自动关闭 `use_checkpoint`（与现有 `op_fusion` 行为一致）；在 `ray_partitioned` 执行器下，断点恢复依赖前后两次执行的物理计划一致，若插件会动态重排或融合算子，建议关闭 `checkpoint.enabled`。
> - 当 Ray 模式配置 `auto_op_parallelism: false` 时，请为插件创建的算子显式指定有效并行度，避免保留未解析的 `num_proc=-1`。

## 工作原理

导入 `data_juicer.core.optimizer` 时，`load_plan_optimizer_plugins()` 会自动扫描已安装包在 `data_juicer.plan_optimizers` 组下声明的 entry points 并注册到全局 `PLAN_OPTIMIZERS` 注册表：

- **自动发现**：通过 `pip install` 安装插件包后，在配置中写 `plan_optimizer: <name>` 即可启用。
- **加载失败**：已安装的入口点加载失败时，Data-Juicer 会记录警告并继续发现其他插件。若 `plan_optimizer_paths` 指定的路径无效，或指定的优化器未注册，任务会报错并停止。
- **配置透传**：插件自定义参数可通过 `plan_optimizer_config` 字典原样透传，无需改动 Data-Juicer 核心配置 Schema。
- **Ray Worker 分发**：Data-Juicer 启动 Ray 时，会将 `plan_optimizer_paths` 和 `custom_operator_paths` 传入 `runtime_env["py_modules"]`。再次初始化无法为已有的 Ray 会话添加新路径。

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

> **提示（Ray 模式）：** 在 `ray` 与 `ray_partitioned` 执行器下，请在 Ray 启动前通过配置文件或命令行传入 `plan_optimizer_paths`，以便在首次初始化 Ray 时写入 `runtime_env["py_modules"]`。若本地插件返回自定义复合 `OP` 类，请传入**包含 `__init__.py` 的包目录**（而非单个 `.py` 文件），以确保远端 Ray Worker 正确反序列化。
