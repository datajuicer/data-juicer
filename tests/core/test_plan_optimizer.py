"""Unit tests for the pluggable PlanOptimizer SPI, DefaultPlanOptimizer, and Ray py_modules wiring."""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest import mock

import yaml

from data_juicer.config import init_configs
from data_juicer.core.optimizer import (
    PLAN_OPTIMIZER_ENTRY_POINT_GROUP,
    PLAN_OPTIMIZERS,
    DefaultPlanOptimizer,
    PlanOptimizationContext,
    PlanOptimizer,
    load_plan_optimizer_paths,
    load_plan_optimizer_plugins,
    optimize_plan,
    resolve_plan_optimizer,
    validate_execution_plan,
)
from data_juicer.utils.unittest_utils import TEST_TAG


def _make_ep(name, load_return=None, load_side_effect=None):
    ep = mock.MagicMock()
    ep.module = "fake_pkg"
    ep.name = name
    ep.value = f"fake_pkg.{name}:Plugin"
    if load_side_effect is not None:
        ep.load.side_effect = load_side_effect
    else:
        ep.load.return_value = load_return
    return ep


class _DummyOp:
    def __init__(self, name, batched=True, batch_size=16, num_proc=1):
        self._name = name
        self._batched = batched
        self.batch_size = batch_size
        self.num_proc = num_proc

    def is_batched_op(self):
        return self._batched


class _CustomReorderingOptimizer(PlanOptimizer):
    def optimize(self, dataset, operators, context):
        reordered = list(reversed(operators))
        target_proc = self.config.get("num_proc")
        if target_proc is not None:
            for op in reordered:
                op.num_proc = target_proc
        return reordered


class PlanOptimizerPluginDiscoveryTest(unittest.TestCase):
    def tearDown(self):
        # Clean up any temporary test registrations while preserving built-in 'default'.
        for key in list(PLAN_OPTIMIZERS.modules.keys()):
            if key.startswith("_test_"):
                PLAN_OPTIMIZERS.modules.pop(key, None)

    def test_entry_point_group_name(self):
        self.assertEqual(PLAN_OPTIMIZER_ENTRY_POINT_GROUP, "data_juicer.plan_optimizers")

    def test_default_optimizer_is_registered(self):
        self.assertIn("default", PLAN_OPTIMIZERS.modules)
        self.assertIs(PLAN_OPTIMIZERS.modules["default"], DefaultPlanOptimizer)

    def test_discovers_and_auto_registers_subclass_entry_point(self):
        ep = _make_ep("_test_auto_opt", load_return=_CustomReorderingOptimizer)
        with mock.patch("data_juicer.core.optimizer.entry_points", return_value=[ep]):
            loaded = load_plan_optimizer_plugins(group="data_juicer.plan_optimizers")
        self.assertEqual(loaded, ["_test_auto_opt"])
        ep.load.assert_called_once()
        self.assertIs(PLAN_OPTIMIZERS.modules["_test_auto_opt"], _CustomReorderingOptimizer)

    def test_no_plugins_is_noop(self):
        with mock.patch("data_juicer.core.optimizer.entry_points", return_value=[]):
            loaded = load_plan_optimizer_plugins(group="data_juicer.plan_optimizers")
        self.assertEqual(loaded, [])

    def test_broken_plugin_is_skipped_not_crash(self):
        good = _make_ep("_test_good_opt", load_return=_CustomReorderingOptimizer)
        bad = _make_ep("_test_bad_opt", load_side_effect=ImportError("boom"))
        with mock.patch("data_juicer.core.optimizer.entry_points", return_value=[bad, good]):
            loaded = load_plan_optimizer_plugins(group="data_juicer.plan_optimizers")
        self.assertEqual(loaded, ["_test_good_opt"])
        bad.load.assert_called_once()
        good.load.assert_called_once()

    def test_discovery_failure_keeps_default_available(self):
        with mock.patch("data_juicer.core.optimizer.entry_points", side_effect=OSError("bad metadata")):
            self.assertEqual(load_plan_optimizer_plugins(), [])
        self.assertIsInstance(resolve_plan_optimizer({}), DefaultPlanOptimizer)

    def test_failed_entry_point_rolls_back_registration(self):
        def fail_after_registration():
            PLAN_OPTIMIZERS.register_module("_test_partial", module_cls=_CustomReorderingOptimizer)
            raise ImportError("missing dependency")

        bad = _make_ep("_test_bad", load_side_effect=fail_after_registration)
        with mock.patch("data_juicer.core.optimizer.entry_points", return_value=[bad]):
            self.assertEqual(load_plan_optimizer_plugins(), [])
        self.assertNotIn("_test_partial", PLAN_OPTIMIZERS.modules)

    def test_failed_package_can_be_retried(self):
        with tempfile.TemporaryDirectory() as root, mock.patch.object(sys, "path", sys.path.copy()):
            package = Path(root) / "_test_retry_package"
            package.mkdir()
            self.addCleanup(sys.modules.pop, package.name, None)
            self.addCleanup(sys.modules.pop, package.name + ".plugin", None)
            (package / "plugin.py").write_text(
                "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                "@PLAN_OPTIMIZERS.register_module('_test_retry')\n"
                "class Retry(PlanOptimizer): pass\n"
            )
            init = package / "__init__.py"
            init.write_text("from . import plugin\nraise ImportError('missing dependency')\n")
            with self.assertRaisesRegex(RuntimeError, "missing dependency"):
                load_plan_optimizer_paths(package)
            self.assertNotIn("_test_retry", PLAN_OPTIMIZERS.modules)
            self.assertNotIn(package.name + ".plugin", sys.modules)
            init.write_text("from . import plugin\n")
            load_plan_optimizer_paths(package)
            self.assertIn("_test_retry", PLAN_OPTIMIZERS.modules)

    def test_legacy_entry_points_dict_api(self):
        ep = _make_ep("_test_legacy_opt", load_return=_CustomReorderingOptimizer)

        def _dict_api(*args, **kwargs):
            if kwargs.get("group"):
                raise TypeError("entry_points() got an unexpected keyword")
            return {"data_juicer.plan_optimizers": [ep]}

        with mock.patch("data_juicer.core.optimizer.entry_points", side_effect=_dict_api):
            loaded = load_plan_optimizer_plugins(group="data_juicer.plan_optimizers")
        self.assertEqual(loaded, ["_test_legacy_opt"])

    def test_real_call_does_not_crash(self):
        loaded = load_plan_optimizer_plugins()
        self.assertIsInstance(loaded, list)

    def test_load_plan_optimizer_paths_file_and_idempotency(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            mod_name = "_test_local_plan_opt_mod"
            file_path = os.path.join(tmpdir, f"{mod_name}.py")
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(
                    "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                    "@PLAN_OPTIMIZERS.register_module('_test_local_opt')\n"
                    "class LocalOpt(PlanOptimizer):\n"
                    "    def optimize(self, dataset, operators, context):\n"
                    "        return list(operators)\n"
                )
            try:
                load_plan_optimizer_paths([file_path])
                # Second call on the exact same resolved file must be a no-op
                load_plan_optimizer_paths([file_path])
                self.assertIn("_test_local_opt", PLAN_OPTIMIZERS.modules)
            finally:
                sys.modules.pop(mod_name, None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)

    def test_resolve_plan_optimizer_default_custom_and_errors(self):
        # None / unset defaults to DefaultPlanOptimizer
        self.assertIsInstance(resolve_plan_optimizer(None), DefaultPlanOptimizer)
        self.assertIsInstance(
            resolve_plan_optimizer(SimpleNamespace(plan_optimizer=None, plan_optimizer_config=None)),
            DefaultPlanOptimizer,
        )

        # Custom plugin with pass-through config dict
        PLAN_OPTIMIZERS.register_module("_test_custom_opt", module_cls=_CustomReorderingOptimizer)
        cfg = SimpleNamespace(
            plan_optimizer="_test_custom_opt",
            plan_optimizer_paths=None,
            plan_optimizer_config={"num_proc": 6},
        )
        opt = resolve_plan_optimizer(cfg)
        self.assertIsInstance(opt, _CustomReorderingOptimizer)
        self.assertEqual(opt.config, {"num_proc": 6})

        ops = [_DummyOp("a"), _DummyOp("b")]
        ctx = PlanOptimizationContext(cfg=cfg, executor_type="ray")
        out = opt.optimize(None, ops, ctx)
        self.assertEqual([o._name for o in out], ["b", "a"])
        self.assertEqual([o.num_proc for o in out], [6, 6])

        # Unknown optimizer raises ValueError
        with self.assertRaises(ValueError):
            resolve_plan_optimizer(SimpleNamespace(plan_optimizer="nonexistent_opt_xyz"))

        # Non-dict plan_optimizer_config raises TypeError
        with self.assertRaises(TypeError):
            resolve_plan_optimizer(SimpleNamespace(plan_optimizer="default", plan_optimizer_config="bad"))

    def test_resolve_plan_optimizer_accepts_dict_and_namespace_config(self):
        PLAN_OPTIMIZERS.register_module("_test_dict_opt", module_cls=_CustomReorderingOptimizer)

        class _FakeNamespace:
            def as_dict(self):
                return {"num_proc": 3}

        opt_from_dict = resolve_plan_optimizer(
            {"plan_optimizer": "_test_dict_opt", "plan_optimizer_config": {"num_proc": 5}}
        )
        self.assertIsInstance(opt_from_dict, _CustomReorderingOptimizer)
        self.assertEqual(opt_from_dict.config, {"num_proc": 5})

        mapping = MappingProxyType({"plan_optimizer": "_test_dict_opt"})
        self.assertIsInstance(resolve_plan_optimizer(mapping), _CustomReorderingOptimizer)

        opt_from_ns = resolve_plan_optimizer(
            SimpleNamespace(plan_optimizer="_test_dict_opt", plan_optimizer_config=_FakeNamespace())
        )
        self.assertEqual(opt_from_ns.config, {"num_proc": 3})

    def test_resolve_plan_optimizer_rejects_non_subclass_registration(self):
        PLAN_OPTIMIZERS.modules["_test_not_optimizer"] = object
        with self.assertRaises(TypeError):
            resolve_plan_optimizer(SimpleNamespace(plan_optimizer="_test_not_optimizer"))

    def test_optimize_plan_validates_return_type_and_elements(self):
        class _ReturnsNoneOptimizer(PlanOptimizer):
            def optimize(self, dataset, operators, context):
                return None

        class _ReturnsBadItemOptimizer(PlanOptimizer):
            def optimize(self, dataset, operators, context):
                return ["not_an_op"]

        PLAN_OPTIMIZERS.register_module("_test_ret_none", module_cls=_ReturnsNoneOptimizer)
        PLAN_OPTIMIZERS.register_module("_test_ret_bad_item", module_cls=_ReturnsBadItemOptimizer)
        ctx = PlanOptimizationContext(cfg=SimpleNamespace(), executor_type="default")

        with self.assertRaises(TypeError):
            optimize_plan(SimpleNamespace(plan_optimizer="_test_ret_none"), None, [], ctx)
        with self.assertRaises(TypeError):
            optimize_plan(SimpleNamespace(plan_optimizer="_test_ret_bad_item"), None, [], ctx)
        # Default no-op config returns the original operator list without extra overhead
        noop_ops = [SimpleNamespace(_name="stub")]
        self.assertIs(optimize_plan(SimpleNamespace(op_fusion=False), None, noop_ops, ctx), noop_ops)
        # Explicit unknown optimizer still fails fast regardless of input list contents
        with self.assertRaises(ValueError):
            optimize_plan(SimpleNamespace(plan_optimizer="nonexistent_opt"), None, noop_ops, ctx)
        # Invalid non-dict plan_optimizer_config is still rejected even when optimizer is default
        with self.assertRaises(TypeError):
            optimize_plan(SimpleNamespace(plan_optimizer="default", plan_optimizer_config="bad"), None, noop_ops, ctx)

    def test_load_plan_optimizer_paths_single_str_and_error_cases(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            plugin_file = os.path.join(tmpdir, "_single_str_plan_opt.py")
            with open(plugin_file, "w", encoding="utf-8") as f:
                f.write(
                    "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                    "@PLAN_OPTIMIZERS.register_module('_test_single_str_opt')\n"
                    "class SingleStrOpt(PlanOptimizer):\n"
                    "    def optimize(self, dataset, operators, context):\n"
                    "        return operators\n"
                )
            empty_dir = os.path.join(tmpdir, "_empty_pkg_dir")
            os.makedirs(empty_dir, exist_ok=True)
            try:
                load_plan_optimizer_paths(plugin_file)
                self.assertIn("_test_single_str_opt", PLAN_OPTIMIZERS.modules)

                with self.assertRaises(ValueError):
                    load_plan_optimizer_paths([empty_dir])
                with self.assertRaises(ValueError):
                    load_plan_optimizer_paths([os.path.join(tmpdir, "does_not_exist.py")])
            finally:
                sys.modules.pop("_single_str_plan_opt", None)
                if tmpdir in sys.path:
                    sys.path.remove(tmpdir)

    def test_load_plan_optimizer_paths_empty_conflict_and_broken_module_cleanup(self):
        # Empty / None is a clean no-op
        load_plan_optimizer_paths(None)
        load_plan_optimizer_paths([])

        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            mod_name = "_test_conflict_mod_opt"
            f1 = os.path.join(d1, f"{mod_name}.py")
            f2 = os.path.join(d2, f"{mod_name}.py")
            with open(f1, "w", encoding="utf-8") as f:
                f.write(
                    "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                    "@PLAN_OPTIMIZERS.register_module('_test_conflict_opt')\n"
                    "class ConflictOpt(PlanOptimizer):\n"
                    "    def optimize(self, dataset, operators, context):\n"
                    "        return operators\n"
                )
            with open(f2, "w", encoding="utf-8") as f:
                f.write("X = 2\n")

            broken_name = "_test_broken_mod_opt"
            broken_file = os.path.join(d2, f"{broken_name}.py")
            with open(broken_file, "w", encoding="utf-8") as f:
                f.write("raise RuntimeError('import failure inside plugin')\n")

            try:
                # resolve_plan_optimizer triggers load_plan_optimizer_paths automatically
                opt = resolve_plan_optimizer({"plan_optimizer": "_test_conflict_opt", "plan_optimizer_paths": [f1]})
                self.assertEqual(type(opt).__name__, "ConflictOpt")

                # Loading a different file with the same module name must fail
                with self.assertRaises(RuntimeError):
                    load_plan_optimizer_paths([f2])

                # Broken plugin raises RuntimeError and rolls back sys.modules & sys.path
                with self.assertRaises(RuntimeError):
                    load_plan_optimizer_paths([broken_file])
                self.assertNotIn(broken_name, sys.modules)
                self.assertNotIn(d2, sys.path)
            finally:
                sys.modules.pop(mod_name, None)
                sys.modules.pop(broken_name, None)
                for d in (d1, d2):
                    if d in sys.path:
                        sys.path.remove(d)

    def test_optimize_plan_happy_path_returns_valid_ops(self):
        from data_juicer.ops.mapper.whitespace_normalization_mapper import (
            WhitespaceNormalizationMapper,
        )

        op = WhitespaceNormalizationMapper()
        ctx = PlanOptimizationContext(cfg={"op_fusion": False}, executor_type="default")
        res = optimize_plan({"plan_optimizer": "default"}, None, [op], ctx)
        self.assertEqual(res, [op])


class DefaultPlanOptimizerBehaviorTest(unittest.TestCase):
    def test_default_executor_runs_fusion_probe_and_adaptive_batch_size(self):
        ops = [_DummyOp("op1", batch_size=10), _DummyOp("op2", batch_size=10)]
        fused_ops = [_DummyOp("fused", batch_size=10)]
        adapter = mock.MagicMock()
        adapter.probe_small_batch.return_value = ({"op1": 1.0}, None)
        adapter.adapt_workloads.return_value = [64]

        cfg = SimpleNamespace(
            op_fusion=True,
            fusion_strategy="probe",
            mapper_fusion=True,
            mapper_fusion_vram_limit=0.9,
            adaptive_batch_size=True,
        )
        ctx = PlanOptimizationContext(cfg=cfg, executor_type="default", adapter=adapter)
        dataset = object()

        with mock.patch(
            "data_juicer.core.optimizer.default_optimizer.fuse_operators", return_value=fused_ops
        ) as m_fuse:
            out = DefaultPlanOptimizer().optimize(dataset, ops, ctx)

        adapter.probe_small_batch.assert_called_once_with(dataset, ops)
        m_fuse.assert_called_once_with(
            ops,
            {"op1": 1.0},
            mapper_fusion=True,
            mapper_fusion_vram_limit=0.9,
        )
        adapter.adapt_workloads.assert_called_once_with(dataset, fused_ops)
        self.assertEqual(out, fused_ops)
        self.assertEqual(out[0].batch_size, 64)

    def test_ray_executor_runs_fusion_and_defers_auto_parallelism(self):
        ops = [_DummyOp("op1"), _DummyOp("op2")]
        cfg = SimpleNamespace(
            op_fusion=True,
            fusion_strategy="greedy",
            mapper_fusion=False,
            mapper_fusion_vram_limit=0.8,
            auto_op_parallelism=True,
        )
        ctx = PlanOptimizationContext(cfg=cfg, executor_type="ray")

        with (
            mock.patch("data_juicer.core.optimizer.default_optimizer.fuse_operators", return_value=ops) as m_fuse,
            mock.patch("data_juicer.utils.process_utils.calculate_ray_np") as m_calc,
        ):
            out = DefaultPlanOptimizer().optimize(object(), ops, ctx)

        m_fuse.assert_called_once_with(ops, None, mapper_fusion=False, mapper_fusion_vram_limit=0.8)
        # Parallelism resolution is intentionally deferred until the final operator list is ready.
        m_calc.assert_not_called()
        self.assertEqual(out, ops)

    def test_composite_optimizer_with_default_and_appended_gpu_op_avoids_resource_error(self):
        """Allocate both GPU actors together after the plugin appends the second actor."""
        from data_juicer.ops.base_op import Mapper
        from data_juicer.utils.process_utils import calculate_ray_np

        class _FakeGpuMapper(Mapper):
            _accelerator = "cuda"

            def __init__(self, name):
                super().__init__(accelerator="cuda", num_gpus=1, num_cpus=1, auto_op_parallelism=True)
                self._name = name

            def process_single(self, sample):
                return sample

        gpu_a = _FakeGpuMapper("gpu_op_a")
        gpu_b = _FakeGpuMapper("gpu_op_b")

        class _CompositeGpuOptimizer(PlanOptimizer):
            def optimize(self, dataset, operators, context):
                ops = DefaultPlanOptimizer().optimize(dataset, operators, context)
                return [*ops, gpu_b]

        PLAN_OPTIMIZERS.register_module("_test_composite_gpu_opt", module_cls=_CompositeGpuOptimizer)
        try:
            cfg = SimpleNamespace(
                plan_optimizer="_test_composite_gpu_opt",
                op_fusion=False,
                auto_op_parallelism=True,
            )
            ctx = PlanOptimizationContext(cfg=cfg, executor_type="ray")
            final_ops = optimize_plan(cfg, SimpleNamespace(), [gpu_a], ctx)

            self.assertEqual(gpu_a.num_proc, -1)
            self.assertEqual(gpu_b.num_proc, -1)

            with (
                mock.patch("data_juicer.utils.resource_utils.is_cuda_available", return_value=True),
                mock.patch("data_juicer.ops.base_op.is_cuda_available", return_value=True),
                mock.patch("data_juicer.utils.ray_utils.ray_cpu_count", return_value=8),
                mock.patch("data_juicer.utils.ray_utils.ray_gpu_count", return_value=2),
                mock.patch("data_juicer.utils.ray_utils.ray_available_memories", return_value=[64 * 1024]),
            ):
                calculate_ray_np(final_ops)

            self.assertEqual(gpu_a.num_proc, (1, 2))
            self.assertEqual(gpu_b.num_proc, (1, 2))
        finally:
            PLAN_OPTIMIZERS.modules.pop("_test_composite_gpu_opt", None)

    def test_unhashable_custom_op_and_fingerprint_unchanged(self):
        """An OP subclass implementing __eq__ (making __hash__ = None) must work cleanly
        and keep its fingerprint untouched by DefaultPlanOptimizer.
        """
        from data_juicer.ops.mapper.whitespace_normalization_mapper import (
            WhitespaceNormalizationMapper,
        )

        class _UnhashableMapper(WhitespaceNormalizationMapper):
            def __eq__(self, other):
                return isinstance(other, _UnhashableMapper) and self._name == other._name

        op = _UnhashableMapper(auto_op_parallelism=True)
        with self.assertRaises(TypeError):
            hash(op)
        fp_before = op._fingerprint_bytes()
        cfg = SimpleNamespace(op_fusion=False, auto_op_parallelism=True)
        ctx = PlanOptimizationContext(cfg=cfg, executor_type="ray")
        out_ops = optimize_plan(cfg, SimpleNamespace(), [op], ctx)
        self.assertEqual(out_ops, [op])
        self.assertEqual(op._fingerprint_bytes(), fp_before)

    def test_default_optimizer_handles_empty_ops_and_dict_or_none_cfg(self):
        self.assertEqual(
            DefaultPlanOptimizer().optimize(None, [], PlanOptimizationContext(cfg=None, executor_type="default")),
            [],
        )
        op = _DummyOp("a")
        out = DefaultPlanOptimizer().optimize(
            None, [op], PlanOptimizationContext(cfg={"op_fusion": False}, executor_type="default")
        )
        self.assertEqual(out, [op])


class RayUtilsPyModulesTest(unittest.TestCase):
    def test_initialize_ray_merges_custom_op_and_plan_optimizer_paths(self):
        from data_juicer.utils import ray_utils

        fake_ray = mock.MagicMock()
        fake_ray.is_initialized.return_value = False
        cfg = SimpleNamespace(
            ray_address="local",
            get=lambda k, d=None: {
                "custom_operator_paths": ["/path/a.py", "/path/shared.py"],
                "plan_optimizer_paths": ["/path/shared.py", "/path/opt_pkg"],
            }.get(k, d),
        )
        with mock.patch.object(ray_utils, "ray", fake_ray):
            ray_utils.initialize_ray(cfg, force=True)

        fake_ray.init.assert_called_once()
        _, kwargs = fake_ray.init.call_args
        self.assertEqual(
            kwargs["runtime_env"]["py_modules"],
            ["/path/a.py", "/path/shared.py", "/path/opt_pkg"],
        )

    def test_initialize_ray_warns_when_already_initialized_without_py_modules(self):
        from data_juicer.utils import ray_utils

        fake_ray = mock.MagicMock()
        fake_ray.is_initialized.return_value = True
        cfg = SimpleNamespace(
            ray_address="local",
            plan_optimizer_paths=["/path/unattached_opt_pkg"],
        )
        prev_mods = set(ray_utils._INITIALIZED_PY_MODULES)
        ray_utils._INITIALIZED_PY_MODULES.clear()
        try:
            with (
                mock.patch.object(ray_utils, "ray", fake_ray),
                mock.patch.object(ray_utils.logger, "warning") as m_warn,
            ):
                ray_utils.initialize_ray(cfg, force=False)

            m_warn.assert_called_once()
            self.assertIn("already initialized", m_warn.call_args[0][0])
            fake_ray.init.assert_not_called()
        finally:
            ray_utils._INITIALIZED_PY_MODULES.clear()
            ray_utils._INITIALIZED_PY_MODULES.update(prev_mods)

    def test_ray_executor_default_cfg_passes_self_cfg_to_initialize_ray(self):
        """Calling RayExecutor() with cfg=None must pass resolved self.cfg (not None) to initialize_ray."""
        from data_juicer.core.executor.ray_executor import RayExecutor

        resolved_cfg = SimpleNamespace(
            work_dir="/tmp/ray_exec_none_cfg_test",
            export_path="/tmp/ray_exec_none_cfg_test/out.parquet",
            export_type="parquet",
            export_shard_size=0,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            encrypt_before_export=False,
            encryption_key_path=None,
            ray_address="local",
            plan_optimizer_paths=["/path/from_init_configs"],
            open_tracer=False,
            min_common_dep_num_to_combine=-1,
            event_logging=SimpleNamespace(enabled=False),
            get=lambda k, d=None: getattr(resolved_cfg, k, d),
        )
        fake_ray = mock.MagicMock()
        fake_ray.get_runtime_context.return_value.get_job_id.return_value = "job_123"

        with (
            mock.patch("data_juicer.core.executor.base.init_configs", return_value=resolved_cfg),
            mock.patch("data_juicer.utils.ray_utils.initialize_ray") as m_init_ray,
            mock.patch("data_juicer.core.executor.ray_executor.ray", fake_ray),
            mock.patch("data_juicer.core.executor.ray_executor.DatasetBuilder"),
            mock.patch("data_juicer.core.executor.ray_executor.RayExporter"),
            mock.patch("data_juicer.core.executor.ray_executor.EventLoggingMixin.__init__", return_value=None),
            mock.patch("data_juicer.core.executor.ray_executor.DAGExecutionMixin.__init__", return_value=None),
        ):
            RayExecutor(cfg=None)

        m_init_ray.assert_called_once_with(cfg=resolved_cfg, force=True)


class _TestFusedPipelineOp:
    """Factory helper building a real Data-Juicer composite batched Mapper OP."""

    @staticmethod
    def build(ops, batch_size=8, num_proc=None):
        from data_juicer.ops.base_op import Filter, Mapper
        from data_juicer.utils.constant import Fields

        class _CompositeFusedOp(Mapper):
            _batched_op = True

            def __init__(self, sub_ops, **kwargs):
                super().__init__(**kwargs)
                self.sub_ops = sub_ops

            def process_batched(self, samples):
                if not samples:
                    return samples
                batch = dict(samples)
                for op in self.sub_ops:
                    n = len(next(iter(batch.values()))) if batch else 0
                    if n == 0:
                        return batch
                    if isinstance(op, Filter):
                        if Fields.stats not in batch:
                            batch[Fields.stats] = [{} for _ in range(n)]
                        batch = op.compute_stats_batched(batch)
                        flags = list(op.process_batched(batch))
                        batch = {k: [v[i] for i, keep in enumerate(flags) if keep] for k, v in batch.items()}
                    else:
                        batch = op.process_batched(batch)
                return batch

        kwargs = {"batch_size": batch_size, "auto_op_parallelism": False}
        if num_proc is not None:
            kwargs["num_proc"] = num_proc
        return _CompositeFusedOp(list(ops), **kwargs)


class _E2EReorderAndFuseOptimizer(PlanOptimizer):
    """Test optimizer that reorders Filters, fuses Mapper+Filters, and tunes batch_size."""

    invocations = 0
    last_ops = None

    def optimize(self, dataset, operators, context):
        from data_juicer.ops.base_op import Filter

        _E2EReorderAndFuseOptimizer.invocations += 1
        mappers = [op for op in operators if not isinstance(op, Filter)]
        filters = list(reversed([op for op in operators if isinstance(op, Filter)]))
        fused = _TestFusedPipelineOp.build(
            mappers + filters,
            batch_size=self.config.get("batch_size", 8),
            num_proc=self.config.get("num_proc"),
        )
        _E2EReorderAndFuseOptimizer.last_ops = [fused]
        return [fused]


def _write_sample_jsonl(path):
    records = [
        {"text": "  Hello   world, this is a clean English sentence.  "},
        {"text": "short"},
        {"text": "!!!@@@###$$$%%%^^^&&&***((()))"},
        {"text": "Data Juicer executes   modular   preprocessing pipelines."},
        {"text": "   Another valid   sample with   multiple   spaces!   "},
        {"text": "x" * 120},
        {"text": "1234567890 ??? ### !!! --- +++"},
        {"text": "Clean   text   for   reordering   and   fusion   check."},
    ]
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")


class PlanOptimizerEndToEndCorrectnessTest(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmpdir.cleanup)
        self.input_path = os.path.join(self.tmpdir.name, "input.jsonl")
        _write_sample_jsonl(self.input_path)
        _E2EReorderAndFuseOptimizer.invocations = 0
        _E2EReorderAndFuseOptimizer.last_ops = None

    def tearDown(self):
        for key in list(PLAN_OPTIMIZERS.modules.keys()):
            if key.startswith("_test_"):
                PLAN_OPTIMIZERS.modules.pop(key, None)

    def _base_cfg_dict(self, export_path, work_dir, executor_type="default", extra=None):
        cfg = {
            "project_name": "test_plan_opt_e2e",
            "dataset_path": self.input_path,
            "export_path": export_path,
            "work_dir": work_dir,
            "executor_type": executor_type,
            "np": 1,
            "use_cache": False,
            "open_tracer": False,
            "op_fusion": False,
            "auto_op_parallelism": False,
            "process": [
                {"whitespace_normalization_mapper": {}},
                {"alphanumeric_filter": {"tokenization": False, "min_ratio": 0.6}},
                {"text_length_filter": {"min_len": 15, "max_len": 90}},
            ],
        }
        if extra:
            cfg.update(extra)
        return cfg

    def _init_cfg_from_dict(self, name, cfg_dict):

        yaml_path = os.path.join(self.tmpdir.name, f"{name}.yaml")
        with open(yaml_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(cfg_dict, f, sort_keys=False)
        # Process-wide log sinks would outlive this test's temporary work directory.
        with mock.patch("data_juicer.config.config.setup_logger"):
            return init_configs(["--config", yaml_path])

    def _read_jsonl_texts(self, path):
        with open(path, encoding="utf-8") as f:
            return sorted(json.loads(line)["text"] for line in f if line.strip())

    def test_custom_plan_optimizer_auto_disables_default_use_checkpoint(self):
        PLAN_OPTIMIZERS.register_module("_test_ckpt_opt", module_cls=_CustomReorderingOptimizer)

        default_cfg = self._init_cfg_from_dict(
            "ckpt_default",
            self._base_cfg_dict(
                os.path.join(self.tmpdir.name, "ckpt_default.jsonl"),
                os.path.join(self.tmpdir.name, "ckpt_default_work"),
                extra={"use_checkpoint": True, "op_fusion": False},
            ),
        )
        self.assertTrue(default_cfg.use_checkpoint)

        custom_cfg = self._init_cfg_from_dict(
            "ckpt_custom",
            self._base_cfg_dict(
                os.path.join(self.tmpdir.name, "ckpt_custom.jsonl"),
                os.path.join(self.tmpdir.name, "ckpt_custom_work"),
                extra={"use_checkpoint": True, "op_fusion": False, "plan_optimizer": "_test_ckpt_opt"},
            ),
        )
        self.assertFalse(custom_cfg.use_checkpoint)

    def test_unresolved_ray_parallelism_rejected_only_when_disabled(self):
        from data_juicer.ops.mapper.punctuation_normalization_mapper import (
            PunctuationNormalizationMapper,
        )

        PLAN_OPTIMIZERS.register_module("_test_reverse", module_cls=_CustomReorderingOptimizer)
        cfg = {"plan_optimizer": "_test_reverse", "auto_op_parallelism": False}
        for executor_type in ("ray", "ray_partitioned"):
            context = PlanOptimizationContext(cfg=cfg, executor_type=executor_type)
            op = PunctuationNormalizationMapper()
            # Plan optimization itself only validates the List[OP] SPI contract.
            optimized = optimize_plan(cfg, None, [op], context)
            self.assertEqual(optimized, [op])
            # Framework execution validation enforces Ray parallelism invariants.
            with self.assertRaisesRegex(ValueError, "num_proc=-1"):
                validate_execution_plan(cfg, optimized, executor_type)
            validate_execution_plan({**cfg, "auto_op_parallelism": True}, optimized, executor_type)
            op.num_proc = 2
            validate_execution_plan(cfg, optimized, executor_type)

    def test_default_executor_lifecycle_builds_dag_from_optimized_plan_and_validates_after_optimization(self):
        from data_juicer.core import DefaultExecutor
        from data_juicer.core.preflight import PipelineRuntimeError
        from data_juicer.ops.mapper.punctuation_normalization_mapper import (
            PunctuationNormalizationMapper,
        )

        PLAN_OPTIMIZERS.register_module("_test_e2e_reorder_fuse", module_cls=_E2EReorderAndFuseOptimizer)
        opt_out = os.path.join(self.tmpdir.name, "dag_opt_out.jsonl")
        opt_cfg = self._init_cfg_from_dict(
            "dag_opt",
            self._base_cfg_dict(
                opt_out,
                os.path.join(self.tmpdir.name, "dag_opt_work"),
                extra={
                    "use_dag": True,
                    "plan_optimizer": "_test_e2e_reorder_fuse",
                    "plan_optimizer_config": {"batch_size": 4},
                },
            ),
        )
        executor = DefaultExecutor(opt_cfg)
        executor.run()

        self.assertIsNotNone(executor.pipeline_dag)
        self.assertEqual(len(executor.pipeline_dag.nodes), 1)
        [node] = executor.pipeline_dag.nodes.values()
        self.assertEqual(node["operation_name"], _E2EReorderAndFuseOptimizer.last_ops[0]._name)
        self.assertEqual(node["status"], "completed")

        class _BadKeyOptimizer(PlanOptimizer):
            def optimize(self, dataset, operators, context):
                return [PunctuationNormalizationMapper(text_key="missing_col_xyz")]

        PLAN_OPTIMIZERS.register_module("_test_bad_key_opt", module_cls=_BadKeyOptimizer)
        bad_cfg = self._init_cfg_from_dict(
            "dag_bad",
            self._base_cfg_dict(
                os.path.join(self.tmpdir.name, "dag_bad_out.jsonl"),
                os.path.join(self.tmpdir.name, "dag_bad_work"),
                extra={
                    "use_dag": True,
                    "strict_preflight": True,
                    "plan_optimizer": "_test_bad_key_opt",
                },
            ),
        )
        bad_executor = DefaultExecutor(bad_cfg)
        with self.assertRaises(PipelineRuntimeError):
            bad_executor.run()
        self.assertFalse(bad_executor.dag_initialized)

    def test_ray_executor_lifecycle_order_and_validation_before_dag(self):
        from data_juicer.core.executor.ray_executor import RayExecutor
        from data_juicer.ops.mapper.punctuation_normalization_mapper import (
            PunctuationNormalizationMapper,
        )
        from data_juicer.ops.mapper.whitespace_normalization_mapper import (
            WhitespaceNormalizationMapper,
        )

        op_a = WhitespaceNormalizationMapper(auto_op_parallelism=True)
        op_b = PunctuationNormalizationMapper(auto_op_parallelism=True)
        events = []
        dag_ops_seen = []
        auto_proc_during_process = []

        executor = RayExecutor.__new__(RayExecutor)
        executor.executor_type = "ray"
        executor.work_dir = self.tmpdir.name
        executor.tmp_dir = os.path.join(self.tmpdir.name, "ray_lifecycle_tmp")
        executor.cfg = SimpleNamespace(
            executor_type="ray",
            process=[],
            strict_preflight=True,
            auto_op_parallelism=True,
            elastic_juicer_adaptive_batching=False,
            op_fusion=False,
            plan_optimizer="default",
            plan_optimizer_paths=None,
            plan_optimizer_config=None,
        )
        executor.op_env_manager = None
        executor.tracer = None
        executor.pipeline_dag = None
        executor.exporter = mock.MagicMock()

        from data_juicer.core.data.ray_dataset import RayDataset

        class _FakeRayDataset(RayDataset):
            def __init__(self):
                self._auto_proc = True
                self.data = mock.MagicMock()
                self.data.columns.return_value = ["text"]
                self.data.count.return_value = 2
                self.data.materialize.return_value = self.data

            def schema(self):
                return SimpleNamespace(columns=["text"])

            def process_prepared(self, ops, tracer=None):
                events.append("process_prepared")
                auto_proc_during_process.append(self._auto_proc)
                return self

        fake_ds = _FakeRayDataset()
        executor.datasetbuilder = mock.MagicMock()
        executor.datasetbuilder.executor_type = "ray"
        executor.datasetbuilder.load_dataset.return_value = fake_ds

        def _fake_load_ops(*args, **kwargs):
            events.append("load_ops")
            return [op_a, op_b]

        def _fake_optimize(cfg, ds, ops, ctx):
            events.append("optimize_plan")
            return [op_b, op_a]

        def _fake_post_check(ops, schema, cfg):
            events.append("post_instantiation_check")
            self.assertEqual(ops, [op_b, op_a])

        def _fake_validate(cfg, ops, executor_type):
            events.append("validate_execution_plan")
            self.assertEqual(ops, [op_b, op_a])

        def _fake_calc(ops):
            events.append("calculate_ray_np")
            self.assertEqual(ops, [op_b, op_a])

        def _fake_init_dag(cfg, ops=None):
            events.append("initialize_dag")
            dag_ops_seen.append(list(ops))

        def _fake_log_start(job_config, total_partitions):
            self.assertEqual(total_partitions, 1)
            self.assertEqual(job_config["operator_count"], 2)
            events.append("log_job_start")

        with (
            mock.patch("data_juicer.core.preflight.pre_instantiation_check"),
            mock.patch("data_juicer.core.executor.ray_executor.load_ops", side_effect=_fake_load_ops),
            mock.patch("data_juicer.core.executor.ray_executor.optimize_plan", side_effect=_fake_optimize),
            mock.patch("data_juicer.core.preflight.post_instantiation_check", side_effect=_fake_post_check),
            mock.patch("data_juicer.core.executor.ray_executor.validate_execution_plan", side_effect=_fake_validate),
            mock.patch("data_juicer.utils.process_utils.calculate_ray_np", side_effect=_fake_calc),
            mock.patch.object(executor, "_initialize_dag_execution", side_effect=_fake_init_dag),
            mock.patch.object(executor, "log_job_start", side_effect=_fake_log_start),
        ):
            executor._run_pipeline(None, skip_export=True, skip_return=True, session=None)
            ordinary_events = events.copy()
            events.clear()
            session = mock.Mock()
            op_b.converge_after = True
            executor._run_pipeline(None, skip_export=True, skip_return=True, session=session)
            session.fallback.assert_called_once()
            session.process.assert_not_called()
            self.assertEqual(events, ordinary_events)

        self.assertEqual(
            events,
            [
                "load_ops",
                "optimize_plan",
                "post_instantiation_check",
                "validate_execution_plan",
                "calculate_ray_np",
                "initialize_dag",
                "log_job_start",
                "process_prepared",
            ],
        )
        self.assertEqual(dag_ops_seen, [[op_b, op_a]] * 2)
        self.assertEqual(auto_proc_during_process, [True, True])
        self.assertTrue(fake_ds._auto_proc)

        # Unresolved num_proc=-1 with auto_op_parallelism=False must fail before DAG init.
        executor.cfg.auto_op_parallelism = False
        fake_ds._auto_proc = False
        init_dag_called = []
        with (
            mock.patch("data_juicer.core.preflight.pre_instantiation_check"),
            mock.patch("data_juicer.core.executor.ray_executor.load_ops", return_value=[op_a]),
            mock.patch("data_juicer.core.executor.ray_executor.optimize_plan", return_value=[op_a]),
            mock.patch("data_juicer.core.preflight.post_instantiation_check"),
            mock.patch.object(
                executor, "_initialize_dag_execution", side_effect=lambda *a, **k: init_dag_called.append(True)
            ),
        ):
            with self.assertRaisesRegex(ValueError, "num_proc=-1"):
                executor._run_pipeline(None, skip_export=True, skip_return=True, session=None)
        self.assertEqual(init_dag_called, [])

    def test_partitioned_ray_executor_passes_dataset_and_validates_before_partitioning(self):
        from data_juicer.core.executor.ray_executor_partitioned import (
            PartitionedRayExecutor,
        )
        from data_juicer.ops.mapper.whitespace_normalization_mapper import (
            WhitespaceNormalizationMapper,
        )

        op = WhitespaceNormalizationMapper(auto_op_parallelism=True)
        executor = PartitionedRayExecutor.__new__(PartitionedRayExecutor)
        executor.executor_type = "ray_partitioned"
        executor.cfg = SimpleNamespace(
            executor_type="ray_partitioned",
            process=[],
            strict_preflight=False,
            auto_op_parallelism=False,
            op_fusion=False,
            elastic_juicer_adaptive_batching=False,
            plan_optimizer="default",
            plan_optimizer_paths=None,
            plan_optimizer_config=None,
        )

        dataset = mock.Mock()
        dataset.schema.return_value.columns = ["text"]
        executor.datasetbuilder = mock.Mock()
        executor.datasetbuilder.load_dataset.return_value = dataset
        executor.ckpt_manager = SimpleNamespace(checkpoint_enabled=False)
        executor.partition_mode = "auto"
        executor.num_partitions = 2
        executor.partition_size_cfg = None
        executor.job_id = None
        executor.work_dir = self.tmpdir.name
        executor.pipeline_dag = None
        executor.exporter = mock.Mock()
        executor._log_event = mock.Mock()
        executor._enable_deterministic_execution = mock.Mock()
        executor._start_stage_profiles = mock.Mock()
        executor._start_compute_flow = mock.Mock()
        executor.log_job_start = mock.Mock()
        steps = mock.Mock()
        executor._configure_pre_partition_resources = steps.resources
        executor._configure_auto_partitioning = steps.partition
        executor._initialize_dag_execution = steps.dag
        executor._process_with_simple_partitioning = steps.execute
        final_ops = [op]
        with (
            mock.patch("data_juicer.core.executor.ray_executor_partitioned.load_ops", return_value=[]),
            mock.patch(
                "data_juicer.core.executor.ray_executor_partitioned.optimize_plan", return_value=final_ops
            ) as optimize,
        ):
            with self.assertRaisesRegex(ValueError, "num_proc=-1"):
                executor._process_job(None, False, False, False)
            self.assertIs(optimize.call_args.args[1], dataset)
            self.assertEqual(steps.mock_calls, [])
            op.num_proc = 2
            executor._process_job(None, False, False, False)
        executor.log_job_start.assert_called_once()
        self.assertEqual(executor.log_job_start.call_args.args[0]["operator_count"], 1)
        self.assertEqual(executor.log_job_start.call_args.args[1], 2)
        executor._log_event.assert_not_called()
        self.assertEqual(
            steps.method_calls,
            [
                mock.call.resources(dataset, final_ops),
                mock.call.partition(dataset, final_ops),
                mock.call.dag(executor.cfg, ops=final_ops),
                mock.call.execute(dataset, final_ops),
            ],
        )

    def test_repeated_runs_rebuild_dag(self):
        from data_juicer.core.executor.dag_execution_mixin import DAGExecutionMixin

        executor = DAGExecutionMixin()
        executor.executor_type = "default"
        cfg = SimpleNamespace(work_dir=self.tmpdir.name, use_dag=True)
        ops = [_DummyOp("first"), _DummyOp("second")]
        executor._initialize_dag_execution(cfg, ops)
        executor._initialize_dag_execution(cfg, ops[::-1])
        self.assertEqual([node["operation_name"] for node in executor.pipeline_dag.nodes.values()], ["second", "first"])

    def test_partitioned_checkpoint_requires_matching_custom_plan(self):
        from data_juicer.core.elasticjuicer.stage_identity import (
            assign_stage_identities,
        )
        from data_juicer.core.executor.ray_executor_partitioned import (
            PartitionedRayExecutor,
            PartitioningInfo,
        )

        executor = PartitionedRayExecutor.__new__(PartitionedRayExecutor)
        ops = [_DummyOp("first"), _DummyOp("second")]
        executor.cfg = SimpleNamespace(plan_optimizer="custom", _resolved_stage_identities=assign_stage_identities(ops))
        info = PartitioningInfo(1, 10, pipeline_fingerprint=executor._checkpoint_plan_fingerprint())
        saved = PartitioningInfo.from_dict(info.to_dict())
        executor._validate_checkpoint_plan(saved)
        executor.cfg._resolved_stage_identities = assign_stage_identities(ops[::-1])
        with self.assertRaisesRegex(RuntimeError, "optimized plan"):
            executor._validate_checkpoint_plan(saved)
        legacy = PartitioningInfo.from_dict({"num_partitions": 1, "total_rows": 10})
        with self.assertRaisesRegex(RuntimeError, "fingerprint"):
            executor._validate_checkpoint_plan(legacy)
        executor.cfg.plan_optimizer = "default"
        executor._validate_checkpoint_plan(legacy)

    def test_partitioned_checkpoint_reuse_checks_data_before_plan(self):
        from data_juicer.core.executor.ray_executor_partitioned import (
            PartitionedRayExecutor,
            PartitioningInfo,
        )
        from data_juicer.utils.ckpt_utils import RayCheckpointManager

        executor = PartitionedRayExecutor.__new__(PartitionedRayExecutor)
        executor.cfg = SimpleNamespace(
            plan_optimizer="custom", _resolved_stage_identities={"pipeline_fingerprint": "new"}
        )
        executor.num_partitions = 1
        executor._enable_deterministic_execution = mock.Mock()
        executor._split_into_row_balanced_partitions = mock.Mock(return_value=[mock.Mock()])
        executor._validate_partitions = mock.Mock(return_value=True)
        executor._collect_partition_metadata = mock.Mock(
            return_value=mock.Mock(end_row=1, row_count=1, first_row_hash="a")
        )
        with tempfile.TemporaryDirectory() as tmp:
            executor.ckpt_manager = RayCheckpointManager(tmp)
            old = PartitioningInfo(1, 1)
            executor._save_partitioning_info(old)
            executor._split_dataset_deterministic(None)
            self.assertEqual(executor._load_partitioning_info().pipeline_fingerprint, "new")

            executor._save_partitioning_info(old)
            checkpoint = Path(tmp, "checkpoint_op_0000_partition_0000.parquet")
            checkpoint.touch()
            with self.assertRaisesRegex(RuntimeError, "optimized plan"):
                executor._split_dataset_deterministic(None)
            self.assertTrue(checkpoint.exists())

            Path(executor._get_partitioning_info_path()).unlink()
            with self.assertRaisesRegex(RuntimeError, "without partition metadata"):
                executor._split_dataset_deterministic(None)
            executor._save_partitioning_info(old)
            executor._validate_partitions.return_value = False
            executor._save_partitioning_info = mock.Mock()
            executor._clear_invalid_checkpoints = mock.Mock()
            _, info = executor._split_dataset_deterministic(None)
            executor._clear_invalid_checkpoints.assert_called_once()
            self.assertEqual(info.pipeline_fingerprint, "new")

    def test_e2e_default_executor_custom_optimizer_matches_baseline(self):
        from data_juicer.core import DefaultExecutor

        PLAN_OPTIMIZERS.register_module("_test_e2e_reorder_fuse", module_cls=_E2EReorderAndFuseOptimizer)

        base_out = os.path.join(self.tmpdir.name, "base_out.jsonl")
        base_cfg = self._init_cfg_from_dict(
            "base", self._base_cfg_dict(base_out, os.path.join(self.tmpdir.name, "base_work"))
        )
        DefaultExecutor(base_cfg).run()
        base_texts = self._read_jsonl_texts(base_out)
        self.assertGreater(len(base_texts), 0)
        self.assertLess(len(base_texts), 8)

        opt_out = os.path.join(self.tmpdir.name, "opt_out.jsonl")
        opt_cfg = self._init_cfg_from_dict(
            "opt",
            self._base_cfg_dict(
                opt_out,
                os.path.join(self.tmpdir.name, "opt_work"),
                extra={
                    "plan_optimizer": "_test_e2e_reorder_fuse",
                    "plan_optimizer_config": {"batch_size": 4},
                },
            ),
        )
        DefaultExecutor(opt_cfg).run()
        opt_texts = self._read_jsonl_texts(opt_out)

        self.assertEqual(_E2EReorderAndFuseOptimizer.invocations, 1)
        self.assertEqual(len(_E2EReorderAndFuseOptimizer.last_ops), 1)
        self.assertEqual(_E2EReorderAndFuseOptimizer.last_ops[0].batch_size, 4)
        self.assertEqual(opt_texts, base_texts)

    def test_e2e_default_executor_default_optimizer_with_op_fusion_matches_baseline(self):
        from data_juicer.core import DefaultExecutor

        base_out = os.path.join(self.tmpdir.name, "fusion_base.jsonl")
        base_cfg = self._init_cfg_from_dict(
            "fusion_base", self._base_cfg_dict(base_out, os.path.join(self.tmpdir.name, "fusion_base_work"))
        )
        DefaultExecutor(base_cfg).run()

        fused_out = os.path.join(self.tmpdir.name, "fusion_opt.jsonl")
        fused_cfg = self._init_cfg_from_dict(
            "fusion_opt",
            self._base_cfg_dict(
                fused_out,
                os.path.join(self.tmpdir.name, "fusion_opt_work"),
                extra={"op_fusion": True, "fusion_strategy": "greedy"},
            ),
        )
        DefaultExecutor(fused_cfg).run()

        self.assertEqual(self._read_jsonl_texts(fused_out), self._read_jsonl_texts(base_out))

    @TEST_TAG("ray")
    def test_e2e_ray_executor_custom_optimizer_via_paths_matches_baseline(self):
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor import RayExecutor

        plugin_pkg_name = "_test_ray_e2e_opt_pkg"
        plugin_pkg_dir = os.path.join(self.tmpdir.name, plugin_pkg_name)
        os.makedirs(plugin_pkg_dir, exist_ok=True)
        with open(os.path.join(plugin_pkg_dir, "__init__.py"), "w", encoding="utf-8") as f:
            f.write(
                "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                "from data_juicer.ops.base_op import Filter, Mapper\n"
                "from data_juicer.utils.constant import Fields\n\n"
                "class _RayFusedOp(Mapper):\n"
                "    _batched_op = True\n"
                "    def __init__(self, sub_ops, **kwargs):\n"
                "        super().__init__(**kwargs)\n"
                "        self.sub_ops = sub_ops\n"
                "    def process_batched(self, samples):\n"
                "        if not samples:\n"
                "            return samples\n"
                "        batch = dict(samples)\n"
                "        for op in self.sub_ops:\n"
                "            n = len(next(iter(batch.values()))) if batch else 0\n"
                "            if n == 0:\n"
                "                return batch\n"
                "            if isinstance(op, Filter):\n"
                "                if Fields.stats not in batch:\n"
                "                    batch[Fields.stats] = [{} for _ in range(n)]\n"
                "                batch = op.compute_stats_batched(batch)\n"
                "                flags = list(op.process_batched(batch))\n"
                "                batch = {\n"
                "                    k: [v[i] for i, keep in enumerate(flags) if keep]\n"
                "                    for k, v in batch.items()\n"
                "                }\n"
                "            else:\n"
                "                batch = op.process_batched(batch)\n"
                "        return batch\n\n"
                "@PLAN_OPTIMIZERS.register_module('_test_ray_e2e_opt')\n"
                "class RayE2EOptimizer(PlanOptimizer):\n"
                "    last_fused_op = None\n"
                "    def optimize(self, dataset, operators, context):\n"
                "        mappers = [op for op in operators if not isinstance(op, Filter)]\n"
                "        filters = list(reversed([op for op in operators if isinstance(op, Filter)]))\n"
                "        fused = _RayFusedOp(\n"
                "            mappers + filters,\n"
                "            batch_size=self.config.get('batch_size', 4),\n"
                "            num_proc=self.config.get('num_proc', 2),\n"
                "            num_cpus=1,\n"
                "            auto_op_parallelism=False,\n"
                "        )\n"
                "        RayE2EOptimizer.last_fused_op = fused\n"
                "        return [fused]\n"
            )

        ray.shutdown()
        try:
            # 1. Baseline run with DefaultPlanOptimizer
            base_out = os.path.join(self.tmpdir.name, "ray_base.parquet")
            base_cfg = self._init_cfg_from_dict(
                "ray_base",
                self._base_cfg_dict(
                    base_out,
                    os.path.join(self.tmpdir.name, "ray_base_work"),
                    executor_type="ray",
                    extra={"ray_address": "local", "auto_op_parallelism": True},
                ),
            )
            base_ds = RayExecutor(base_cfg).run(skip_export=True)
            base_texts = sorted(r["text"] for r in base_ds.data.take_all())
            self.assertGreater(len(base_texts), 0)
            ray.shutdown()

            # 2. Custom plugin run: RayExecutor initializes Ray with plan_optimizer_paths -> py_modules
            opt_out = os.path.join(self.tmpdir.name, "ray_opt.parquet")
            opt_cfg = self._init_cfg_from_dict(
                "ray_opt",
                self._base_cfg_dict(
                    opt_out,
                    os.path.join(self.tmpdir.name, "ray_opt_work"),
                    executor_type="ray",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "plan_optimizer": "_test_ray_e2e_opt",
                        "plan_optimizer_paths": [plugin_pkg_dir],
                        "plan_optimizer_config": {"batch_size": 4, "num_proc": 2},
                    },
                ),
            )
            opt_executor = RayExecutor(opt_cfg)
            opt_ds = opt_executor.run(skip_export=True)
            opt_texts = sorted(r["text"] for r in opt_ds.data.take_all())

            mod = sys.modules[plugin_pkg_name]
            self.assertIsNotNone(mod.RayE2EOptimizer.last_fused_op)
            self.assertEqual(mod.RayE2EOptimizer.last_fused_op.num_proc, 2)
            self.assertEqual(mod.RayE2EOptimizer.last_fused_op.batch_size, 4)
            self.assertEqual(opt_texts, base_texts)
            self.assertIsNotNone(opt_executor.pipeline_dag)
            self.assertEqual(len(opt_executor.pipeline_dag.nodes), 1)
            [dag_node] = opt_executor.pipeline_dag.nodes.values()
            self.assertEqual(dag_node["operation_name"], mod.RayE2EOptimizer.last_fused_op._name)
            self.assertEqual(dag_node["status"], "completed")
        finally:
            ray.shutdown()
            sys.modules.pop(plugin_pkg_name, None)
            if self.tmpdir.name in sys.path:
                sys.path.remove(self.tmpdir.name)

    @TEST_TAG("ray")
    def test_e2e_ray_executor_passthrough_optimizer_and_followup_process(self):
        """Resolve Ray parallelism for both the pass-through plan and subsequent process calls."""
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor import RayExecutor
        from data_juicer.ops.mapper.punctuation_normalization_mapper import (
            PunctuationNormalizationMapper,
        )

        class _PassThroughOptimizer(PlanOptimizer):
            def optimize(self, dataset, operators, context):
                return list(operators)

        PLAN_OPTIMIZERS.register_module("_test_ray_passthrough", module_cls=_PassThroughOptimizer)

        ray.shutdown()
        try:
            # 1. DefaultPlanOptimizer run + follow-up out.process([new_mapper])
            base_out = os.path.join(self.tmpdir.name, "ray_followup_base.parquet")
            base_cfg = self._init_cfg_from_dict(
                "ray_followup_base",
                self._base_cfg_dict(
                    base_out,
                    os.path.join(self.tmpdir.name, "ray_followup_base_work"),
                    executor_type="ray",
                    extra={"ray_address": "local", "auto_op_parallelism": True},
                ),
            )
            out_ds = RayExecutor(base_cfg).run(skip_export=True)
            new_mapper = PunctuationNormalizationMapper(auto_op_parallelism=True)
            self.assertEqual(new_mapper.num_proc, -1)
            followup_ds = out_ds.process([new_mapper])
            followup_texts = sorted(r["text"] for r in followup_ds.data.take_all())
            self.assertGreater(len(followup_texts), 0)
            self.assertNotEqual(new_mapper.num_proc, -1)
            ray.shutdown()

            # 2. Pass-through optimizer plugin leaving op.num_proc == -1
            pt_out = os.path.join(self.tmpdir.name, "ray_passthrough.parquet")
            pt_cfg = self._init_cfg_from_dict(
                "ray_passthrough",
                self._base_cfg_dict(
                    pt_out,
                    os.path.join(self.tmpdir.name, "ray_passthrough_work"),
                    executor_type="ray",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "plan_optimizer": "_test_ray_passthrough",
                    },
                ),
            )
            pt_ds = RayExecutor(pt_cfg).run(skip_export=True)
            pt_texts = sorted(r["text"] for r in pt_ds.data.take_all())
            self.assertGreater(len(pt_texts), 0)
        finally:
            ray.shutdown()

    @TEST_TAG("ray")
    def test_e2e_ray_executor_partial_parallelism_tuning(self):
        """A custom optimizer may tune num_proc on a subset of operators while leaving others at -1."""
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor import RayExecutor

        class _PartialTuningOptimizer(PlanOptimizer):
            tuned_ops = None

            def optimize(self, dataset, operators, context):
                ops = list(operators)
                ops[0].num_proc = 2
                _PartialTuningOptimizer.tuned_ops = ops
                return ops

        PLAN_OPTIMIZERS.register_module("_test_ray_partial_tune", module_cls=_PartialTuningOptimizer)
        ray.shutdown()
        try:
            out_path = os.path.join(self.tmpdir.name, "ray_partial.parquet")
            cfg = self._init_cfg_from_dict(
                "ray_partial",
                self._base_cfg_dict(
                    out_path,
                    os.path.join(self.tmpdir.name, "ray_partial_work"),
                    executor_type="ray",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "plan_optimizer": "_test_ray_partial_tune",
                    },
                ),
            )
            ds = RayExecutor(cfg).run(skip_export=True)
            rows = ds.data.take_all()
            self.assertGreater(len(rows), 0)
            self.assertEqual(_PartialTuningOptimizer.tuned_ops[0].num_proc, 2)
            for op in _PartialTuningOptimizer.tuned_ops[1:]:
                self.assertNotEqual(op.num_proc, -1)
        finally:
            ray.shutdown()

    @TEST_TAG("ray")
    def test_e2e_partitioned_ray_executor_custom_optimizer_via_paths(self):
        """PartitionedRayExecutor must attach plan_optimizer_paths before Ray initializes
        so workers can deserialize package-defined composite operators.
        """
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor_partitioned import (
            PartitionedRayExecutor,
        )
        from data_juicer.utils.constant import RAY_JOB_ENV_VAR

        plugin_pkg_name = "_test_part_ray_e2e_opt_pkg"
        plugin_pkg_dir = os.path.join(self.tmpdir.name, plugin_pkg_name)
        os.makedirs(plugin_pkg_dir, exist_ok=True)
        with open(os.path.join(plugin_pkg_dir, "__init__.py"), "w", encoding="utf-8") as f:
            f.write(
                "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                "from data_juicer.ops.base_op import Filter, Mapper\n"
                "from data_juicer.utils.constant import Fields\n\n"
                "class _PartitionedFusedOp(Mapper):\n"
                "    _batched_op = True\n"
                "    def __init__(self, sub_ops, **kwargs):\n"
                "        super().__init__(**kwargs)\n"
                "        self.sub_ops = sub_ops\n"
                "    def process_batched(self, samples):\n"
                "        if not samples:\n"
                "            return samples\n"
                "        batch = dict(samples)\n"
                "        for op in self.sub_ops:\n"
                "            n = len(next(iter(batch.values()))) if batch else 0\n"
                "            if n == 0:\n"
                "                return batch\n"
                "            if isinstance(op, Filter):\n"
                "                if Fields.stats not in batch:\n"
                "                    batch[Fields.stats] = [{} for _ in range(n)]\n"
                "                batch = op.compute_stats_batched(batch)\n"
                "                flags = list(op.process_batched(batch))\n"
                "                batch = {\n"
                "                    k: [v[i] for i, keep in enumerate(flags) if keep]\n"
                "                    for k, v in batch.items()\n"
                "                }\n"
                "            else:\n"
                "                batch = op.process_batched(batch)\n"
                "        return batch\n\n"
                "@PLAN_OPTIMIZERS.register_module('_test_part_ray_e2e_opt')\n"
                "class PartitionedRayE2EOptimizer(PlanOptimizer):\n"
                "    def optimize(self, dataset, operators, context):\n"
                "        mappers = [op for op in operators if not isinstance(op, Filter)]\n"
                "        filters = list(reversed([op for op in operators if isinstance(op, Filter)]))\n"
                "        fused = _PartitionedFusedOp(\n"
                "            mappers + filters,\n"
                "            batch_size=4,\n"
                "            num_proc=1,\n"
                "            num_cpus=1,\n"
                "            auto_op_parallelism=False,\n"
                "        )\n"
                "        return [fused]\n"
            )

        prev_ray_env = os.environ.pop(RAY_JOB_ENV_VAR, None)
        ray.shutdown()
        try:
            # 1. Baseline partitioned run
            base_out = os.path.join(self.tmpdir.name, "part_base.jsonl")
            base_cfg = self._init_cfg_from_dict(
                "part_base",
                self._base_cfg_dict(
                    base_out,
                    os.path.join(self.tmpdir.name, "part_base_work"),
                    executor_type="ray_partitioned",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "partition": {"mode": "manual", "num_of_partitions": 2},
                    },
                ),
            )
            base_ds = PartitionedRayExecutor(base_cfg).run()
            base_texts = sorted(r["text"] for r in base_ds.data.take_all())
            self.assertGreater(len(base_texts), 0)
            ray.shutdown()

            # 2. Custom plugin package via plan_optimizer_paths on a fresh Ray session
            opt_out = os.path.join(self.tmpdir.name, "part_opt.jsonl")
            opt_cfg = self._init_cfg_from_dict(
                "part_opt",
                self._base_cfg_dict(
                    opt_out,
                    os.path.join(self.tmpdir.name, "part_opt_work"),
                    executor_type="ray_partitioned",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "partition": {"mode": "manual", "num_of_partitions": 2},
                        "checkpoint": {"enabled": True, "strategy": "every_op"},
                        "plan_optimizer": "_test_part_ray_e2e_opt",
                        "plan_optimizer_paths": [plugin_pkg_dir],
                    },
                ),
            )
            opt_executor = PartitionedRayExecutor(opt_cfg)
            opt_ds = opt_executor.run()
            opt_texts = sorted(r["text"] for r in opt_ds.data.take_all())
            self.assertEqual(opt_texts, base_texts)
            self.assertIsNotNone(opt_executor.pipeline_dag)
            saved = opt_executor._load_partitioning_info()
            self.assertTrue(saved.pipeline_fingerprint)
            opt_executor._validate_checkpoint_plan(saved)
            # 1 fused operator across 2 partitions -> 2 DAG nodes (not 3 ops * 2 = 6)
            self.assertEqual(len(opt_executor.pipeline_dag.nodes), 2)
            self.assertTrue(all(n["status"] == "completed" for n in opt_executor.pipeline_dag.nodes.values()))
        finally:
            ray.shutdown()
            if prev_ray_env is not None:
                os.environ[RAY_JOB_ENV_VAR] = prev_ray_env
            sys.modules.pop(plugin_pkg_name, None)
            if self.tmpdir.name in sys.path:
                sys.path.remove(self.tmpdir.name)

    @TEST_TAG("ray")
    def test_e2e_ray_executor_default_optimizer_with_op_fusion_no_double_calc(self):
        """DefaultPlanOptimizer with op_fusion=True on RayExecutor must match baseline
        and invoke calculate_ray_np only once (not redundantly inside RayDataset.process).
        """
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor import RayExecutor
        from data_juicer.utils import process_utils

        ray.shutdown()
        try:
            base_out = os.path.join(self.tmpdir.name, "ray_fusion_base.parquet")
            base_cfg = self._init_cfg_from_dict(
                "ray_fusion_base",
                self._base_cfg_dict(
                    base_out,
                    os.path.join(self.tmpdir.name, "ray_fusion_base_work"),
                    executor_type="ray",
                    extra={"ray_address": "local", "auto_op_parallelism": True, "op_fusion": False},
                ),
            )
            base_ds = RayExecutor(base_cfg).run(skip_export=True)
            base_texts = sorted(r["text"] for r in base_ds.data.take_all())
            ray.shutdown()

            fused_out = os.path.join(self.tmpdir.name, "ray_fusion_opt.parquet")
            fused_cfg = self._init_cfg_from_dict(
                "ray_fusion_opt",
                self._base_cfg_dict(
                    fused_out,
                    os.path.join(self.tmpdir.name, "ray_fusion_opt_work"),
                    executor_type="ray",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "op_fusion": True,
                        "fusion_strategy": "greedy",
                    },
                ),
            )
            with mock.patch(
                "data_juicer.utils.process_utils.calculate_ray_np", wraps=process_utils.calculate_ray_np
            ) as spy_calc:
                fused_ds = RayExecutor(fused_cfg).run(skip_export=True)
                fused_texts = sorted(r["text"] for r in fused_ds.data.take_all())

            self.assertEqual(fused_texts, base_texts)
            self.assertEqual(spy_calc.call_count, 1)
        finally:
            ray.shutdown()

    @TEST_TAG("ray")
    def test_e2e_partitioned_ray_executor_with_compute_flow_and_plan_optimizer_paths(self):
        """PartitionedRayExecutor with Compute Flow enabled must also ship plan_optimizer_paths
        to Ray workers on initial Ray startup.
        """
        try:
            import ray
        except ImportError:
            self.skipTest("ray is not installed")

        from data_juicer.core.executor.ray_executor_partitioned import (
            PartitionedRayExecutor,
        )
        from data_juicer.utils.constant import RAY_JOB_ENV_VAR

        plugin_pkg_name = "_test_part_cf_e2e_opt_pkg"
        plugin_pkg_dir = os.path.join(self.tmpdir.name, plugin_pkg_name)
        os.makedirs(plugin_pkg_dir, exist_ok=True)
        with open(os.path.join(plugin_pkg_dir, "__init__.py"), "w", encoding="utf-8") as f:
            f.write(
                "from data_juicer.core.optimizer import PLAN_OPTIMIZERS, PlanOptimizer\n"
                "from data_juicer.ops.base_op import Mapper\n\n"
                "class _TaggingMapper(Mapper):\n"
                "    _batched_op = True\n"
                "    def process_batched(self, samples):\n"
                "        return samples\n\n"
                "@PLAN_OPTIMIZERS.register_module('_test_part_cf_e2e_opt')\n"
                "class PartitionedCFOptimizer(PlanOptimizer):\n"
                "    def optimize(self, dataset, operators, context):\n"
                "        return [_TaggingMapper(num_proc=1, num_cpus=1, auto_op_parallelism=False), *operators]\n"
            )

        prev_ray_env = os.environ.pop(RAY_JOB_ENV_VAR, None)
        ray.shutdown()
        try:
            cf_out = os.path.join(self.tmpdir.name, "part_cf_opt.jsonl")
            cf_cfg = self._init_cfg_from_dict(
                "part_cf_opt",
                self._base_cfg_dict(
                    cf_out,
                    os.path.join(self.tmpdir.name, "part_cf_opt_work"),
                    executor_type="ray_partitioned",
                    extra={
                        "ray_address": "local",
                        "auto_op_parallelism": True,
                        "partition": {"mode": "manual", "num_of_partitions": 2},
                        "compute_flow": {"enabled": True},
                        "checkpoint": {"strategy": "disabled"},
                        "plan_optimizer": "_test_part_cf_e2e_opt",
                        "plan_optimizer_paths": [plugin_pkg_dir],
                    },
                ),
            )
            cf_ds = PartitionedRayExecutor(cf_cfg).run()
            cf_texts = sorted(r["text"] for r in cf_ds.data.take_all())
            self.assertGreater(len(cf_texts), 0)
        finally:
            ray.shutdown()
            if prev_ray_env is not None:
                os.environ[RAY_JOB_ENV_VAR] = prev_ray_env
            sys.modules.pop(plugin_pkg_name, None)
            if self.tmpdir.name in sys.path:
                sys.path.remove(self.tmpdir.name)


if __name__ == "__main__":
    unittest.main()
