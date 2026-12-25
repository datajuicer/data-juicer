"""Unit tests for the pluggable PlanOptimizer SPI, DefaultPlanOptimizer, and Ray py_modules wiring."""

import json
import os
import sys
import tempfile
import unittest

import yaml
from types import SimpleNamespace
from unittest import mock

from data_juicer.config import init_configs
from data_juicer.core.optimizer import (
    PLAN_OPTIMIZER_ENTRY_POINT_GROUP,
    PLAN_OPTIMIZERS,
    DefaultPlanOptimizer,
    PlanOptimizationContext,
    PlanOptimizer,
    load_plan_optimizer_paths,
    load_plan_optimizer_plugins,
    resolve_plan_optimizer,
)


def _make_ep(name, load_return=None, load_side_effect=None):
    ep = mock.MagicMock()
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

    def test_ray_executor_runs_fusion_and_auto_parallelism(self):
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
        m_calc.assert_called_once_with(ops)
        self.assertEqual(out, ops)

    def test_ray_executor_respects_skip_auto_parallelism(self):
        ops = [_DummyOp("op1")]
        cfg = SimpleNamespace(op_fusion=False, auto_op_parallelism=True)
        ctx = PlanOptimizationContext(cfg=cfg, executor_type="ray", extra={"skip_auto_parallelism": True})

        with mock.patch("data_juicer.utils.process_utils.calculate_ray_np") as m_calc:
            DefaultPlanOptimizer().optimize(object(), ops, ctx)

        m_calc.assert_not_called()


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
        return init_configs(["--config", yaml_path])

    def _read_jsonl_texts(self, path):
        with open(path, encoding="utf-8") as f:
            return sorted(json.loads(line)["text"] for line in f if line.strip())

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
            opt_ds = RayExecutor(opt_cfg).run(skip_export=True)
            opt_texts = sorted(r["text"] for r in opt_ds.data.take_all())

            mod = sys.modules[plugin_pkg_name]
            self.assertIsNotNone(mod.RayE2EOptimizer.last_fused_op)
            self.assertEqual(mod.RayE2EOptimizer.last_fused_op.num_proc, 2)
            self.assertEqual(mod.RayE2EOptimizer.last_fused_op.batch_size, 4)
            self.assertEqual(opt_texts, base_texts)
        finally:
            ray.shutdown()
            sys.modules.pop(plugin_pkg_name, None)
            if self.tmpdir.name in sys.path:
                sys.path.remove(self.tmpdir.name)

if __name__ == "__main__":
    unittest.main()
