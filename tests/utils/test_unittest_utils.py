import runpy
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import data_juicer.utils.unittest_utils as unittest_utils
from data_juicer.utils.unittest_utils import TEST_TAG, skip_if_from_fork


class SkipIfFromForkTest(unittest.TestCase):
    def setUp(self):
        self._from_fork = unittest_utils.FROM_FORK

    def tearDown(self):
        unittest_utils.set_from_fork_flag(self._from_fork)

    def test_class_decorator_preserves_testcase_discovery(self):
        @skip_if_from_fork("skip")
        class DecoratedCase(unittest.TestCase):
            def test_example(self):
                pass

        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecoratedCase)

        self.assertTrue(isinstance(DecoratedCase, type))
        self.assertTrue(issubclass(DecoratedCase, unittest.TestCase))
        self.assertEqual(suite.countTestCases(), 1)

    def test_class_decorator_skips_before_class_setup_when_from_fork(self):
        calls = []

        @skip_if_from_fork("skip")
        class DecoratedCase(unittest.TestCase):
            @classmethod
            def setUpClass(cls):
                calls.append("setUpClass")

            def test_example(self):
                calls.append("test_example")

        unittest_utils.set_from_fork_flag(True)
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(DecoratedCase)
        result = unittest.TestResult()
        suite.run(result)

        self.assertEqual(calls, [])
        self.assertEqual(len(result.skipped), 1)
        self.assertEqual(result.failures, [])
        self.assertEqual(result.errors, [])

    def test_method_decorator_preserves_test_tags(self):
        @skip_if_from_fork("skip")
        @TEST_TAG("ray")
        def tagged_test():
            pass

        self.assertEqual(tagged_test.__test_tags__, ("ray",))


class PartialTestSelectionTest(unittest.TestCase):
    def test_operator_and_test_changes_stay_local(self):
        baseline = ["tests/config/test_config.py"]
        for path, expected in (
            ("docs/Operators.md", []),
            (
                "data_juicer/ops/filter/special_characters_filter.py",
                ["tests/ops/filter/test_special_characters_filter.py"],
            ),
            ("tests/core/executor/test_probe_timeouts.py", ["tests/core/executor/test_probe_timeouts.py"]),
        ):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                self.assertEqual(unittest_utils.get_partial_test_cases(), baseline + expected)

    def test_core_changes_cover_integration_tests_across_packages(self):
        core = {p.as_posix() for p in Path("tests/core").rglob("test_*.py")}
        self.assertIn("tests/core/elasticjuicer/test_stage_profile_e2e.py", core)
        self.assertIn("tests/core/executor/test_resident_probe.py", core)
        for path in ("data_juicer/core/executor/ray_executor.py", "data_juicer/core/elasticjuicer/compute_flow.py"):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                selected = unittest_utils.get_partial_test_cases()
                self.assertEqual(selected, sorted(core | {"tests/config/test_config.py"}))

    def test_config_changes_add_only_config_and_explicit_execution_tests(self):
        config = {p.as_posix() for p in Path("tests/config").rglob("test_*.py")}
        execution = {
            "tests/core/executor/test_ray_executor.py",
            "tests/core/elasticjuicer/test_ray_compute_flow.py",
        }
        for path, extra in (
            ("data_juicer/config/catalog.py", set()),
            ("data_juicer/config/config_min.yaml", execution),
            ("data_juicer/config/config.py", execution),
        ):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                self.assertEqual(unittest_utils.get_partial_test_cases(), sorted(config | extra))

    def test_shared_ops_add_only_direct_and_explicit_execution_tests(self):
        baseline = {"tests/config/test_config.py"}
        for path, expected in (
            (
                "data_juicer/ops/__init__.py",
                {"tests/ops/test_load_op_plugins.py", "tests/config/test_config_all_params.py"},
            ),
            ("data_juicer/ops/load.py", {"tests/ops/test_load.py"}),
            (
                "data_juicer/ops/base_op.py",
                {
                    "tests/ops/test_base_op.py",
                    "tests/core/executor/test_default_executor.py",
                    *(p.as_posix() for p in Path("tests/core/elasticjuicer").rglob("test_*.py")),
                },
            ),
            (
                "data_juicer/ops/op_fusion.py",
                {
                    "tests/ops/test_op_fusion.py",
                    "tests/ops/test_mapper_fusion.py",
                    "tests/core/executor/test_ray_executor.py",
                },
            ),
        ):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                self.assertEqual(unittest_utils.get_partial_test_cases(), sorted(baseline | expected))

    def test_shared_modules_include_all_elasticjuicer_contracts(self):
        suite = {p.as_posix() for p in Path("tests/core/elasticjuicer").rglob("test_*.py")}
        self.assertIn("tests/core/elasticjuicer/test_ray_adaptive_mapper.py", suite)
        self.assertIn("tests/core/elasticjuicer/test_compute_flow.py", suite)
        for path in ("data_juicer/utils/config_utils.py", "data_juicer/ops/base_op.py"):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                self.assertTrue(suite.issubset(unittest_utils.get_partial_test_cases()))

    def test_operator_registration_keeps_direct_tests_and_checks_registry(self):
        for op in ("mapper/agent_tool_latency_mapper", "filter/special_characters_filter"):
            package, name = op.split("/")
            test = f"tests/ops/{package}/test_{name}.py"
            paths = [f"data_juicer/ops/{package}/__init__.py", f"data_juicer/ops/{op}.py", test]
            with self.subTest(op=op), patch.object(unittest_utils, "get_diff_files", return_value=paths):
                self.assertEqual(
                    unittest_utils.get_partial_test_cases(),
                    ["tests/config/test_config.py", "tests/config/test_config_all_params.py", test],
                )

    def test_unmapped_sources_fall_back_to_full_collection(self):
        # --no-renames reports both the removed path and its replacement.
        for paths in (
            ["data_juicer/utils/no_test_mapping.py"],
            ["data_juicer/removed.py", "tests/test_removed.py"],
            ["data_juicer/ops/filter/old_name.py", "data_juicer/ops/filter/special_characters_filter.py"],
        ):
            with self.subTest(paths=paths), patch.object(unittest_utils, "get_diff_files", return_value=paths):
                self.assertIsNone(unittest_utils.get_partial_test_cases())

    def test_unmapped_non_source_paths_do_not_block_partial_collection(self):
        paths = ["tests/removed_test.py", "pyproject.toml"]
        with patch.object(unittest_utils, "get_diff_files", return_value=paths):
            self.assertEqual(unittest_utils.get_partial_test_cases(), ["tests/config/test_config.py"])

    def test_global_harness_changes_trigger_full_collection(self):
        for path in ("tests/conftest.py", "tests/run.py"):
            with self.subTest(path=path), patch.object(unittest_utils, "get_diff_files", return_value=[path]):
                self.assertIsNone(unittest_utils.get_partial_test_cases())

    def test_ray_fixtures_route_individual_items(self):
        tags = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run.py"))["tags_for_item"]
        item = SimpleNamespace(obj=lambda: None, fixturenames=[], nodeid="example")
        self.assertEqual(tags(item), ("standalone",))
        item.obj = TEST_TAG("standalone", "ray")(item.obj)
        self.assertEqual(tags(item), ("standalone", "ray"))
        item.fixturenames = ["ray_cluster"]
        self.assertEqual(tags(item), ("ray",))
        item.fixturenames = ["isolated_ray_cluster"]
        self.assertEqual(tags(item), ("ray-isolated",))
        item.fixturenames.append("ray_cluster")
        with self.assertRaises(pytest.UsageError):
            tags(item)


class StandaloneShardPlanTest(unittest.TestCase):
    def test_reject_incomplete_overlapping_or_empty_shards(self):
        validate = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run.py"))["validate_shards"]
        cases = ["a.py::a", "b.py::b", "c.py::c"]
        validate({"collected": cases, "shards": [cases[:1], cases[1:]]})
        for shards in ([cases[:1], cases[2:]], [cases[:2], cases[1:]], [[], cases]):
            with self.subTest(shards=shards), self.assertRaises(pytest.UsageError):
                validate({"collected": cases, "shards": shards})

    def test_shards_keep_files_together_and_preserve_every_node(self):
        split = runpy.run_path(str(Path(__file__).resolve().parents[1] / "run.py"))["split_standalone_tests"]
        slow = "tests/ops/mapper/test_slow.py"
        other = "tests/ops/filter/test_other.py"
        config = "tests/config/test_config.py"
        cases = [f"{config}::a", f"{slow}::a", f"{other}::a[param]", f"{slow}::b", f"{config}::b"]
        durations = {slow: 10, other: 8}
        expected = [[cases[1], cases[3]], [cases[0], cases[2], cases[4]]]
        self.assertEqual(split(cases, durations), expected)
        self.assertEqual(split(cases[::-1], durations), [shard[::-1] for shard in expected])


@pytest.mark.parametrize("helper", ["conftest.py", "helpers.py", "__init__.py"])
def test_support_files_select_their_subtree(tmp_path, monkeypatch, helper):
    monkeypatch.chdir(tmp_path)
    Path("tests/ops/mapper").mkdir(parents=True)
    Path("tests/ops/test_local.py").touch()
    Path("tests/ops/mapper/test_nested.py").touch()
    Path("tests/test_unrelated.py").touch()
    changed = Path("tests/ops") / helper
    changed.touch()
    with patch.object(unittest_utils, "get_diff_files", return_value=[changed.as_posix()]):
        assert unittest_utils.get_partial_test_cases() == [
            "tests/config/test_config.py",
            "tests/ops/mapper/test_nested.py",
            "tests/ops/test_local.py",
        ]


@pytest.mark.parametrize(
    "statement",
    ["from tests.ops import helpers", "import ops.helpers as h", "from ..ops.helpers import make_op"],
)
def test_cross_directory_helper_imports_expand_collection(tmp_path, monkeypatch, statement):
    monkeypatch.chdir(tmp_path)
    Path("tests/core").mkdir(parents=True)
    Path("tests/core/test_other.py").write_text(statement)
    # Keep detecting imports even if the helper was deleted.
    with patch.object(unittest_utils, "get_diff_files", return_value=["tests/ops/helpers.py"]):
        assert unittest_utils.get_partial_test_cases() is None


if __name__ == "__main__":
    unittest.main()
