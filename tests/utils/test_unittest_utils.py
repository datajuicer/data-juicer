import runpy
import unittest
from pathlib import Path
from unittest.mock import patch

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
    def test_unrelated_changes_keep_ordinary_selection(self):
        with patch.object(unittest_utils, "get_diff_files", return_value=["docs/Operators.md"]):
            self.assertEqual(unittest_utils.get_partial_test_cases(), ["tests/config/test_config.py"])

        with patch.object(
            unittest_utils, "get_diff_files", return_value=["data_juicer/ops/filter/special_characters_filter.py"]
        ):
            self.assertEqual(
                unittest_utils.get_partial_test_cases(),
                ["tests/config/test_config.py", "tests/ops/filter/test_special_characters_filter.py"],
            )

    def test_related_changes_select_the_ej_suite(self):
        ej_tests = {path.as_posix() for path in Path("tests/core/elasticjuicer").glob("test_*.py")}
        self.assertTrue(ej_tests)
        for changed_path in (
            "data_juicer/core/elasticjuicer/oom.py",
            "data_juicer/core/executor/ray_executor.py",
            "data_juicer/core/data/ray_dataset.py",
            "data_juicer/utils/ckpt_utils.py",
            "tests/core/elasticjuicer/test_stage_profile.py",
            "tests/core/elasticjuicer/test_removed.py",
            "data_juicer/config/config_min.yaml",
            "data_juicer/ops/__init__.py",
            "uv.lock",
        ):
            with self.subTest(changed_path=changed_path):
                with patch.object(unittest_utils, "get_diff_files", return_value=[changed_path]):
                    selected = unittest_utils.get_partial_test_cases()
                self.assertIsNotNone(selected)
                self.assertEqual({path for path in selected if path.startswith("tests/core/elasticjuicer/")}, ej_tests)
                self.assertIn("tests/config/test_config.py", selected)
                if changed_path == "data_juicer/core/executor/ray_executor.py":
                    self.assertIn("tests/core/executor/test_ray_executor.py", selected)

    def test_unmapped_ordinary_change_keeps_existing_fallback(self):
        with (
            patch.object(unittest_utils, "get_diff_files", return_value=["data_juicer/ops/filter/text_length_filter.py"]),
            patch.object(unittest_utils, "find_corresponding_test_file", return_value=None),
        ):
            self.assertIsNone(unittest_utils.get_partial_test_cases())


class StandaloneShardPlanTest(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
