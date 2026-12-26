"""Tests for pure-logic utility functions in data_juicer/config/config.py.

Covers: timing_context, _generate_module_name, load_custom_operators,
sort_op_by_types_and_names, _parse_cli_to_config, _parse_value,
config_backup, validate_config_for_resumption, prepare_side_configs (edge),
namespace_to_arg_list, build_base_parser, namespace_to_arg_list,
save_cli_arguments, load_ops_with_stats_meta, prepare_cfgs_for_export,
display_config.
"""

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import multiprocess
import yaml
from jsonargparse import Namespace

from data_juicer.config.config import (
    _generate_module_name,
    _parse_cli_to_config,
    _parse_value,
    build_base_parser,
    config_backup,
    display_config,
    init_configs,
    load_custom_operators,
    load_ops_with_stats_meta,
    namespace_to_arg_list,
    prepare_cfgs_for_export,
    prepare_side_configs,
    resolve_job_directories,
    resolve_job_id,
    save_cli_arguments,
    sort_op_by_types_and_names,
    timing_context,
    validate_config_for_resumption,
    validate_work_dir_config,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TimingContextTest(DataJuicerTestCaseBase):

    def test_timing_context_runs_block(self):
        executed = False
        with timing_context("test block"):
            executed = True
        self.assertTrue(executed)

    def test_timing_context_measures_time(self):
        start = time.time()
        with timing_context("sleep"):
            time.sleep(0.05)
        elapsed = time.time() - start
        self.assertGreaterEqual(elapsed, 0.04)


class GenerateModuleNameTest(DataJuicerTestCaseBase):

    def test_simple_path(self):
        self.assertEqual(_generate_module_name("/foo/bar/my_module.py"), "my_module")

    def test_nested_path(self):
        self.assertEqual(_generate_module_name("/a/b/c/ops.py"), "ops")

    def test_no_extension(self):
        self.assertEqual(_generate_module_name("/foo/bar/module"), "module")

    def test_basename_only(self):
        self.assertEqual(_generate_module_name("script.py"), "script")


class LoadCustomOperatorsTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        self.addCleanup(sys.path.__setitem__, slice(None), sys.path.copy())

    def tearDown(self):
        # Clean up any modules we loaded
        for key in list(sys.modules.keys()):
            if key.startswith("_test_custom_op"):
                del sys.modules[key]
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_load_single_file(self):
        op_file = os.path.join(self.tmp_dir, "_test_custom_op_file.py")
        with open(op_file, "w") as f:
            f.write("LOADED = True\n")

        load_custom_operators([op_file])
        self.assertIn("_test_custom_op_file", sys.modules)
        self.assertTrue(sys.modules["_test_custom_op_file"].LOADED)

    def test_load_package(self):
        pkg_dir = os.path.join(self.tmp_dir, "_test_custom_op_pkg")
        os.makedirs(pkg_dir)
        with open(os.path.join(pkg_dir, "__init__.py"), "w") as f:
            f.write("PKG_LOADED = True\n")

        load_custom_operators([pkg_dir])
        self.assertIn("_test_custom_op_pkg", sys.modules)

    def test_load_package_missing_init_raises(self):
        pkg_dir = os.path.join(self.tmp_dir, "_test_custom_op_noinit")
        os.makedirs(pkg_dir)
        # No __init__.py

        with self.assertRaises(ValueError) as ctx:
            load_custom_operators([pkg_dir])
        self.assertIn("__init__.py", str(ctx.exception))

    def test_load_nonexistent_path_raises(self):
        with self.assertRaises(ValueError) as ctx:
            load_custom_operators(["/nonexistent/path/to/module.py"])
        self.assertIn("neither a file nor a directory", str(ctx.exception))

    def test_load_duplicate_module_raises(self):
        op_file = os.path.join(self.tmp_dir, "_test_custom_op_dup.py")
        with open(op_file, "w") as f:
            f.write("X = 1\n")

        load_custom_operators([op_file])
        with self.assertRaises(RuntimeError) as ctx:
            load_custom_operators([op_file])
        self.assertIn("already loaded", str(ctx.exception))

    def test_load_file_with_syntax_error_raises(self):
        op_file = os.path.join(self.tmp_dir, "_test_custom_op_bad.py")
        with open(op_file, "w") as f:
            f.write("def broken(\n")  # syntax error

        with self.assertRaises(RuntimeError) as ctx:
            load_custom_operators([op_file])
        self.assertIn("Error loading", str(ctx.exception))
        self.assertNotIn("_test_custom_op_bad", sys.modules)
        self.assertNotIn(self.tmp_dir, sys.path)

    def test_spawn_resolves_external_file_and_package(self):
        source = "def send_result(connection):\n    connection.send(42)\n"
        file_path = os.path.join(self.tmp_dir, "_test_custom_op_spawn_file.py")
        with open(file_path, "w") as handle:
            handle.write(source)
        package_path = os.path.join(self.tmp_dir, "packages", "_test_custom_op_spawn_package")
        os.makedirs(package_path)
        with open(os.path.join(package_path, "__init__.py"), "w") as handle:
            handle.write("from .worker import send_result\n")
        with open(os.path.join(package_path, "worker.py"), "w") as handle:
            handle.write(source)

        load_custom_operators([file_path, package_path])
        spawn = multiprocess.get_context("spawn")
        for name in ("_test_custom_op_spawn_file", "_test_custom_op_spawn_package"):
            with self.subTest(name=name):
                receive, send = spawn.Pipe(duplex=False)
                child = spawn.Process(target=sys.modules[name].send_result, args=(send,))
                try:
                    child.start()
                    send.close()
                    child.join(timeout=15)
                    self.assertEqual(child.exitcode, 0)
                    self.assertTrue(receive.poll())
                    self.assertEqual(receive.recv(), 42)
                finally:
                    if child.is_alive():
                        child.terminate()
                        child.join(timeout=5)
                    receive.close()
                    send.close()

    def test_rejects_an_import_with_a_different_origin(self):
        first_root = os.path.join(self.tmp_dir, "existing")
        os.makedirs(first_root)
        filename = "_test_custom_op_shadowed.py"
        for root in (first_root, self.tmp_dir):
            with open(os.path.join(root, filename), "w") as handle:
                handle.write("LOADED = True\n")
        sys.path.insert(0, first_root)
        with self.assertRaisesRegex(RuntimeError, "Cannot import custom operator"):
            load_custom_operators([os.path.join(self.tmp_dir, filename)])
        self.assertNotIn("_test_custom_op_shadowed", sys.modules)
        self.assertNotIn(self.tmp_dir, sys.path)


class SortOpByTypesAndNamesTest(DataJuicerTestCaseBase):

    def test_sorts_by_type_then_name(self):
        ops = [
            ("z_filter", "FilterClass"),
            ("a_mapper", "MapperClass"),
            ("b_deduplicator", "DedupClass"),
            ("c_mapper", "MapperClass2"),
            ("a_selector", "SelectorClass"),
            ("b_grouper", "GrouperClass"),
            ("a_aggregator", "AggClass"),
        ]
        result = sort_op_by_types_and_names(ops)
        names = [name for name, _ in result]
        self.assertEqual(
            names,
            [
                "a_mapper",
                "c_mapper",  # mappers first, sorted
                "z_filter",  # filters
                "b_deduplicator",  # deduplicators
                "a_selector",  # selectors
                "b_grouper",  # groupers
                "a_aggregator",  # aggregators
            ],
        )

    def test_empty_list(self):
        result = sort_op_by_types_and_names([])
        self.assertEqual(result, [])

    def test_single_type(self):
        ops = [("b_mapper", "B"), ("a_mapper", "A")]
        result = sort_op_by_types_and_names(ops)
        self.assertEqual([n for n, _ in result], ["a_mapper", "b_mapper"])


class ParseValueTest(DataJuicerTestCaseBase):

    def test_parse_true(self):
        self.assertIs(_parse_value("true"), True)
        self.assertIs(_parse_value("True"), True)
        self.assertIs(_parse_value("TRUE"), True)

    def test_parse_false(self):
        self.assertIs(_parse_value("false"), False)
        self.assertIs(_parse_value("False"), False)

    def test_parse_integer(self):
        self.assertEqual(_parse_value("42"), 42)
        self.assertIsInstance(_parse_value("42"), int)

    def test_parse_negative_integer(self):
        self.assertEqual(_parse_value("-7"), -7)

    def test_parse_float(self):
        self.assertAlmostEqual(_parse_value("3.14"), 3.14)
        self.assertIsInstance(_parse_value("3.14"), float)

    def test_parse_float_scientific(self):
        self.assertAlmostEqual(_parse_value("1e-3"), 0.001)

    def test_parse_string(self):
        self.assertEqual(_parse_value("hello"), "hello")
        self.assertIsInstance(_parse_value("hello"), str)

    def test_parse_path(self):
        self.assertEqual(_parse_value("/path/to/file.yaml"), "/path/to/file.yaml")


class ParseCliToConfigTest(DataJuicerTestCaseBase):

    def test_empty_args(self):
        self.assertEqual(_parse_cli_to_config([]), {})

    def test_key_value_pair(self):
        result = _parse_cli_to_config(["--name", "test"])
        self.assertEqual(result.get("name"), "test")

    def test_key_equals_value(self):
        result = _parse_cli_to_config(["--count=5"])
        self.assertEqual(result.get("count"), 5)

    def test_boolean_flag(self):
        result = _parse_cli_to_config(["--debug"])
        self.assertEqual(result.get("debug"), True)

    def test_multiple_values(self):
        result = _parse_cli_to_config(["--items", "a", "b", "c"])
        self.assertEqual(result.get("items"), ["a", "b", "c"])

    def test_mixed_args(self):
        result = _parse_cli_to_config(
            [
                "--name",
                "test",
                "--count=10",
                "--verbose",
            ]
        )
        self.assertEqual(result.get("name"), "test")
        self.assertEqual(result.get("count"), 10)
        self.assertEqual(result.get("verbose"), True)


class ConfigBackupTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        self.work_dir = os.path.join(self.tmp_dir, "work")
        os.makedirs(self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_backup_copies_config_file(self):
        cfg_file = os.path.join(self.tmp_dir, "test.yaml")
        with open(cfg_file, "w") as f:
            f.write("key: value\n")

        target_path = os.path.join(self.work_dir, "test.yaml")
        cfg = Namespace(
            config=[cfg_file],
            work_dir=self.work_dir,
            backed_up_config_path=target_path,
            _original_args=[],
        )

        config_backup(cfg)
        self.assertTrue(os.path.exists(target_path))
        with open(target_path) as f:
            self.assertEqual(f.read(), "key: value\n")

    def test_backup_skips_if_exists(self):
        cfg_file = os.path.join(self.tmp_dir, "test.yaml")
        with open(cfg_file, "w") as f:
            f.write("original\n")

        target_path = os.path.join(self.work_dir, "test.yaml")
        with open(target_path, "w") as f:
            f.write("already_there\n")

        cfg = Namespace(
            config=[cfg_file],
            work_dir=self.work_dir,
            backed_up_config_path=target_path,
            _original_args=[],
        )
        config_backup(cfg)

        with open(target_path) as f:
            self.assertEqual(f.read(), "already_there\n")

    def test_backup_no_config_does_nothing(self):
        cfg = Namespace(config=None, work_dir=self.work_dir)
        # Should not raise
        config_backup(cfg)

    def test_init_configs_backs_up_programmatic_arguments(self):
        cfg_path = Path(self.tmp_dir) / "recipe.yaml"
        dataset = Path(self.tmp_dir) / "input.jsonl"
        dataset.write_text('{"text":"example"}\n', encoding="utf-8")
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "dataset_path": str(dataset),
                    "export_path": str(Path(self.tmp_dir) / "output.jsonl"),
                    "process": [],
                    "use_cache": False,
                }
            ),
            encoding="utf-8",
        )
        args = ["--config", str(cfg_path), "--work_dir", self.work_dir, "--np", "2"]
        with patch.object(sys, "argv", ["application.py", "--port", "8080"]):
            cfg = init_configs(args)

        cli_path = Path(cfg.work_dir) / "cli.yaml"
        self.assertEqual(yaml.safe_load(cli_path.read_text(encoding="utf-8")), {"arguments": args})

    def test_explicit_resume_does_not_replace_original_arguments(self):
        cfg_path = Path(self.tmp_dir) / "recipe.yaml"
        cfg_path.write_text("np: 4\n", encoding="utf-8")
        cfg = Namespace(config=[str(cfg_path)], work_dir=self.work_dir)
        initial_args = ["--config", str(cfg_path), "--np", "2"]
        config_backup(cfg, original_args=initial_args)
        cli_path = Path(self.work_dir) / "cli.yaml"
        original_snapshot = cli_path.read_bytes()

        cfg._resume_requested = True
        config_backup(cfg, original_args=["--config", str(cfg_path), "--np", "3", "--resume", "old-job"])
        self.assertEqual(cli_path.read_bytes(), original_snapshot)

    def test_backup_fallback_without_backed_up_path(self):
        cfg_file = os.path.join(self.tmp_dir, "fallback.yaml")
        with open(cfg_file, "w") as f:
            f.write("fallback_data\n")

        cfg = Namespace(
            config=[cfg_file],
            work_dir=self.work_dir,
            _original_args=[],
        )

        config_backup(cfg)
        expected_path = os.path.join(self.work_dir, "fallback.yaml")
        self.assertTrue(os.path.exists(expected_path))


class ValidateConfigForResumptionTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        self.work_dir = os.path.join(self.tmp_dir, "work")
        os.makedirs(self.work_dir)

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_matching_configs_returns_true(self):
        config_content = "dataset_path: ./data\nprocess:\n  - clean_mapper:\n"
        # Write "original" config in work_dir
        orig_cfg = os.path.join(self.work_dir, "config.yaml")
        with open(orig_cfg, "w") as f:
            f.write(config_content)

        # Write a matching CLI args file with specific args
        cli_yaml = os.path.join(self.work_dir, "cli.yaml")
        with open(cli_yaml, "w") as f:
            yaml.dump({"arguments": ["--np", "4"]}, f)

        # Write "current" config somewhere else (same content)
        cur_cfg = os.path.join(self.tmp_dir, "current.yaml")
        with open(cur_cfg, "w") as f:
            f.write(config_content)

        cfg = Namespace(config=[cur_cfg])
        # Pass same CLI args as saved in cli.yaml
        result = validate_config_for_resumption(cfg, self.work_dir, original_args=["--np", "4"])
        self.assertTrue(result)
        self.assertTrue(cfg._same_yaml_config)

    def test_saved_cli_selects_json_backup(self):
        work = Path(self.work_dir)
        backup = work / "recipe.json"
        config = Path(self.tmp_dir) / "renamed.json"
        content = '{"dataset_path":"./data"}\n'
        backup.write_text(content)
        config.write_text(content)
        (work / "other.yaml").write_text("dataset_path: ./other\n")
        for args in (["--config", "/original/recipe.json"], ["--config=/original/recipe.json"]):
            with self.subTest(args=args):
                (work / "cli.yaml").write_text(yaml.safe_dump({"arguments": args}))
                cfg = Namespace(config=[str(config)])
                self.assertTrue(validate_config_for_resumption(cfg, self.work_dir, original_args=["--config", str(config)]))
                self.assertTrue(cfg._same_yaml_config)

    def test_missing_named_backup_rejects_even_matching_unrelated_recipe(self):
        work = Path(self.work_dir)
        config = Path(self.tmp_dir) / "new.yaml"
        content = "dataset_path: ./data\n"
        config.write_text(content)
        (work / "other.yaml").write_text(content)
        (work / "cli.yaml").write_text(yaml.safe_dump({"arguments": ["--config", "/original/recipe.json"]}))
        cfg = Namespace(config=[str(config)])
        self.assertFalse(validate_config_for_resumption(cfg, self.work_dir, original_args=["--config", str(config)]))

    def test_mismatched_configs_returns_false(self):
        orig_cfg = os.path.join(self.work_dir, "config.yaml")
        with open(orig_cfg, "w") as f:
            f.write("dataset_path: ./old_data\n")

        cur_cfg = os.path.join(self.tmp_dir, "current.yaml")
        with open(cur_cfg, "w") as f:
            f.write("dataset_path: ./new_data\n")

        cfg = Namespace(config=[cur_cfg])
        result = validate_config_for_resumption(cfg, self.work_dir)
        self.assertFalse(result)
        self.assertFalse(cfg._same_yaml_config)

    def test_no_config_files_returns_false(self):
        empty_dir = os.path.join(self.tmp_dir, "empty")
        os.makedirs(empty_dir)

        cfg = Namespace()
        result = validate_config_for_resumption(cfg, empty_dir)
        self.assertFalse(result)

    def test_explicit_empty_args_do_not_use_host_cli(self):
        recipe = "np: 4\n"
        (Path(self.work_dir) / "recipe.yaml").write_text(recipe, encoding="utf-8")
        source = Path(self.tmp_dir) / "source.yaml"
        source.write_text(recipe, encoding="utf-8")
        cfg = Namespace(config=[str(source)])

        with patch.object(sys, "argv", ["application.py", "--np", "5"]):
            self.assertTrue(validate_config_for_resumption(cfg, self.work_dir, original_args=[]))

    def test_no_current_config_returns_false(self):
        orig_cfg = os.path.join(self.work_dir, "config.yaml")
        with open(orig_cfg, "w") as f:
            f.write("x: 1\n")

        cfg = Namespace()  # no config attribute
        result = validate_config_for_resumption(cfg, self.work_dir)
        self.assertFalse(result)

    def test_cli_yaml_comparison(self):
        config_content = "dataset_path: ./data\n"
        orig_cfg = os.path.join(self.work_dir, "config.yaml")
        with open(orig_cfg, "w") as f:
            f.write(config_content)

        # Write CLI args
        cli_yaml = os.path.join(self.work_dir, "cli.yaml")
        with open(cli_yaml, "w") as f:
            yaml.dump({"arguments": ["--np", "4"]}, f)

        cur_cfg = os.path.join(self.tmp_dir, "current.yaml")
        with open(cur_cfg, "w") as f:
            f.write(config_content)

        cfg = Namespace(config=[cur_cfg])
        # Pass different CLI args
        result = validate_config_for_resumption(cfg, self.work_dir, original_args=["--np", "8"])
        self.assertFalse(result)


class PrepareSideConfigsEdgeCasesTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_json_file(self):
        cfg_file = os.path.join(self.tmp_dir, "config.json")
        with open(cfg_file, "w") as f:
            json.dump({"key": "value"}, f)
        result = prepare_side_configs(cfg_file)
        self.assertEqual(result, {"key": "value"})

    def test_unsupported_extension_raises(self):
        cfg_file = os.path.join(self.tmp_dir, "config.toml")
        with open(cfg_file, "w") as f:
            f.write("")
        with self.assertRaises(TypeError):
            prepare_side_configs(cfg_file)

    def test_unsupported_type_raises(self):
        with self.assertRaises(TypeError):
            prepare_side_configs(12345)

    def test_namespace_input(self):
        ns = Namespace(a=1, b=2)
        result = prepare_side_configs(ns)
        self.assertEqual(result, ns)


class ResolveJobIdTest(DataJuicerTestCaseBase):
    """Test resolve_job_id: auto-generates or preserves user-provided job_id."""

    def test_auto_generates_job_id_when_missing(self):
        cfg = Namespace()
        result = resolve_job_id(cfg)
        self.assertTrue(hasattr(result, "job_id"))
        self.assertIsInstance(result.job_id, str)
        self.assertGreater(len(result.job_id), 0)
        self.assertFalse(result._user_provided_job_id)

    def test_auto_generated_format(self):
        """Auto-generated job_id should be timestamp_hash format."""
        cfg = Namespace()
        resolve_job_id(cfg)
        parts = cfg.job_id.split("_")
        # Format: YYYYMMDD_HHMMSS_hexhash
        self.assertEqual(len(parts), 3)
        self.assertEqual(len(parts[0]), 8)  # date
        self.assertEqual(len(parts[1]), 6)  # time
        self.assertEqual(len(parts[2]), 6)  # hex hash

    def test_preserves_user_provided_job_id(self):
        cfg = Namespace(job_id="my_custom_job")
        result = resolve_job_id(cfg)
        self.assertEqual(result.job_id, "my_custom_job")
        self.assertTrue(result._user_provided_job_id)

    def test_uniqueness(self):
        """Two calls should produce different job_ids."""
        cfg1 = Namespace()
        cfg2 = Namespace()
        resolve_job_id(cfg1)
        resolve_job_id(cfg2)
        self.assertNotEqual(cfg1.job_id, cfg2.job_id)

    def test_resume_uses_resume_id_as_job_id(self):
        cfg = Namespace(executor_type="ray_partitioned", job_id=None, resume="resume_token")
        result = resolve_job_id(cfg)
        self.assertEqual(result.job_id, "resume_token")
        self.assertTrue(result._user_provided_job_id)
        self.assertTrue(result._resume_requested)

    def test_resume_rejects_conflicting_job_id(self):
        cfg = Namespace(executor_type="ray_partitioned", job_id="job_a", resume="job_b")
        with self.assertRaisesRegex(ValueError, "must refer to the same job"):
            resolve_job_id(cfg)

    def test_resume_rejects_non_partitioned_executor(self):
        cfg = Namespace(executor_type="ray", job_id=None, resume="resume_token")
        with self.assertRaisesRegex(ValueError, "only supported by the ray_partitioned executor"):
            resolve_job_id(cfg)


class ValidateWorkDirConfigTest(DataJuicerTestCaseBase):
    """Test validate_work_dir_config: ensures {job_id} is at end of path."""

    def test_valid_job_id_at_end(self):
        # Should not raise
        validate_work_dir_config("./outputs/project/{job_id}")

    def test_valid_absolute_path(self):
        validate_work_dir_config("/data/experiments/{job_id}")

    def test_valid_no_job_id_placeholder(self):
        """Paths without {job_id} are valid (job_id appended later)."""
        validate_work_dir_config("./outputs/project")

    def test_invalid_job_id_not_at_end(self):
        with self.assertRaises(ValueError) as ctx:
            validate_work_dir_config("./outputs/{job_id}/results")
        self.assertIn("last part", str(ctx.exception))

    def test_invalid_job_id_in_middle(self):
        with self.assertRaises(ValueError) as ctx:
            validate_work_dir_config("./{job_id}/outputs/data")
        self.assertIn("last part", str(ctx.exception))

    def test_trailing_slash_still_valid(self):
        validate_work_dir_config("./outputs/{job_id}/")


class ResolveJobDirectoriesTest(DataJuicerTestCaseBase):
    """Test resolve_job_directories: sets up all job-specific directories."""

    def test_basic_directory_resolution(self):
        cfg = Namespace(
            work_dir="./outputs/project",
            job_id="test_job_123",
            config=["test.yaml"],
            event_log_dir=None,
            checkpoint_dir=None,
            partition_dir=None,
        )
        result = resolve_job_directories(cfg)
        self.assertTrue(result.work_dir.endswith("test_job_123"))
        self.assertEqual(result.event_log_dir, os.path.join(result.work_dir, "logs"))
        self.assertEqual(result.checkpoint_dir, os.path.join(result.work_dir, "checkpoints"))
        self.assertEqual(result.partition_dir, os.path.join(result.work_dir, "partitions"))
        self.assertEqual(result.metadata_dir, os.path.join(result.work_dir, "metadata"))
        self.assertEqual(result.results_dir, os.path.join(result.work_dir, "results"))

    def test_job_id_placeholder_substitution(self):
        cfg = Namespace(
            work_dir="./outputs/{job_id}",
            job_id="abc123",
            config=["cfg.yaml"],
            event_log_dir=None,
            checkpoint_dir=None,
            partition_dir=None,
        )
        result = resolve_job_directories(cfg)
        self.assertTrue(result.work_dir.endswith("abc123"))
        self.assertNotIn("{job_id}", result.work_dir)

    def test_work_dir_placeholder_in_other_paths(self):
        cfg = Namespace(
            work_dir="./outputs/proj",
            job_id="j1",
            config=["c.yaml"],
            event_log_dir="{work_dir}/my_logs",
            checkpoint_dir=None,
            partition_dir=None,
        )
        result = resolve_job_directories(cfg)
        self.assertIn("my_logs", result.event_log_dir)
        self.assertNotIn("{work_dir}", result.event_log_dir)

    def test_no_config_uses_default_backup_path(self):
        cfg = Namespace(
            work_dir="./outputs",
            job_id="j2",
            config=None,
            event_log_dir=None,
            checkpoint_dir=None,
            partition_dir=None,
        )
        result = resolve_job_directories(cfg)
        self.assertTrue(result.backed_up_config_path.endswith("config.yaml"))

    def test_missing_job_id_raises(self):
        cfg = Namespace(
            work_dir="./outputs",
            job_id="",
            config=None,
            event_log_dir=None,
            checkpoint_dir=None,
            partition_dir=None,
        )
        with self.assertRaises(ValueError):
            resolve_job_directories(cfg)

    def test_custom_dirs_preserved(self):
        """Custom event_log_dir/checkpoint_dir should not be overridden."""
        cfg = Namespace(
            work_dir="./outputs",
            job_id="j3",
            config=["c.yaml"],
            event_log_dir="/custom/logs",
            checkpoint_dir="/custom/ckpts",
            partition_dir="/custom/parts",
        )
        result = resolve_job_directories(cfg)
        self.assertEqual(result.event_log_dir, "/custom/logs")
        self.assertEqual(result.checkpoint_dir, "/custom/ckpts")
        self.assertEqual(result.partition_dir, "/custom/parts")

    def test_event_log_file_set(self):
        cfg = Namespace(
            work_dir="./outputs",
            job_id="j4",
            config=["c.yaml"],
            event_log_dir=None,
            checkpoint_dir=None,
            partition_dir=None,
        )
        result = resolve_job_directories(cfg)
        self.assertTrue(result.event_log_file.endswith("events.jsonl"))
        self.assertTrue(result.job_summary_file.endswith("job_summary.json"))


class BuildBaseParserTest(DataJuicerTestCaseBase):

    def test_has_required_args(self):
        parser = build_base_parser()
        self.assertIsNotNone(parser)
        action_dests = {a.dest for a in parser._actions}
        self.assertIn("project_name", action_dests)
        self.assertIn("executor_type", action_dests)
        self.assertIn("dataset_path", action_dests)
        self.assertIn("resume", action_dests)

    def test_executor_type_choices(self):
        parser = build_base_parser()
        for action in parser._actions:
            if action.dest == "executor_type":
                self.assertIn("default", action.choices)
                self.assertIn("ray", action.choices)
                self.assertIn("ray_partitioned", action.choices)
                break

    def test_partition_concurrency_defaults_to_auto(self):
        parser = build_base_parser()
        action = next(action for action in parser._actions if action.dest == "partition.max_concurrent_partitions")
        self.assertEqual(action.default, "auto")

    def test_partition_concurrency_accepts_explicit_positive_integer(self):
        parser = build_base_parser()
        cfg = parser.parse_args(["--auto", "--partition.max_concurrent_partitions=4"])
        self.assertEqual(cfg.partition.max_concurrent_partitions, 4)

    def test_gpu_worker_cap_defaults_to_five(self):
        parser = build_base_parser()
        action = next(action for action in parser._actions if action.dest == "partition.max_gpu_workers_per_device")
        self.assertEqual(action.default, 5)

    def test_gpu_worker_cap_accepts_explicit_positive_integer(self):
        parser = build_base_parser()
        cfg = parser.parse_args(["--auto", "--partition.max_gpu_workers_per_device=2"])
        self.assertEqual(cfg.partition.max_gpu_workers_per_device, 2)

    def test_gpu_probe_concurrency_defaults_to_auto(self):
        parser = build_base_parser()
        action = next(action for action in parser._actions if action.dest == "partition.max_concurrent_gpu_probes")
        self.assertEqual(action.default, "auto")

    def test_gpu_probe_concurrency_accepts_explicit_positive_integer(self):
        parser = build_base_parser()
        cfg = parser.parse_args(["--auto", "--partition.max_concurrent_gpu_probes=3"])
        self.assertEqual(cfg.partition.max_concurrent_gpu_probes, 3)

    def test_gpu_probe_timeout_defaults_to_none_and_accepts_seconds(self):
        parser = build_base_parser()
        action = next(action for action in parser._actions if action.dest == "partition.gpu_probe_timeout_seconds")
        self.assertIsNone(action.default)
        cfg = parser.parse_args(["--auto", "--partition.gpu_probe_timeout_seconds=300"])
        self.assertEqual(cfg.partition.gpu_probe_timeout_seconds, 300.0)

    def test_gpu_profile_and_execution_group_defaults(self):
        parser = build_base_parser()
        cfg = parser.parse_args(["--auto"])

        self.assertEqual(cfg.partition.gpu_probe_warmup_batches, 1)
        self.assertEqual(cfg.partition.gpu_probe_steady_batches, 3)
        self.assertEqual(cfg.partition.execution_group_size, "auto")
        self.assertEqual(cfg.partition.max_initialization_overhead_ratio, 0.1)

    def test_execution_group_accepts_explicit_positive_integer(self):
        parser = build_base_parser()
        cfg = parser.parse_args(["--auto", "--partition.execution_group_size=8"])

        self.assertEqual(cfg.partition.execution_group_size, 8)

    def test_config_and_auto_mutually_exclusive(self):
        parser = build_base_parser()
        groups = [g for g in parser._mutually_exclusive_groups]
        self.assertTrue(len(groups) >= 1)


class NamespaceToArgListTest(DataJuicerTestCaseBase):

    def test_flat_namespace(self):
        ns = Namespace(a=1, b="hello")
        result = namespace_to_arg_list(ns)
        self.assertIn("--a=1", result)
        self.assertIn("--b=hello", result)

    def test_skips_none_values(self):
        ns = Namespace(a=1, b=None)
        result = namespace_to_arg_list(ns)
        self.assertIn("--a=1", result)
        self.assertNotIn("--b=None", result)

    def test_excludes(self):
        ns = Namespace(a=1, b=2, c=3)
        result = namespace_to_arg_list(ns, excludes=["b"])
        keys = [r.split("=")[0] for r in result]
        self.assertNotIn("--b", keys)

    def test_includes(self):
        ns = Namespace(a=1, b=2, c=3)
        result = namespace_to_arg_list(ns, includes=["a", "c"])
        keys = [r.split("=")[0] for r in result]
        self.assertIn("--a", keys)
        self.assertIn("--c", keys)
        self.assertNotIn("--b", keys)

    def test_exclude_prefixes(self):
        ns = Namespace(a=1, my_op=Namespace(x=10, y=20))
        result = namespace_to_arg_list(ns, exclude_prefixes=("my_op",))
        keys = [r.split("=")[0] for r in result]
        self.assertIn("--a", keys)
        self.assertNotIn("--my_op.x", keys)
        self.assertNotIn("--my_op.y", keys)

    def test_nested_namespace(self):
        ns = Namespace(top=Namespace(inner=42))
        result = namespace_to_arg_list(ns)
        self.assertIn("--top.inner=42", result)

    def test_process_key_uses_json(self):
        ns = Namespace(process=[{"op": {"k": "v"}}])
        result = namespace_to_arg_list(ns)
        self.assertEqual(len(result), 1)
        self.assertTrue(result[0].startswith("--process="))
        parsed = json.loads(result[0].split("=", 1)[1])
        self.assertEqual(parsed, [{"op": {"k": "v"}}])

    def test_prefix(self):
        ns = Namespace(x=5)
        result = namespace_to_arg_list(ns, prefix="sub.")
        self.assertIn("--sub.x=5", result)


class SaveCliArgumentsTest(DataJuicerTestCaseBase):

    def test_saves_to_cli_yaml(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Namespace(
                work_dir=tmpdir,
                _original_args=["--config", "test.yaml", "--np", "4"],
            )
            save_cli_arguments(cfg)
            cli_path = os.path.join(tmpdir, "cli.yaml")
            self.assertTrue(os.path.exists(cli_path))
            with open(cli_path) as f:
                data = yaml.safe_load(f)
            self.assertEqual(data["arguments"], ["--config", "test.yaml", "--np", "4"])

    def test_no_work_dir_does_nothing(self):
        cfg = Namespace(_original_args=["--x", "1"])
        save_cli_arguments(cfg)

    def test_no_args_saves_sys_argv_fallback(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = Namespace(work_dir=tmpdir)
            save_cli_arguments(cfg)
            cli_path = os.path.join(tmpdir, "cli.yaml")
            self.assertTrue(os.path.exists(cli_path))
            with open(cli_path) as f:
                data = yaml.safe_load(f)
            self.assertIn("arguments", data)
            self.assertIsInstance(data["arguments"], list)


class LoadOpsWithStatsMetaTest(DataJuicerTestCaseBase):

    def test_returns_known_ops(self):
        result = load_ops_with_stats_meta()
        self.assertIsInstance(result, list)
        self.assertGreater(len(result), 0)
        names = [list(d.keys())[0] for d in result]
        for expected in [
            "alphanumeric_filter",
            "audio_duration_filter",
            "text_length_filter",
        ]:
            self.assertIn(expected, names, f"{expected} should be in ops with stats meta")

    def test_each_item_is_single_key_dict(self):
        result = load_ops_with_stats_meta()
        for item in result:
            self.assertIsInstance(item, dict)
            self.assertEqual(len(item), 1)
            op_name = list(item.keys())[0]
            self.assertIsInstance(op_name, str)
            self.assertGreater(len(op_name), 0)

    def test_skips_tagging_ops_with_required_params(self):
        from data_juicer.config.operator_parameters import operator_schema
        from data_juicer.ops.base_op import TAGGING_OPS

        names = {name for step in load_ops_with_stats_meta() for name in step}
        self.assertIn("extract_tables_from_html_mapper", names)
        self.assertNotIn("llm_extract_mapper", names)
        for name in names:
            if name in TAGGING_OPS.modules:
                actions = operator_schema(name, TAGGING_OPS.modules[name])[1]
                self.assertFalse(any(action.required for action in actions.values()), name)


class PrepareCfgsForExportTest(DataJuicerTestCaseBase):

    def test_converts_config_paths_to_str(self):
        from pathlib import Path

        cfg = {"config": [Path("/a/b.yaml")], "process": []}
        result = prepare_cfgs_for_export(cfg)
        self.assertEqual(result["config"], ["/a/b.yaml"])

    def test_removes_op_keys(self):
        from data_juicer.ops.base_op import OPERATORS

        some_op = next(iter(OPERATORS.modules.keys()))
        cfg = {
            "process": [{"some_filter": {}}],
            some_op: {"param": "val"},
        }
        result = prepare_cfgs_for_export(cfg)
        self.assertNotIn(some_op, result)
        self.assertIn("process", result)

    def test_no_config_key(self):
        cfg = {"process": [], "other": "val"}
        result = prepare_cfgs_for_export(cfg)
        self.assertEqual(result["other"], "val")

    def test_mutates_in_place(self):
        from pathlib import Path

        cfg = {"config": [Path("/a/b.yaml")], "process": []}
        result = prepare_cfgs_for_export(cfg)
        self.assertIs(result, cfg)


class DisplayConfigTest(DataJuicerTestCaseBase):

    def test_output_contains_config_keys(self):
        cfg = Namespace(
            project_name="test",
            dataset_path="./data",
            process=[],
        )
        import io

        old_stdout = sys.stdout
        sys.stdout = io.StringIO()
        try:
            display_config(cfg)
            output = sys.stdout.getvalue()
        finally:
            sys.stdout = old_stdout
        self.assertIn("project_name", output)
        self.assertIn("dataset_path", output)


if __name__ == "__main__":
    unittest.main()
