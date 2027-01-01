import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from jsonargparse import Namespace

from data_juicer import recipe
from data_juicer.core.executor import ExecutorFactory


class RecipeTest(unittest.TestCase):
    def test_null_export_path_is_a_structured_error(self):
        result = recipe.validate({"export_path": None})
        self.assertEqual(result["status"], "invalid")
        self.assertIn("export_path", [issue["path"] for issue in result["issues"]])

    def test_processing_checks_export_format_for_selected_backend(self):
        for executor, path, fmt, error in [
            ("default", "batch.csv", None, "export_path"),
            ("default", "batch", None, "export_path"),
            ("default", "batch.JSONL", None, None),
            ("default", "batch.csv", "jsonl", None),
            ("default", "batch.jsonl", "csv", "export_type"),
            ("ray", "batch.csv", None, None),
            ("ray_partitioned", "batch.csv", None, None),
            ("ray", "batch", None, None),
            ("ray", "batch.csv", "unknown", "export_type"),
        ]:
            with self.subTest(executor=executor, path=path, fmt=fmt):
                source = {"executor_type": executor, "export_path": path}
                if fmt is not None:
                    source["export_type"] = fmt
                result = recipe.validate(source, include_details=True)
                if error:
                    self.assertEqual(result["status"], "invalid")
                    self.assertNotIn("export", result)
                    self.assertNotIn(str(Path.cwd()), str(result["issues"]))
                    self.assertIn(("invalid_export_format", error), [(i["code"], i["path"]) for i in result["issues"]])
                else:
                    self.assertEqual(result["status"], "valid", result)

        self.assertEqual(recipe.validate({"export_path": "batch.csv"}, operation="analysis")["status"], "valid")

    def test_invalid_recipe_sources_report_root_issues(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "recipe.yaml"
            for content, code in [(None, "file_error"), (b"\xff", "file_error"), (b"- item", "invalid_type")]:
                with self.subTest(content=content):
                    if content is not None:
                        path.write_bytes(content)
                    report = recipe.validate(path, include_details=True)
                    self.assertEqual(report["status"], "invalid")
                    (issue,) = report["issues"]
                    self.assertEqual((issue["code"], issue["path"]), (code, "$"))
                    self.assertNotIn("export", report)

    def test_column_warnings_preserve_input_indices_and_export_options(self):
        source = {"text_keys": ["title", "body.text"], "keep_hashes_in_res_ds": True}
        columns = [[], ["title", "body"], ["body.text"], ["title"]]
        report = recipe.validate(source, input_columns=columns, include_details=True)
        self.assertEqual(report["status"], "valid")
        self.assertEqual([i["path"] for i in report["issues"]], ["input_columns[2]", "input_columns[3]"])
        self.assertTrue(all(i["severity"] == "warning" for i in report["issues"]))
        self.assertIn("title", report["issues"][0]["message"])
        self.assertIn("body.text", report["issues"][1]["message"])
        self.assertTrue(report["export"]["keep_hashes_in_res_ds"])
        self.assertNotIn("export", recipe.validate(source, operation="analysis", include_details=True))
        self.assertNotIn("export", recipe.validate({"np": 0}, include_details=True))

    def test_run_preserves_initialized_config_and_forwards_options(self):
        cfg = Namespace(executor_type="default", job_id="cli-job")
        with patch.object(ExecutorFactory, "create_executor") as select:
            executor = select.return_value
            result = recipe.run(cfg, skip_return=True)
            select.assert_called_once_with("default")
            self.assertIs(executor.call_args.args[0], cfg)
            executor.return_value.run.assert_called_once_with(skip_return=True)
            self.assertIs(result, executor.return_value.run.return_value)

    def test_unsupported_sources_do_not_start_execution(self):
        for action in (recipe.run, recipe.analyze):
            with self.subTest(action=action), self.assertRaises(TypeError):
                action([{"text_length_filter": {}}])
