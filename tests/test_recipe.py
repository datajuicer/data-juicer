import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from jsonargparse import Namespace

from data_juicer import recipe
from data_juicer.core.executor import ExecutorFactory


class RecipeTest(unittest.TestCase):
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
