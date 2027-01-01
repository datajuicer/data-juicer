import contextlib
import importlib.util
import io
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

RECORDER = Path(__file__).resolve().parents[2] / "tools/evaluator/recorder"
URL = "http://wandb.local"


class WandbWriterTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        env = patch.dict(os.environ, WANDB_BASE_URL="http://default.local")
        env.start()
        self.addCleanup(env.stop)
        self.servers = []
        self.wandb = MagicMock()
        self.wandb.init.side_effect = lambda **kwargs: self.servers.append(os.environ["WANDB_BASE_URL"]) or MagicMock()
        spec = importlib.util.spec_from_file_location("wandb_writer", RECORDER / "wandb_writer.py")
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, wandb=self.wandb):
            spec.loader.exec_module(self.module)

    def run_cli(self, config):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump({"project": "p", "base_url": URL, **config}))
            argv = ["wandb_writer.py", "--config", str(path)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                self.module.main()

    def leaderboard_models(self, config, *models):
        """Makes a leaderboard of ``models`` and returns the ones it contains."""

        def make_run(model, score):
            row = {"_step": 0, **{metric: score for metric in config["leaderboard_metrics"]}}
            return SimpleNamespace(id=model, group=model, config={}, scan_history=lambda **kwargs: [row])

        runs = [make_run(model, i / len(models)) for i, model in enumerate(models)]
        self.wandb.Api.return_value = SimpleNamespace(runs=lambda path, filters: runs)
        self.run_cli(config)
        return [row[0] for row in self.wandb.Table.call_args.kwargs["data"]]

    def test_evaluation_results_are_written_to_base_url(self):
        evaluation = {"eval_type": "helm", "model_name": "m", "source": "file", "eval_result": {"boolq": {"EM": 0.5}}}
        self.run_cli({"evals": [evaluation]})
        self.assertEqual(self.servers, [URL])
        self.wandb.log.assert_called_once_with({"boolq": {"EM": 0.5}}, 0)

    def test_restore_environment_after_initialization(self):
        writer = self.module.Writer(project_name="p", base_url=URL)
        writer._init_run(project="p")
        self.assertEqual(os.environ["WANDB_BASE_URL"], "http://default.local")
        del os.environ["WANDB_BASE_URL"]
        self.wandb.init.side_effect = RuntimeError("init failed")
        with self.assertRaisesRegex(RuntimeError, "init failed"):
            writer._init_run(project="p")
        self.assertNotIn("WANDB_BASE_URL", os.environ)

    def test_empty_base_url_keeps_the_wandb_default(self):
        evaluation = {"eval_type": "helm", "model_name": "m", "source": "file", "eval_result": {"boolq": {"EM": 0.5}}}
        self.run_cli({"base_url": None, "evals": [evaluation]})
        self.assertEqual(self.servers, ["http://default.local"])

    def test_leaderboard_is_read_from_and_written_to_base_url(self):
        config = {"leaderboard": True, "leaderboard_metrics": ["boolq.EM"]}
        self.assertEqual(self.leaderboard_models(config, "a", "b"), ["a", "b"])
        self.wandb.Api.assert_called_once_with(overrides={"base_url": URL})
        self.assertEqual(self.servers, [URL])

    def test_example_config_excludes_the_listed_models(self):
        config = yaml.safe_load((RECORDER / "config/leaderboard_example.yaml").read_text())
        excluded = next(models for key, models in config.items() if key.startswith("excluded"))
        self.assertEqual(self.leaderboard_models(config, "a", "b", excluded[0]), ["a", "b"])

    def test_both_exclusion_keys_are_supported(self):
        for key in ["excluded_models", "excluded_runs"]:
            with self.subTest(key=key):
                config = {"leaderboard": True, "leaderboard_metrics": ["boolq.EM"], key: ["c"]}
                self.assertEqual(self.leaderboard_models(config, "a", "b", "c"), ["a", "b"])

    def test_empty_exclusion_list(self):
        config = {"leaderboard": True, "leaderboard_metrics": ["boolq.EM"], "excluded_models": None}
        self.assertEqual(self.leaderboard_models(config, "a", "b"), ["a", "b"])


if __name__ == "__main__":
    unittest.main()
