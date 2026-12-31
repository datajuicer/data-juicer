import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import yaml

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

SCRIPT = Path(__file__).resolve().parents[2] / "tools/evaluator/recorder/wandb_writer.py"


class FakeRun:
    """A W&B run whose scan_history only returns the rows that define every key, like the real one."""

    config = {}

    def __init__(self, model, rows):
        self.id = self.group = model
        self.rows = rows

    def scan_history(self, keys, **kwargs):
        return [{key: row[key] for key in keys} for row in self.rows if all(key in row for key in keys)]


class WandbLeaderboardTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.wandb = MagicMock()
        spec = importlib.util.spec_from_file_location("wandb_writer", SCRIPT)
        self.module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, wandb=self.wandb):
            spec.loader.exec_module(self.module)

    def run_cli(self, config):
        """Runs the command line with --print-only and returns the final result and the whole output."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.yaml"
            path.write_text(yaml.safe_dump({"project": "p", "base_url": "http://localhost", **config}))
            out = io.StringIO()
            argv = ["wandb_writer.py", "--config", str(path), "--print-only"]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(out):
                self.module.main()
        output = out.getvalue()
        return yaml.safe_load(output.splitlines()[-1]), output

    def leaderboard(self, models):
        """Makes the leaderboard of ``models``, which maps a model to {iteration: (EM, F1)}."""
        runs = []
        for model, iterations in models.items():
            rows = []
            for iteration, scores in iterations.items():
                rows.append({"_step": iteration, **dict(zip(["boolq.EM", "quac.F1"], scores))})
            runs.append(FakeRun(model, rows))
        self.wandb.Api.return_value = SimpleNamespace(runs=lambda path, filters: runs)
        return self.run_cli({"leaderboard": True, "leaderboard_metrics": ["boolq.EM", "quac.F1"]})

    def test_scores_are_normalized_per_metric_and_summed(self):
        scores, _ = self.leaderboard({"a": {0: (0.25, 0.75)}, "b": {0: (0.5, 0.25)}, "c": {0: (0.75, 0.5)}})
        self.assertEqual(scores, {"a": {0: 1.0}, "b": {0: 0.5}, "c": {0: 1.5}})

    def test_single_model(self):
        self.assertEqual(self.leaderboard({"a": {0: (0.5, 0.25)}})[0], {"a": {0: 0.0}})

    def test_tied_metric_leaves_the_ranking_to_the_others(self):
        for tie in [0.0, 0.5, 1.0]:
            with self.subTest(tie=tie):
                scores, _ = self.leaderboard({"a": {0: (tie, 0.25)}, "b": {0: (tie, 0.75)}})
                self.assertEqual(scores, {"a": {0: 0.0}, "b": {0: 1.0}})

    def test_scores_outside_zero_and_one_use_their_own_range(self):
        scores, _ = self.leaderboard({"a": {0: (40, -3)}, "b": {0: (50, -2)}, "c": {0: (60, -1)}})
        self.assertEqual(scores, {"a": {0: 0.0}, "b": {0: 1.0}, "c": {0: 2.0}})

    def test_iterations_with_invalid_scores_are_skipped_and_reported(self):
        for invalid in [None, True, "NaN", "Infinity", float("nan"), float("-inf")]:
            with self.subTest(invalid=invalid):
                scores, out = self.leaderboard({"a": {0: (0.25, 0.25)}, "b": {1: (0.75, 0.75), 2: (1.0, invalid)}})
                self.assertEqual(scores, {"a": {0: 0.0}, "b": {1: 2.0}})
                self.assertIn("Skip iteration 2 of b, no valid score for: quac.F1", out)
                self.assertNotIn("not in the leaderboard", out)

    def test_models_without_a_complete_iteration_are_reported(self):
        scores, out = self.leaderboard({"a": {0: (0.25, 0.25)}, "missing": {0: (1.0,)}, "invalid": {0: (1.0, None)}})
        self.assertEqual(scores, {"a": {0: 0.0}})
        self.assertIn("missing is not in the leaderboard", out)
        self.assertIn("invalid is not in the leaderboard", out)
        self.assertNotIn("a is not in the leaderboard", out)

    def test_empty_helm_cell_only_affects_its_own_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            groups = Path(tmp) / "runs/suite/groups"
            groups.mkdir(parents=True)
            rows = [[{"value": "mymodel/m/1000"}, {"value": 0.5}], [{"value": "mymodel/m/2000"}, {"description": ""}]]
            table = {"title": "", "header": [{"value": "Model/adapter"}, {"value": "F1"}], "rows": rows}
            (groups / "quac.json").write_text(json.dumps([table]))
            evaluation = {
                "eval_type": "helm",
                "model_name": "m",
                "helm_output_dir": tmp,
                "helm_suite_name": "suite",
                "benchmarks": [{"name": "quac", "metrics": ["F1"]}],
            }
            summary, _ = self.run_cli({"evals": [evaluation]})
        self.assertEqual(summary, {1000: {"quac": {"F1": 0.5}}, 2000: {"quac": {}}})


if __name__ == "__main__":
    unittest.main()
