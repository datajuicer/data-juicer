import importlib.util
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

SCRIPT = Path(__file__).resolve().parents[2] / "tools/evaluator/evaluator.py"

# Checkpoint 2 fails after writing its first answer. Checkpoint 4 exits without writing any.
TORCHRUN = """
import json, os, sys, time
arg = lambda name: sys.argv[sys.argv.index(name) + 1]
iteration = arg("--load-iteration")
print("loading checkpoint", iteration, flush=True)
if "--output" not in sys.argv:
    with open(os.environ["SERVER_PIDS"], "a") as f:
        f.write(f"{os.getpid()}\\n")
    time.sleep(60)
if iteration == "4":
    sys.exit(0)
with open(arg("--input")) as questions, open(arg("--output"), "w") as answers:
    for line in questions:
        row = {"question_id": json.loads(line)["question_id"], "model_id": arg("--model-name"), "text": iteration}
        answers.write(json.dumps(row) + "\\n")
        if iteration == "2":
            sys.exit("out of memory")
"""

# Stands in for HELM: fails once the server is up.
CONDA = """
import os, sys, time
while not os.path.exists(os.environ["SERVER_PIDS"]):
    time.sleep(0.05)
sys.exit(1)
"""


@unittest.skipIf(importlib.util.find_spec("openai") is None, "openai is not installed")
class EvaluatorTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.work, self.bin, self.pids = self.root / "work", self.root / "bin", self.root / "pids"
        for folder in [self.work, self.bin, self.root / "megatron"]:
            folder.mkdir()
        for name, code in {"torchrun": TORCHRUN, "conda": CONDA}.items():
            (self.bin / name).write_text(f"#!{sys.executable}\n{code}")
            (self.bin / name).chmod(0o755)
        (self.bin / "wandb.py").write_text("")
        for iteration in [1, 2, 3, 4]:
            (self.root / f"checkpoints/iter_{iteration:07d}").mkdir(parents=True)
        (self.root / "checkpoints/latest_checkpointed_iteration.txt").write_text("4")

        rows = {
            "question": {"question_id": 1, "category": "general", "text": "q"},
            "baseline": {"question_id": 1, "model_id": "baseline", "text": "b"},
            "prompt": {"category": "general", "system_prompt": "s", "prompt_template": "{answer_1}", "defaults": {}},
            "reviewer": {"category": "general", "metadata": {"temperature": 0, "max_tokens": 8, "model": "m"}},
        }
        for name, row in rows.items():
            (self.work / f"{name}.jsonl").write_text(json.dumps(row) + "\n")
        (self.work / "helm.conf").write_text("<model>")
        self.config = {
            "project_name": "p",
            "model_name": "m",
            "cache_dir": str(self.root / "cache"),
            "megatron": {
                "process_num": 1,
                "megatron_home": str(self.root / "megatron"),
                "checkpoint_path": str(self.root / "checkpoints"),
                "tokenizer_type": "gpt2",
                "vocab_path": "v",
                "merge_path": "m",
            },
            "helm": {"helm_spec_template_path": "helm.conf", "helm_output_path": "helm"},
            "gpt_evaluation": {
                "openai_organization": None,
                "openai_api_key": None,
                "debug": True,
                "worker_num": 1,
                **{f"{name}_file": str(self.work / f"{name}.jsonl") for name in [*rows, "answer", "result"]},
            },
        }

    def run_cli(self, eval_type, begin, end, interval=1):
        (self.work / "config.yaml").write_text(yaml.safe_dump({"auto_eval": self.config}))
        env = {
            **os.environ,
            "PATH": f"{self.bin}{os.pathsep}{os.environ['PATH']}",
            "PYTHONPATH": str(self.bin),
            "SERVER_PIDS": str(self.pids),
        }
        args = ["--config", "config.yaml", "--eval-type", eval_type, "--iteration-interval", str(interval)]
        args += ["--begin-iteration", str(begin), "--end-iteration", str(end)]
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args], cwd=self.work, env=env, capture_output=True, text=True, timeout=60
        )

    def models(self, name):
        """Returns the model of the per-question row and the models of the summary row."""
        first, summary = [json.loads(line) for line in (self.work / name).read_text().splitlines()]
        return first["model1"], sorted(summary)

    def test_every_checkpoint_keeps_its_answers_and_results(self):
        result = self.run_cli("gpt", 1, 3, interval=2)
        self.assertEqual(result.returncode, 0, result.stderr)
        for iteration in [1, 3]:
            model = f"p-m/{iteration}"
            self.assertEqual(self.models(f"result_iter_000000{iteration}.jsonl"), (model, ["baseline", model]))
            answer = json.loads((self.work / f"answer_iter_000000{iteration}.jsonl").read_text())
            self.assertEqual((answer["model_id"], answer["text"]), (model, str(iteration)))
        self.assertEqual(self.models("result.jsonl")[0], "p-m/3")

    def test_failed_inference_does_not_score_the_previous_answers(self):
        result = self.run_cli("gpt", 1, 3)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("iter_2 failed with exit code 1", result.stderr)
        # The debug judge logs every prompt it receives.
        self.assertEqual(result.stderr.count("Fake response 1"), 1)
        self.assertEqual(self.models("result_iter_0000001.jsonl")[0], "p-m/1")
        for name in ("answer", "result"):
            self.assertEqual(
                (self.work / f"{name}.jsonl").read_bytes(), (self.work / f"{name}_iter_0000001.jsonl").read_bytes()
            )
            self.assertFalse((self.work / f"{name}_iter_0000002.jsonl").exists())
        log = (self.root / "cache/megatron.log").read_text()
        self.assertIn("loading checkpoint 2", log)
        self.assertIn("out of memory", log)

    def test_missing_inference_output_does_not_reuse_previous_answers(self):
        result = self.run_cli("gpt", 3, 4)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("iter_4", result.stderr)
        self.assertEqual(result.stderr.count("Fake response 3"), 1)
        self.assertEqual(self.models("result.jsonl")[0], "p-m/3")
        for name in ("answer", "result"):
            self.assertFalse((self.work / f"{name}_iter_0000004.jsonl").exists())

    def test_relative_files_are_resolved_from_the_working_directory(self):
        for name in ["question_file", "answer_file", "result_file"]:
            path = Path(self.config["gpt_evaluation"][name])
            self.config["gpt_evaluation"][name] = f"./{path.name}"
        result = self.run_cli("gpt", 1, 1)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.models("result_iter_0000001.jsonl")[0], "p-m/1")

    def test_failed_helm_evaluation_stops_the_server(self):
        result = self.run_cli("helm", 1, 1)
        self.assertNotEqual(result.returncode, 0)
        pid = int(self.pids.read_text())
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
        os.kill(pid, signal.SIGKILL)
        self.fail("the Megatron server is still running")


if __name__ == "__main__":
    unittest.main()
