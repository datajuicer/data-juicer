import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tools.audit_split_overlap import audit


class SplitOverlapTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def shard(self, name, *ids):
        path = self.root / name
        opener = gzip.open if name.lower().endswith(".gz") else open
        with opener(path, "wt", encoding="utf-8") as stream:
            stream.write("\n")
            for value in ids:
                stream.write(json.dumps({"source": value}) + "\n")
        return path

    def test_multiple_shards_and_duplicate_counts(self):
        train = self.shard("a", "x", "x", "y", 3)
        more = self.shard("b", "y", "z")
        dev = self.shard("dev.GZ", "y", "x", "y", "3")
        test = self.shard("test", "q")
        splits = [("train", train), ("dev", dev), ("train", more), ("test", test)]
        report = audit(splits, "source", max_examples=1)
        self.assertEqual(report, audit(splits, "source", max_examples=1))
        self.assertEqual(report["splits"]["train"], {"rows": 6, "unique": 4})
        pairs = report["pairs"]
        self.assertEqual([p["shared"] for p in pairs], [3, 0, 0])
        self.assertEqual(pairs[0]["affected_rows"], {"train": 5, "dev": 4})
        self.assertEqual(
            pairs[0]["examples"],
            [{"train": {"file": str(train), "line": 2}, "dev": {"file": str(dev), "line": 3}}],
        )
        self.assertEqual(audit(splits, "source", max_examples=0)["pairs"][0]["examples"], [])

    def test_normalization_is_opt_in_and_examples_exclude_data(self):
        splits = [("a", self.shard("one", "  private\t内容 ")), ("b", self.shard("two", "private 内容"))]
        self.assertEqual(audit(splits, "source")["pairs"][0]["shared"], 0)
        report = audit(splits, "source", normalize_whitespace=True)
        self.assertEqual(report["pairs"][0]["shared"], 1)
        self.assertNotIn("private", json.dumps(report))

    def test_invalid_input_has_location(self):
        empty = self.shard("empty")
        self.assertEqual(audit([("a", empty), ("b", empty)], "source")["splits"]["a"]["rows"], 0)
        for value in [None, True, " ", 0.5, [], {}]:
            with self.assertRaisesRegex(ValueError, "invalid:2"):
                audit([("a", empty), ("b", self.shard("invalid", value))], "source")
        with self.assertRaisesRegex(ValueError, "missing:2"):
            audit([("a", empty), ("b", self.shard("missing", 1))], "id")
        with self.assertRaises(ValueError):
            audit([("a", empty), ("b", empty)], " ")
        malformed = self.root / "bad"
        malformed.write_text("\n{", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "bad:2"):
            audit([("a", empty), ("b", malformed)], "source")
        with self.assertRaises(ValueError):
            audit([("a", empty), ("a", empty)], "source")

    def test_cli_exit_status(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "audit_split_overlap.py"
        args = [sys.executable, str(script), "--key", "source", "--split", "a", str(self.shard("a", 1))]
        for value, expected in [(1, 1), (2, 0)]:
            run = subprocess.run(
                args + ["--split", "b", str(self.shard("b", value)), "--fail-on-overlap"],
                capture_output=True, text=True,
            )
            self.assertEqual(run.returncode, expected, run.stderr)
            self.assertEqual(json.loads(run.stdout)["pairs"][0]["shared"], expected)

    def test_damaged_gzip_is_an_input_error_even_with_the_guard(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "audit_split_overlap.py"
        data = gzip.compress(b'{"source":1}\n')
        target = self.root / "damaged.gz"
        reference = self.shard("good", 1)
        for damaged in [data[:-4], data[:10] + b"\xff" + data[11:]]:
            target.write_bytes(damaged)
            run = subprocess.run([
                sys.executable, str(script), "--key", "source", "--split", "a", str(reference),
                "--split", "b", str(target), "--fail-on-overlap",
            ], capture_output=True, text=True)
            self.assertEqual(run.returncode, 2, run.stderr)
            self.assertEqual(run.stdout, "")
            self.assertNotIn("Traceback", run.stderr)
