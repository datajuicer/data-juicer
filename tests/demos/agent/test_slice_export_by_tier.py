"""Exercise tier slicing with separate or embedded metadata."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset

from data_juicer.core import Exporter

_SCRIPT = Path(__file__).resolve().parents[3] / "demos" / "agent" / "scripts" / "slice_export_by_tier.py"


class TestSliceExportByTier(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "processed.jsonl"
        self.stats = self.root / "processed_stats.jsonl"
        self.source.write_text('{"id":1}\n{"id":2}\n', encoding="utf-8")
        self.rows = [
            {"__dj__meta__": {"agent_bad_case_tier": "watchlist", "agent_request_model": model}} for model in ("a", "b")
        ]
        self.stats.write_text("".join(json.dumps(row) + "\n" for row in self.rows), encoding="utf-8")

    def run_slice(self, output, source=None, **redirect):
        def snapshot():
            return self.source.read_bytes(), self.stats.read_bytes() if self.stats.exists() else None

        before = snapshot()
        cmd = [sys.executable, _SCRIPT, "--input", source or self.source, "--tier", "watchlist", "--model", "b"]
        result = subprocess.run([*cmd, "--output", output], capture_output=True, text=True, timeout=30, **redirect)
        self.assertEqual(snapshot(), before)
        return result

    def assert_rejected(self, output, **kwargs):
        result = self.run_slice(output, **kwargs)
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("--output", result.stderr)

    def assert_selected(self, output, expected, **kwargs):
        result = self.run_slice(output, **kwargs)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(output.read_bytes()), expected)

    def test_preserve_input_and_sidecar_through_links(self):
        for original in (self.source, self.stats):
            hard = original.with_suffix(".hard")
            soft = original.with_suffix(".soft")
            os.link(original, hard)
            soft.symlink_to(original.name)
            for dest in (original, hard, soft):
                with self.subTest(dest=dest):
                    self.assert_rejected(dest)

    @unittest.skipUnless(hasattr(os, "pathconf"), "requires POSIX path limits")
    def test_relative_sidecar_in_deep_working_directory(self):
        # Only the absolute spelling of the stats path exceeds PATH_MAX.
        limit = os.pathconf(self.root, "PC_PATH_MAX")
        folder = self.root.resolve()
        remaining = limit - len(os.fsencode(folder / self.source.name)) - 2
        while remaining > 1:
            size = min(180, remaining - 1)
            folder = folder / ("x" * size)
            folder.mkdir()
            remaining -= size + 1
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder)
        self.source = self.source.rename(self.source.name)
        self.stats = self.stats.rename(self.stats.name)
        output = Path("selected.jsonl")
        self.assert_selected(output, {"id": 2, **self.rows[1]})
        link = Path("link")
        link.symlink_to("longer-selection.jsonl")
        self.assert_selected(link, {"id": 2, **self.rows[1]})
        self.assertTrue(link.is_symlink())
        self.assert_rejected(self.stats)
        os.link(self.stats, "alias")
        self.assert_rejected("alias")
        self.source = self.source.absolute()
        self.assert_rejected("alias")

    @unittest.skipUnless(Path("/dev/fd").is_dir() and Path("/dev/stdin").exists(), "requires descriptor paths")
    def test_redirected_input(self):
        self.stats.replace(self.source)
        alias = self.root / "alias"
        os.link(self.source, alias)
        output = self.root / "selected.jsonl"
        with self.source.open("rb") as stream:
            fd = stream.fileno()
            for redirect in ({"source": "/dev/stdin", "stdin": stream}, {"source": f"/dev/fd/{fd}", "pass_fds": (fd,)}):
                stream.seek(0)
                self.assert_selected(output, self.rows[1], **redirect)
                stream.seek(0)
                for dest in (self.source, alias):
                    self.assert_rejected(dest, **redirect)
                    self.assertEqual(stream.tell(), 0)

    @unittest.skipUnless(Path("/dev/stdin").exists(), "requires /dev/stdin")
    def test_redirected_stats(self):
        link = self.stats
        self.stats = link.rename(self.root / "actual.jsonl")
        link.symlink_to("/dev/stdin")
        with self.stats.open("rb") as stream:
            self.assert_selected(self.root / "selected.jsonl", {"id": 2, **self.rows[1]}, stdin=stream)
        with self.stats.open("rb") as stream:
            self.assert_rejected(self.stats, stdin=stream)
            self.assertEqual(stream.tell(), 0)

    @unittest.skipUnless(Path("/dev/fd").is_dir(), "requires descriptor paths")
    def test_redirected_output(self):
        for dest in (self.source, self.stats):
            with dest.open("r+b") as stream:
                fd = stream.fileno()
                self.assert_rejected(f"/dev/fd/{fd}", pass_fds=(fd,))

    def test_preserve_stats_next_to_symlink_target(self):
        alias = self.root / "alias.jsonl"
        alias.symlink_to(self.source.name)
        self.source = alias
        self.assert_rejected(self.stats)

    def test_exporter_stats_without_extension(self):
        self.source = self.source.rename(self.root / "processed")
        self.assert_rejected(self.stats)

    def test_exporter_stats_with_another_extension(self):
        self.source = self.source.rename(self.root / "processed.v1.ndjson")
        self.stats = self.stats.rename(self.root / "processed.v1_stats.jsonl")
        self.assert_rejected(self.stats)

    def export_shards(self, name, shard_size):
        exporter = Exporter(
            os.path.join(self.root, name),
            export_type="jsonl",
            export_shard_size=shard_size,
            num_proc=1,
            keep_stats_in_res_ds=True,
            export_stats=True,
        )
        exporter.export(Dataset.from_list([{"id": i, **row} for i, row in enumerate(self.rows, 1)]))
        files = [Path(a["path"]) for a in exporter.artifacts if a["kind"] == "output"]
        (self.stats,) = [Path(a["path"]) for a in exporter.artifacts if a["kind"] == "statistics"]
        self.source = files[-1]
        return files

    def test_preserve_shared_stats_even_with_one_shard(self):
        files = self.export_shards("cases", 1024 * 1024)
        self.assertEqual([p.name for p in files], ["cases-00-of-01.jsonl"])
        self.assert_rejected(self.stats)

    def test_long_shard_allows_separate_output_and_preserves_shared_stats(self):
        # 250 characters for the shard, 256 for the hypothetical per-shard sidecar.
        self.export_shards("训" + "x" * 234 + ".jsonl", 1024 * 1024)
        output = self.root / "selected.jsonl"
        self.assert_selected(output, {"id": 2, **self.rows[1]})
        output.write_text("stale\n", encoding="utf-8")
        self.assert_selected(output, {"id": 2, **self.rows[1]})
        self.assert_rejected(self.stats)
        alias = self.root / "shared.jsonl"
        os.link(self.stats, alias)
        self.assert_rejected(alias)

    def test_preserve_shared_stats_with_empty_shard_prefix(self):
        (self.root / "parts").mkdir()
        self.export_shards("parts" + os.sep, 1)
        self.assertEqual(self.source.name, "-01-of-02.jsonl")
        self.assertEqual(self.stats, self.root / "parts" / "_stats.jsonl")
        self.assert_rejected(self.stats)
        alias = self.root / "shared.jsonl"
        os.link(self.stats, alias)
        self.assert_rejected(alias)

    def test_preserve_shared_stats_across_shards_and_links(self):
        files = self.export_shards("cases.v2.ndjson", 1)
        self.assertEqual([p.name for p in files], ["cases.v2-00-of-02.jsonl", "cases.v2-01-of-02.jsonl"])
        before = [p.read_bytes() for p in files]
        self.assert_rejected(self.stats)
        alias = self.root / "alias.jsonl"
        alias.symlink_to(self.source.name)
        self.source = alias
        linked = self.root / "linked.jsonl"
        os.link(self.stats, linked)
        self.assert_rejected(linked)
        output = self.root / "cases_stats.jsonl"
        self.assert_selected(output, {"id": 2, **self.rows[1]})
        self.assertEqual([p.read_bytes() for p in files], before)

    def test_similar_names_are_not_exporter_shards(self):
        self.stats.replace(self.source)
        output = self.root / "run_stats.jsonl"
        for suffix in (
            "0-of-1.jsonl",
            "0-of-01.jsonl",
            "00-of-00.jsonl",
            "01-of-01.jsonl",
            "00-of-10.jsonl",
            "000-of-001.jsonl",
            "00-of-01.ndjson",
        ):
            with self.subTest(suffix=suffix):
                self.source = self.source.rename(self.root / f"run-{suffix}")
                self.assert_selected(output, self.rows[1])

    def test_directory_syntax_does_not_leave_a_file(self):
        for name in ("selection/", "out/."):
            with self.subTest(name=name):
                result = self.run_slice(os.path.join(self.root, name))
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.root / name).exists())

    def test_dangling_output_link_respects_directory_syntax(self):
        invalid = self.root / "invalid"
        invalid.symlink_to("missing/")
        self.assertNotEqual(self.run_slice(invalid).returncode, 0)
        self.assertFalse((self.root / "missing").exists())
        self.assertTrue(invalid.is_symlink())

        valid = self.root / "valid"
        valid.symlink_to("selected.jsonl")
        self.assert_selected(valid, {"id": 2, **self.rows[1]})
        self.assertTrue(valid.is_symlink())

    def test_preserve_legacy_stats_path(self):
        self.source = self.source.rename(self.root / "processed.ndjson")
        self.stats = self.stats.rename(self.root / "processed.ndjson_stats")
        self.assert_rejected(self.stats)

    def test_output_cannot_become_a_new_stats_sidecar(self):
        self.stats.replace(self.source)
        self.assert_rejected(self.stats)
        self.assertFalse(self.stats.exists())

    def test_missing_stats_with_different_case(self):
        self.stats.replace(self.source)
        output = self.root / "processed_stats.JSONL"
        if (self.root / "processed.JSONL").exists():
            self.assert_rejected(output)
            self.assertFalse(self.stats.exists())
            output = self.root / "separate.jsonl"
        self.assert_selected(output, self.rows[1])

    def test_replace_unrelated_output_with_selected_merged_row(self):
        output = self.root / "selected.jsonl"
        output.write_text("stale\n", encoding="utf-8")
        self.assert_selected(output, {"id": 2, **self.rows[1]})
