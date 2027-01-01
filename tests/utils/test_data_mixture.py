import hashlib
import json
import os
import shutil
import tempfile
import tracemalloc
import unittest
from pathlib import Path

from data_juicer.utils.data_mixture import (
    ManifestVerificationReport,
    build_token_counter,
    quality_weighted_indices,
    shard_manifest_path,
    token_budget_shards,
    verify_jsonl_manifest,
    write_streamed_jsonl_shards,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class DataMixtureUtilsTest(DataJuicerTestCaseBase):
    def test_invalid_scores_have_zero_weight_bonus(self):
        scores = [None, "bad", -1, float("nan"), float("inf"), "3.5"]
        expected = quality_weighted_indices([0, 0, 0, 0, 0, 3.5], alpha=2, seed=17)
        self.assertEqual(quality_weighted_indices(iter(scores), alpha=2, seed=17), expected)
        self.assertEqual(sorted(expected), list(range(len(scores))))

    def test_zero_alpha_ignores_scores(self):
        scores = [0, 1, 10, 100, 1e300]
        self.assertEqual(
            quality_weighted_indices(scores, alpha=0, seed=42),
            quality_weighted_indices(reversed(scores), alpha=0, seed=42),
        )

    def test_whitespace_count_matches_split_across_blocks(self):
        count = build_token_counter("whitespace")
        size = 64 * 1024
        for text in (
            "token " * size,
            b"token " * size,
            "a" * (size * 3 + 1),
            "a" * (size - 1) + "\r\nb",
            "a" * size + "\u3000b",
            " " * size + "b",
            "三\u00a0四\t五\n" * size,
        ):
            with self.subTest(length=len(text)):
                self.assertEqual(count(text), len(text.split()))

    def test_invalid_token_counts(self):
        for counts, budget, message in [([], 1, "same length"), ([-1], 1, "non-negative"), ([1], 0, "positive")]:
            with self.subTest(counts=counts, budget=budget), self.assertRaisesRegex(ValueError, message):
                token_budget_shards([{"text": "a"}], counts, budget)

    def test_streamed_manifest_matches_token_boundaries(self):
        rows = [{"body": "a\tb"}, {"body": None}, {"body": "三 四 五"}, {}, {"body": 42}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mix.jsonl"
            paths, count, tokens = write_streamed_jsonl_shards(
                iter(rows),
                str(output),
                budget=2,
                text_field="body",
                token_counter=build_token_counter(),
                publish_manifest=True,
            )
            self.assertEqual((count, tokens), (5, 6))
            manifest = json.loads(shard_manifest_path(output).read_text(encoding="utf-8"))
            entries = manifest["shards"]
            self.assertEqual([entry["tokens"] for entry in entries], [2, 3, 1])
            self.assertEqual([entry["rows"] for entry in entries], [2, 1, 2])
            self.assertEqual([str(output.parent / entry["path"]) for entry in entries], paths)
            restored = []
            for entry, path in zip(entries, paths):
                payload = Path(path).read_bytes()
                self.assertEqual(entry["bytes"], len(payload))
                self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
                restored.extend(json.loads(line) for line in payload.splitlines())
            self.assertEqual(restored, rows)

    def _snapshot_tree(self, root: Path):
        return {
            path.relative_to(root).as_posix(): (path.stat().st_size, path.stat().st_mtime_ns, path.read_bytes())
            for path in sorted(root.rglob("*"))
            if path.is_file()
        }

    def _publish(self, root: Path, name: str, rows, **kwargs):
        root.mkdir(parents=True, exist_ok=True)
        output = root / name
        _, count, tokens = write_streamed_jsonl_shards(iter(rows), str(output), publish_manifest=True, **kwargs)
        return shard_manifest_path(output), count, tokens

    def _write_manifest(self, root: Path, name: str, shards=None, **header):
        payload = {"version": 1, "format": "jsonl", "token_budget": 10, **header}
        if "shards" not in payload:
            payload["shards"] = [] if shards is None else shards
        if "rows" not in payload:
            payload["rows"] = sum(s.get("rows", 0) for s in payload["shards"] if isinstance(s, dict))
        if "tokens" not in payload:
            payload["tokens"] = sum(s.get("tokens", 0) for s in payload["shards"] if isinstance(s, dict))
        path = root / name
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def _shard_entry(self, name: str, payload: bytes, rows: int, tokens: int, **extra):
        return {
            "path": name,
            "rows": rows,
            "tokens": tokens,
            "bytes": len(payload),
            "sha256": hashlib.sha256(payload).hexdigest(),
            **extra,
        }

    def test_verify_manifest_normal_order_posix_and_multigen(self):
        rows = [
            {"id": 0, "body": "alpha beta"},
            {"id": 1, "body": "gamma"},
            {"id": 2, "body": "delta epsilon zeta"},
            {"id": 3, "body": "eta"},
            {"id": 4, "body": "theta iota"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            root = base / "bundle"
            manifest_file, count, tokens = self._publish(
                root,
                "mix.jsonl",
                rows,
                budget=25,
                text_field="body",
                token_counter=lambda text: len(text) * 7,
            )
            before = self._snapshot_tree(root)

            report = verify_jsonl_manifest(manifest_file)
            self.assertIsInstance(report, ManifestVerificationReport)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual((report.version, report.format, report.token_budget), (1, "jsonl", 25))
            self.assertEqual((report.expected_rows, report.actual_rows), (count, count))
            self.assertEqual((report.expected_tokens, report.declared_tokens), (tokens, tokens))
            self.assertEqual((report.shard_count, report.verified_shards, report.failed_shards), (5, 5, 0))
            self.assertEqual(report.issues, ())
            self.assertTrue(all(Path(s.file_path).is_relative_to(root.resolve()) for s in report.shards))
            self.assertEqual(self._snapshot_tree(root), before)

            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            order = [4, 0, 2, 1, 3]
            reordered_file = self._write_manifest(
                root, "reordered.manifest.json", [manifest["shards"][i] for i in order]
            )
            reordered_report = verify_jsonl_manifest(reordered_file)
            self.assertTrue(reordered_report.ok, reordered_report.issues)
            self.assertEqual(
                [shard.path for shard in reordered_report.shards], [manifest["shards"][i]["path"] for i in order]
            )
            self.assertEqual([shard.index for shard in reordered_report.shards], [0, 1, 2, 3, 4])

            v2_manifest, _, _ = self._publish(base / "gen_src", "mix.jsonl", rows[:2], budget=5)
            v2_data = json.loads(v2_manifest.read_text(encoding="utf-8"))
            v2_gen = Path(v2_data["shards"][0]["path"]).parent.name
            shutil.move(str(v2_manifest.parent / v2_gen), str(root / v2_gen))
            shutil.move(str(v2_manifest), str(root / "v2.manifest.json"))
            moved_both = base / "moved_both"
            shutil.move(str(root), str(moved_both))
            self.assertTrue(verify_jsonl_manifest(moved_both / "mix.jsonl.manifest.json").ok)
            self.assertTrue(verify_jsonl_manifest(moved_both / "v2.manifest.json").ok)

            if os.name != "nt":
                colon_manifest, _, _ = self._publish(moved_both, "a:b.jsonl", [{"text": "ok"}], budget=2)
                self.assertTrue(verify_jsonl_manifest(colon_manifest).ok)

    def test_verify_manifest_empty_shard_set(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_file, _, _ = self._publish(root, "empty.jsonl", [], budget=4)

            report = verify_jsonl_manifest(manifest_file)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual((report.shard_count, report.verified_shards, report.failed_shards), (0, 0, 0))
            self.assertEqual((report.expected_rows, report.actual_rows), (0, 0))
            self.assertEqual((report.expected_tokens, report.declared_tokens), (0, 0))
            self.assertEqual(report.shards, ())
            self.assertEqual(report.issues, ())

            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            for field, value, expected_codes in [
                ("rows", 1, ["summary_rows_mismatch"]),
                ("tokens", 3, ["invalid_manifest", "summary_tokens_mismatch"]),
            ]:
                with self.subTest(field=field):
                    bad_report = verify_jsonl_manifest(
                        self._write_manifest(root, f"bad_{field}.json", **{**manifest, field: value})
                    )
                    self.assertFalse(bad_report.ok)
                    self.assertEqual([issue.code for issue in bad_report.issues], expected_codes)

            zero_manifest, _, _ = self._publish(root, "zero.jsonl", [{"text": ""}, {}], budget=1)
            zero_report = verify_jsonl_manifest(zero_manifest)
            self.assertTrue(zero_report.ok, zero_report.issues)
            self.assertEqual((zero_report.shard_count, zero_report.actual_rows, zero_report.expected_tokens), (1, 2, 0))

    def test_verify_manifest_after_moving_export_directory(self):
        rows = [{"id": i, "text": f"row{i} sample"} for i in range(6)]
        with tempfile.TemporaryDirectory() as directory:
            origin = Path(directory) / "origin"
            moved = Path(directory) / "relocated" / "bundle"
            self._publish(origin, "mixed.jsonl", rows, budget=4)
            moved.parent.mkdir(parents=True)
            shutil.move(str(origin), str(moved))
            self.assertFalse(origin.exists())

            moved_manifest = shard_manifest_path(moved / "mixed.jsonl")
            report = verify_jsonl_manifest(moved_manifest)
            self.assertTrue(report.ok, report.issues)
            self.assertEqual((report.shard_count, report.actual_rows), (3, 6))
            moved_root = moved.resolve()
            for shard in report.shards:
                self.assertTrue(shard.ok)
                self.assertTrue(Path(shard.file_path).is_relative_to(moved_root))
            if os.name != "nt":
                self.assertTrue(verify_jsonl_manifest("//" + str(moved_manifest.resolve())).ok)

    def test_verify_manifest_shards_dir_and_directory_swaps(self):
        rows_v1 = [{"id": i, "text": f"v1_{i}"} for i in range(6)]
        rows_v2 = [{"id": 100 + i, "text": f"v2_replacement_{i}"} for i in range(6)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            origin = root / "origin"
            manifest_file, _, _ = self._publish(origin, "mixed.jsonl", rows_v1, budget=2)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
            gen_name = Path(manifest["shards"][0]["path"]).parent.name

            alt_root = root / "alt_storage"
            alt_root.mkdir()
            shutil.move(str(origin / gen_name), str(alt_root / gen_name))

            missing_in_origin = verify_jsonl_manifest(manifest_file)
            self.assertFalse(missing_in_origin.ok)
            self.assertEqual(missing_in_origin.failed_shards, 3)
            self.assertTrue(all(issue.code == "missing_file" for issue in missing_in_origin.issues))

            ok_alt = verify_jsonl_manifest(manifest_file, shards_dir=alt_root)
            self.assertTrue(ok_alt.ok, ok_alt.issues)
            self.assertEqual(ok_alt.shards_dir, str(alt_root))

            other_dir = root / "other_run"
            other_manifest_file, _, _ = self._publish(other_dir, "mixed.jsonl", rows_v2, budget=2)
            wrong_root = verify_jsonl_manifest(manifest_file, shards_dir=other_dir)
            self.assertFalse(wrong_root.ok)
            self.assertEqual([issue.code for issue in wrong_root.issues], ["missing_file"] * 3)

            other_manifest = json.loads(other_manifest_file.read_text(encoding="utf-8"))
            other_gen_name = Path(other_manifest["shards"][0]["path"]).parent.name
            shutil.copytree(other_dir / other_gen_name, origin / gen_name)
            swapped = verify_jsonl_manifest(manifest_file)
            self.assertFalse(swapped.ok)
            self.assertEqual(swapped.failed_shards, 3)
            self.assertTrue(all(not shard.ok for shard in swapped.shards))

            shutil.rmtree(origin / gen_name)
            shutil.copytree(alt_root / gen_name, origin / gen_name)
            p0 = origin / manifest["shards"][0]["path"]
            p1 = origin / manifest["shards"][1]["path"]
            b0, b1 = p0.read_bytes(), p1.read_bytes()
            p0.write_bytes(b1)
            p1.write_bytes(b0)
            swapped_order = verify_jsonl_manifest(manifest_file)
            self.assertFalse(swapped_order.ok)
            self.assertEqual([shard.index for shard in swapped_order.shards if not shard.ok], [0, 1])

            missing_dir_report = verify_jsonl_manifest(manifest_file, shards_dir=root / "does_not_exist")
            self.assertFalse(missing_dir_report.ok)
            self.assertEqual([issue.code for issue in missing_dir_report.issues], ["missing_shards_dir"])

            not_a_dir = root / "plain_file.txt"
            not_a_dir.write_text("x", encoding="utf-8")
            invalid_dir_report = verify_jsonl_manifest(manifest_file, shards_dir=not_a_dir)
            self.assertFalse(invalid_dir_report.ok)
            self.assertEqual([issue.code for issue in invalid_dir_report.issues], ["invalid_shards_dir"])

            if hasattr(os, "mkfifo") and os.geteuid() != 0:
                fifo_dir = root / "fifo_dir"
                os.mkfifo(fifo_dir)
                fifo_dir_report = verify_jsonl_manifest(manifest_file, shards_dir=fifo_dir)
                self.assertEqual([issue.code for issue in fifo_dir_report.issues], ["invalid_shards_dir"])

                locked = root / "locked"
                locked_sub = locked / "sub"
                locked_sub.mkdir(parents=True)
                locked.chmod(0)
                try:
                    locked_report = verify_jsonl_manifest(manifest_file, shards_dir=locked_sub)
                    self.assertEqual([issue.code for issue in locked_report.issues], ["read_error"])
                finally:
                    locked.chmod(0o700)

    def test_verify_manifest_missing_truncated_and_corrupted_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing_manifest, _, _ = self._publish(
                root / "m", "mix.jsonl", [{"id": i, "text": f"t{i}"} for i in range(6)], budget=2
            )
            m_data = json.loads(missing_manifest.read_text(encoding="utf-8"))
            missing_rel = m_data["shards"][1]["path"]
            saved = (missing_manifest.parent / missing_rel).read_bytes()
            (missing_manifest.parent / missing_rel).unlink()
            rep_missing = verify_jsonl_manifest(missing_manifest)
            self.assertFalse(rep_missing.ok)
            self.assertEqual(
                (rep_missing.shard_count, rep_missing.verified_shards, rep_missing.failed_shards), (3, 2, 1)
            )
            self.assertIsNone(rep_missing.actual_rows)
            self.assertEqual([s.ok for s in rep_missing.shards], [True, False, True])
            self.assertEqual(
                [(i.shard_index, i.path, i.code) for i in rep_missing.issues], [(1, missing_rel, "missing_file")]
            )
            (missing_manifest.parent / missing_rel).write_bytes(saved)

            s0 = missing_manifest.parent / m_data["shards"][0]["path"]
            orig_s0 = s0.read_bytes()
            mutated = orig_s0.replace(b"t0", b"tX", 1)
            self.assertEqual(len(mutated), len(orig_s0))
            s0.write_bytes(mutated)
            rep_hash = verify_jsonl_manifest(missing_manifest)
            self.assertEqual([i.code for i in rep_hash.shards[0].issues], ["sha256_mismatch"])
            self.assertEqual(rep_hash.shards[0].actual_bytes, len(orig_s0))
            s0.write_bytes(orig_s0)

            for label, rows_in, budget, transform, expected_codes in [
                (
                    "multi_line",
                    [{"text": "a"}, {"text": "b"}],
                    10,
                    lambda b: b.splitlines(keepends=True)[0],
                    ["bytes_mismatch", "sha256_mismatch", "row_count_mismatch", "summary_rows_mismatch"],
                ),
                ("single_mid", [{"text": "hello world"}], 10, lambda b: b[:-4], ["bytes_mismatch", "sha256_mismatch"]),
                ("strip_nl", [{"text": "hello"}], 10, lambda b: b.rstrip(b"\n"), ["bytes_mismatch", "sha256_mismatch"]),
                (
                    "zero_bytes",
                    [{"text": "hello"}],
                    10,
                    lambda b: b"",
                    ["bytes_mismatch", "sha256_mismatch", "row_count_mismatch", "summary_rows_mismatch"],
                ),
            ]:
                with self.subTest(truncation=label):
                    t_manifest, _, _ = self._publish(root / f"trunc_{label}", "mix.jsonl", rows_in, budget=budget)
                    t_data = json.loads(t_manifest.read_text(encoding="utf-8"))
                    target = t_manifest.parent / t_data["shards"][0]["path"]
                    target.write_bytes(transform(target.read_bytes()))
                    rep = verify_jsonl_manifest(t_manifest)
                    self.assertFalse(rep.ok)
                    self.assertEqual([i.code for i in rep.issues], expected_codes)

            row_manifest, _, _ = self._publish(
                root / "rows", "mix.jsonl", [{"id": i, "text": f"w{i}"} for i in range(4)], budget=2
            )
            row_data = json.loads(row_manifest.read_text(encoding="utf-8"))
            row_s0 = row_manifest.parent / row_data["shards"][0]["path"]
            orig_row_s0 = row_s0.read_bytes()
            row_s0.write_bytes(orig_row_s0 + b'{"id": 99, "text": "extra"}\n')
            rep_extra = verify_jsonl_manifest(row_manifest)
            self.assertEqual(
                [i.code for i in rep_extra.issues],
                ["bytes_mismatch", "sha256_mismatch", "row_count_mismatch", "summary_rows_mismatch"],
            )
            self.assertEqual(rep_extra.actual_rows, 5)
            row_s0.write_bytes(orig_row_s0)

            cancel_file = self._write_manifest(
                root / "rows",
                "cancel.json",
                [dict(row_data["shards"][0], rows=3), dict(row_data["shards"][1], rows=1)],
                rows=4,
            )
            rep_cancel = verify_jsonl_manifest(cancel_file)
            self.assertEqual(
                [(i.shard_index, i.code) for i in rep_cancel.issues],
                [(0, "row_count_mismatch"), (1, "row_count_mismatch")],
            )

            for field, bad_val, expected_code in [
                ("rows", 99, "summary_rows_mismatch"),
                ("tokens", 99, "summary_tokens_mismatch"),
            ]:
                with self.subTest(summary=field):
                    bad_sum = self._write_manifest(root / "rows", f"sum_{field}.json", **{**row_data, field: bad_val})
                    rep_sum = verify_jsonl_manifest(bad_sum)
                    self.assertTrue(all(s.ok for s in rep_sum.shards))
                    self.assertEqual([i.code for i in rep_sum.issues], [expected_code])

    def test_verify_manifest_duplicate_entries(self):
        rows = [{"id": i, "text": f"a{i} b{i}"} for i in range(4)]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_file, _, _ = self._publish(root, "mixed.jsonl", rows, budget=4)
            manifest = json.loads(manifest_file.read_text(encoding="utf-8"))

            gen_dir = manifest_file.parent / Path(manifest["shards"][0]["path"]).parent.name
            (manifest_file.parent / "alias").symlink_to(gen_dir.name)
            alias_path = f"alias/{Path(manifest['shards'][0]['path']).name}"

            for idx, dup_path in enumerate(
                [manifest["shards"][0]["path"], f"./{manifest['shards'][0]['path']}", alias_path]
            ):
                with self.subTest(duplicate_path=dup_path):
                    dup_entry = dict(manifest["shards"][0], path=dup_path)
                    tampered = dict(
                        manifest,
                        rows=manifest["rows"] + dup_entry["rows"],
                        tokens=manifest["tokens"] + dup_entry["tokens"],
                        shards=[manifest["shards"][0], dup_entry, manifest["shards"][1]],
                    )
                    dup_file = self._write_manifest(root, f"dup_{idx}.json", **tampered)
                    report = verify_jsonl_manifest(dup_file)
                    self.assertFalse(report.ok)
                    self.assertEqual([shard.ok for shard in report.shards], [True, False, True])
                    self.assertEqual([issue.code for issue in report.issues], ["duplicate_path"])
                    self.assertEqual(report.issues[0].shard_index, 1)
                    self.assertIsNone(report.issues[0].actual)

            shard0_rel = manifest["shards"][0]["path"]
            swapped_case = shard0_rel.upper() if shard0_rel != shard0_rel.upper() else shard0_rel.lower()
            if (root / swapped_case).exists():
                case_dup = dict(manifest["shards"][0], path=swapped_case)
                case_file = self._write_manifest(
                    root,
                    "dup_case.json",
                    [manifest["shards"][0], case_dup, manifest["shards"][1]],
                    rows=manifest["rows"] + case_dup["rows"],
                    tokens=manifest["tokens"] + case_dup["tokens"],
                )
                self.assertEqual([i.code for i in verify_jsonl_manifest(case_file).issues], ["duplicate_path"])

            same_manifest, _, _ = self._publish(
                root / "same", "identical.jsonl", [{"text": "same"}, {"text": "same"}], budget=1
            )
            same_report = verify_jsonl_manifest(same_manifest)
            self.assertTrue(same_report.ok, same_report.issues)
            self.assertEqual(same_report.shard_count, 2)

    def test_verify_manifest_non_ascii_streaming_chunks_and_memory(self):
        rows = [
            {"id": i, "text": f"chunk-{i} 三 四 五 日本語 é 🚀\u2028line\u2029\u0085" + ("x" * 25)} for i in range(6)
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_file, _, _ = self._publish(root / "目录_日本語", "混合_é.JSONL", rows, budget=2)
            for chunk_size in (1, 2, 3, 7, 64 * 1024):
                with self.subTest(chunk_size=chunk_size):
                    report = verify_jsonl_manifest(manifest_file, chunk_size=chunk_size)
                    self.assertTrue(report.ok, report.issues)
                    self.assertEqual(report.actual_rows, 6)

            no_nl = root / "no_nl.jsonl"
            payload = b'{"text": "a"}\n{"text": "b"}'
            no_nl.write_bytes(payload)
            no_nl_manifest = self._write_manifest(root, "no_nl.json", [self._shard_entry(no_nl.name, payload, 2, 2)])
            self.assertTrue(verify_jsonl_manifest(no_nl_manifest, chunk_size=5).ok)
            no_nl.write_bytes(payload + b"\n")
            no_nl_report = verify_jsonl_manifest(no_nl_manifest, chunk_size=5)
            self.assertFalse(no_nl_report.ok)
            self.assertEqual(no_nl_report.shards[0].actual_rows, 2)

            line = ('{"text": "' + "word " * 2048 + '"}\n').encode("utf-8")
            big_payload = line * 600
            big_shard = root / "big.jsonl"
            big_shard.write_bytes(big_payload)
            big_manifest = self._write_manifest(
                root, "big.json", [self._shard_entry(big_shard.name, big_payload, 600, 600)]
            )
            tracemalloc.start()
            try:
                big_report = verify_jsonl_manifest(big_manifest, chunk_size=64 * 1024)
                _, peak_bytes = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertTrue(big_report.ok, big_report.issues)
            self.assertEqual(big_report.actual_rows, 600)
            self.assertLess(peak_bytes, 1024 * 1024)

    def test_verify_manifest_rejects_remote_unsafe_and_symlink_escapes(self):
        for remote in (
            "s3://bucket/mixed.jsonl.manifest.json",
            " s3://bucket/mixed.jsonl.manifest.json",
            "https://example.com/mixed.jsonl.manifest.json",
            "file:///tmp/mixed.jsonl.manifest.json",
            r"\\server\share\mixed.jsonl.manifest.json",
            "//server/share/mixed.jsonl.manifest.json",
        ):
            with self.subTest(remote=remote), self.assertRaisesRegex(ValueError, "local"):
                verify_jsonl_manifest(remote)
            with self.subTest(remote_shards_dir=remote), self.assertRaisesRegex(ValueError, "local"):
                verify_jsonl_manifest("mixed.jsonl.manifest.json", shards_dir=remote)

        for bad_chunk in (0, -1, True):
            with self.subTest(chunk_size=bad_chunk), self.assertRaisesRegex(ValueError, "chunk_size"):
                verify_jsonl_manifest("mixed.jsonl.manifest.json", chunk_size=bad_chunk)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            bundle = root / "bundle"
            bundle.mkdir()
            outside = root / "outside.jsonl"
            payload = b'{"text": "secret"}\n'
            outside.write_bytes(payload)
            entry = self._shard_entry("s.jsonl", payload, 1, 1)
            for idx, bad_path in enumerate(
                [
                    "../outside.jsonl",
                    "sub/../../outside.jsonl",
                    str(outside),
                    "s3://bucket/shard.jsonl",
                    r"C:\data\shard.jsonl",
                    "C:/data/shard.jsonl",
                    r"sub\shard.jsonl",
                    "",
                    ".",
                    "dir/",
                ]
            ):
                with self.subTest(bad_path=bad_path):
                    manifest_file = self._write_manifest(bundle, f"unsafe_{idx}.json", [{**entry, "path": bad_path}])
                    report = verify_jsonl_manifest(manifest_file)
                    self.assertFalse(report.ok)
                    self.assertEqual([issue.code for issue in report.issues], ["invalid_path"])

            (bundle / "escape.jsonl").symlink_to(outside)
            outside_dir = root / "outside_dir"
            outside_dir.mkdir()
            (outside_dir / "s.jsonl").write_bytes(payload)
            (bundle / "gen_link").symlink_to(outside_dir)
            (bundle / "loop_a.jsonl").symlink_to("loop_b.jsonl")
            (bundle / "loop_b.jsonl").symlink_to("loop_a.jsonl")
            for symlink_rel in ("escape.jsonl", "gen_link/s.jsonl", "loop_a.jsonl"):
                with self.subTest(symlink_rel=symlink_rel):
                    m_file = self._write_manifest(
                        bundle, f"sym_{symlink_rel.replace('/', '_')}.json", [{**entry, "path": symlink_rel}]
                    )
                    self.assertEqual([i.code for i in verify_jsonl_manifest(m_file).issues], ["invalid_path"])

    def test_verify_manifest_invalid_schema_fifo_permissions_and_consistency(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            missing_report = verify_jsonl_manifest(root / "missing.manifest.json")
            self.assertFalse(missing_report.ok)
            self.assertEqual([issue.code for issue in missing_report.issues], ["missing_manifest"])

            dir_manifest_report = verify_jsonl_manifest(root)
            self.assertFalse(dir_manifest_report.ok)
            self.assertEqual([issue.code for issue in dir_manifest_report.issues], ["invalid_manifest"])

            bad_utf8 = root / "bad_utf8.manifest.json"
            bad_utf8.write_bytes(b"\xff\xfe")
            for idx, path_or_raw in enumerate(["{bad json", "[]", '{"version": 1, "rows": NaN}', bad_utf8]):
                with self.subTest(raw=path_or_raw):
                    if isinstance(path_or_raw, Path):
                        target = path_or_raw
                    else:
                        target = root / f"bad_json_{idx}.manifest.json"
                        target.write_text(path_or_raw, encoding="utf-8")
                    report = verify_jsonl_manifest(target)
                    self.assertFalse(report.ok)
                    self.assertEqual([issue.code for issue in report.issues], ["invalid_manifest"])

            for idx, (header, expected_code) in enumerate(
                [
                    ({"version": 2}, "unsupported_version"),
                    ({"version": True}, "unsupported_version"),
                    ({"format": "parquet"}, "unsupported_format"),
                    ({"token_budget": 0}, "invalid_manifest"),
                    ({"rows": True}, "invalid_manifest"),
                    ({"rows": 0, "tokens": 5}, "invalid_manifest"),
                    ({"shards": {}}, "invalid_manifest"),
                ]
            ):
                with self.subTest(expected_code=expected_code, idx=idx):
                    kw = {"rows": 0, "tokens": 0, "shards": [], **header}
                    path = self._write_manifest(root, f"schema_{idx}.json", kw.pop("shards"), **kw)
                    report = verify_jsonl_manifest(path)
                    self.assertFalse(report.ok)
                    self.assertIn(expected_code, [issue.code for issue in report.issues])

            missing_budget = self._write_manifest(root, "no_budget.json", [])
            missing_budget.write_text(
                json.dumps({"version": 1, "format": "jsonl", "rows": 0, "tokens": 0, "shards": []}), encoding="utf-8"
            )
            self.assertEqual([i.code for i in verify_jsonl_manifest(missing_budget).issues], ["invalid_manifest"])

            (root / "shard_dir").mkdir()
            empty_entry = {"rows": 0, "tokens": 0, "bytes": 0, "sha256": hashlib.sha256(b"").hexdigest()}
            dir_shard_manifest = self._write_manifest(root, "dir_shard.json", [{**empty_entry, "path": "shard_dir"}])
            dir_shard_report = verify_jsonl_manifest(dir_shard_manifest)
            self.assertFalse(dir_shard_report.ok)
            self.assertEqual([issue.code for issue in dir_shard_report.issues], ["not_a_file"])

            if hasattr(os, "mkfifo"):
                os.mkfifo(root / "pipe.jsonl")
                fifo_manifest = self._write_manifest(root, "fifo.json", [{**empty_entry, "path": "pipe.jsonl"}])
                self.assertEqual([i.code for i in verify_jsonl_manifest(fifo_manifest).issues], ["not_a_file"])

                fifo_manifest_path = root / "manifest_pipe.json"
                os.mkfifo(fifo_manifest_path)
                self.assertEqual(
                    [i.code for i in verify_jsonl_manifest(fifo_manifest_path).issues], ["invalid_manifest"]
                )

            if os.geteuid() != 0:
                locked = root / "locked_manifest_dir"
                locked.mkdir()
                locked_manifest = self._write_manifest(locked, "m.json", [])
                locked.chmod(0)
                try:
                    self.assertEqual([i.code for i in verify_jsonl_manifest(locked_manifest).issues], ["read_error"])
                finally:
                    locked.chmod(0o700)

            zero_file = root / "empty.jsonl"
            zero_file.write_bytes(b"")
            e0 = self._shard_entry("empty.jsonl", b"", 0, 0)
            for name, shards_in, header_in, must_include in [
                ("sha_nl", [{**e0, "sha256": e0["sha256"] + "\n"}], {}, [("invalid_shard_entry", 0)]),
                (
                    "zero_row_tok",
                    [{**e0, "tokens": 5}],
                    {"rows": 0, "tokens": 5},
                    [("invalid_shard_entry", 0), ("invalid_manifest", None)],
                ),
                (
                    "decoupled_summary",
                    [{**e0, "rows": 1, "tokens": "bad"}],
                    {"rows": 99, "tokens": 99},
                    [("invalid_shard_entry", 0), ("summary_rows_mismatch", None)],
                ),
                (
                    "bad_meta",
                    [self._shard_entry("missing.jsonl", b"", True, -1, bytes="10", sha256="not-hex")],
                    {"rows": 1, "tokens": 1},
                    [("invalid_shard_entry", 0)],
                ),
            ]:
                with self.subTest(case=name):
                    m_file = self._write_manifest(root, f"{name}.json", shards_in, **header_in)
                    rep = verify_jsonl_manifest(m_file)
                    self.assertFalse(rep.ok)
                    pairs = [(i.code, i.shard_index) for i in rep.issues]
                    for item in must_include:
                        self.assertIn(item, pairs)

            real_manifest, _, _ = self._publish(
                root / "mixed_faults", "mix.jsonl", [{"text": "ok a"}, {"text": "ok b"}], budget=2
            )
            real_data = json.loads(real_manifest.read_text(encoding="utf-8"))
            mf_dir = real_manifest.parent
            (mf_dir / "adir").mkdir()
            mixed = self._write_manifest(
                mf_dir,
                "mixed_faults.json",
                [
                    real_data["shards"][0],
                    real_data["shards"][0],
                    {**e0, "path": "adir"},
                    "not-a-dict",
                    {**e0, "path": "../outside.jsonl"},
                    real_data["shards"][1],
                ],
                rows=99,
                tokens=99,
            )
            rep_mixed = verify_jsonl_manifest(mixed)
            self.assertEqual([s.ok for s in rep_mixed.shards], [True, False, False, False, False, True])
            self.assertEqual(
                [(i.shard_index, i.code) for s in rep_mixed.shards[1:5] for i in s.issues],
                [(1, "duplicate_path"), (2, "not_a_file"), (3, "invalid_shard_entry"), (4, "invalid_path")],
            )


if __name__ == "__main__":
    unittest.main()
