import hashlib
import importlib.util
import io
import json
import os
import random
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stderr
from datetime import date, datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
from datasets import Dataset, concatenate_datasets

from data_juicer.utils.data_mixture import (
    quality_weighted_rows,
    shard_manifest_path,
    shuffle_rows,
    token_budget_shards,
    write_jsonl_shards,
    write_streamed_jsonl_shards,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class DataMixtureTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        # tests/run.py exposes tests/tools as "tools" during discovery.
        script = Path(__file__).resolve().parents[2] / "tools/postprocess/data_mixture.py"
        spec = importlib.util.spec_from_file_location("data_mixture", script)
        self.mixture = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mixture)

    def _check_export(self, budget, expected):
        for prefix in ("source", "source with spaces"):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                sources = []
                for source in ("a", "b"):
                    path = root / f"{prefix}_{source}.jsonl"
                    path.write_text(
                        "".join(json.dumps({"text": f"{source}-{i}", "source": source}) + "\n" for i in range(12)),
                        encoding="utf-8",
                    )
                    sources.append(path.as_posix())
                output = root / "mixed.jsonl"
                argv = [
                    "data_mixture.py",
                    "--data_path",
                    "1",
                    sources[0],
                    "3",
                    sources[1],
                    "--export_path",
                    str(output),
                    "--num_proc",
                    "1",
                ]
                if budget is not None:
                    argv.extend(["--max_samples", str(budget)])
                with patch.object(sys, "argv", argv):
                    self.mixture.run_mixture()
                rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
                self.assertEqual(Counter(row["source"] for row in rows), expected)
                self.assertTrue(all(row["text"] in {f'{row["source"]}-{i}' for i in range(12)} for row in rows))

    def test_export_without_budget(self):
        self._check_export(None, {"a": 12, "b": 12})

    def test_export_weighted_undersampling(self):
        self._check_export(8, {"a": 2, "b": 6})

    def test_export_weighted_oversampling(self):
        self._check_export(20, {"a": 5, "b": 15})

    def test_seed_controls_per_source_selection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for name in ("a", "b"):
                path = root / f"{name}.jsonl"
                path.write_text("".join(json.dumps({"text": f"{name}{i}"}) + "\n" for i in range(8)), encoding="utf-8")
                sources.append(path.as_posix())
            out = root / "mixed.jsonl"
            argv = [
                "data_mixture.py",
                "--data_path",
                "1",
                sources[0],
                "3",
                sources[1],
                "--max_samples",
                "14",
                "--export_path",
                str(out),
                "--num_proc",
                "1",
            ]
            for seed in (None, 42, 17):
                with (
                    self.subTest(seed=seed),
                    patch.object(sys, "argv", argv + ([] if seed is None else ["--seed", str(seed)])),
                ):
                    self.mixture.run_mixture()
                    ids = [json.loads(line)["text"] for line in out.read_text(encoding="utf-8").splitlines()]
                    # First source draws four rows; second uses one full cycle plus two.
                    cycle = list(
                        Dataset.from_dict({"i": list(range(8))}).shuffle(seed=42 if seed is None else seed)["i"]
                    )
                    self.assertEqual(ids, [f"a{i}" for i in cycle[:4]] + [f"b{i}" for i in cycle + cycle[:2]])

    def test_reject_nonpositive_sample_budget(self):
        for budget in ("0", "-1"):
            with self.subTest(budget=budget):
                stderr = io.StringIO()
                with patch.object(
                    sys, "argv", ["data_mixture.py", "--data_path", "unused.jsonl", "--max_samples", budget]
                ):
                    with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
                        self.mixture.parse_args()
                self.assertEqual(error.exception.code, 2)
                self.assertIn("--max_samples must be a positive integer", stderr.getvalue())

    def test_reject_token_shard_without_budget(self):
        argv = ["data_mixture.py", "--data_path", "unused.jsonl", "--shard_by_tokens"]
        with patch.object(sys, "argv", argv):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                self.mixture.parse_args()
        self.assertEqual(error.exception.code, 2)

    def test_token_shards_reject_non_jsonl_destination_before_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            for suffix in (".parquet", ".json"):
                with self.subTest(suffix=suffix):
                    out = Path(directory) / f"mixed{suffix}"
                    out.write_bytes(b"existing output")
                    argv = [
                        "data_mixture.py",
                        "--data_path",
                        "missing.jsonl",
                        "--export_path",
                        str(out),
                        "--shard_by_tokens",
                        "--token_budget",
                        "10",
                    ]
                    with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()) as stderr:
                        with self.assertRaises(SystemExit) as error:
                            self.mixture.run_mixture()
                    self.assertEqual(error.exception.code, 2)
                    self.assertIn("--shard_by_tokens requires a .jsonl export path", stderr.getvalue())
                    self.assertEqual(out.read_bytes(), b"existing output")

    def test_token_shards_reject_remote_destination_before_loading(self):
        argv = [
            "data_mixture.py",
            "--data_path",
            "missing.jsonl",
            "--export_path",
            "s3://review-example/out.jsonl",
            "--shard_by_tokens",
            "--token_budget",
            "10",
        ]
        with patch.object(sys, "argv", argv), redirect_stderr(io.StringIO()) as stderr:
            with self.assertRaises(SystemExit) as error:
                self.mixture.run_mixture()
        self.assertEqual(error.exception.code, 2)
        self.assertIn("local", stderr.getvalue())

    def test_token_shards_match_regular_jsonl_for_parquet_dates(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "dates.parquet"
            stamp = datetime(2024, 2, 29, 12, 30, tzinfo=timezone.utc)
            row = {"text": "hello", "meta": {"day": date(2024, 2, 29)}, "timestamp": stamp}
            pq.write_table(pa.Table.from_pylist([row]), source)
            for name, flags in [("regular", []), ("tokens", ["--shard_by_tokens", "--token_budget", "10"])]:
                output = source.with_name(f"{name}.jsonl")
                argv = [
                    "data_mixture.py",
                    "--data_path",
                    source.as_posix(),
                    "--export_path",
                    str(output),
                    "--num_proc",
                    "1",
                    *flags,
                ]
                with patch.object(sys, "argv", argv):
                    self.mixture.run_mixture()
                self.assertEqual(
                    json.loads(output.read_text(encoding="utf-8")),
                    {"text": "hello", "meta": {"day": "2024-02-29"}, "timestamp": stamp.isoformat()},
                )

    def test_token_budget_shards_respect_budget(self):
        rows = [{"text": f"r{i}"} for i in range(4)]
        shards = token_budget_shards(rows, [3, 3, 3, 3], budget=6)
        self.assertEqual([len(shard) for shard in shards], [2, 2])

    def test_token_budget_shards_allow_oversized_row(self):
        rows = [{"text": "big"}, {"text": "small"}]
        shards = token_budget_shards(rows, [100, 1], budget=10)
        self.assertEqual([len(shard) for shard in shards], [1, 1])

    def test_token_budget_shards_keep_small_tail_within_budget(self):
        rows = [{"text": "a"}, {"text": "b"}]
        shards = token_budget_shards(rows, [9, 2], budget=10)
        self.assertEqual(shards, [[rows[0]], [rows[1]]])

    def test_shuffle_rows_is_deterministic(self):
        rows = [{"i": i} for i in range(30)]
        first = shuffle_rows(rows, seed=42)
        second = shuffle_rows(rows, seed=42)
        other = shuffle_rows(rows, seed=43)
        self.assertEqual(first, second)
        self.assertNotEqual([r["i"] for r in first], [r["i"] for r in other])

    def test_quality_weighted_rows_prefers_high_quality(self):
        rows = [{"q": 0.0, "i": i} for i in range(100)] + [{"q": 1.0, "i": 100 + i} for i in range(100)]
        ordered = quality_weighted_rows(rows, "q", alpha=2.0, seed=7)
        high_in_top50 = sum(1 for row in ordered[:50] if row["q"] == 1.0)
        self.assertGreater(high_in_top50, 35)

    def test_quality_weighted_rows_handles_large_weights(self):
        rows = [{"quality": quality, "id": index} for index, quality in enumerate([1e300, 0, 1e300, 0, 1e300, 0])]
        rng = random.Random(17)
        expected = sorted(rows, key=lambda row: (row["quality"], rng.random()), reverse=True)
        self.assertEqual(quality_weighted_rows(rows, "quality", alpha=1e308, seed=17), expected)

    def test_nonfinite_quality_weights_are_rejected(self):
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "finite"):
                    quality_weighted_rows([{"quality": 1}], "quality", alpha=float(value))
                argv = ["data_mixture.py", "--data_path", "input.jsonl", "--export_path", "out.jsonl"]
                with (
                    patch.object(sys, "argv", [*argv, f"--quality_weight={value}"]),
                    redirect_stderr(io.StringIO()) as error,
                ):
                    with self.assertRaises(SystemExit) as exc:
                        self.mixture.parse_args()
                    self.assertEqual(exc.exception.code, 2)
                    self.assertIn("quality_weight must be finite", error.getvalue())

    def test_write_jsonl_shards_names(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mixed.jsonl"
            written = write_jsonl_shards([[{"a": 1}], [{"a": 2}]], str(output))
            self.assertEqual([Path(p).name for p in written], ["mixed-00000.jsonl", "mixed-00001.jsonl"])
            self.assertEqual(json.loads(Path(written[1]).read_text(encoding="utf-8")), {"a": 2})

    def test_export_token_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = []
            for source in ("a", "b"):
                path = root / f"{source}.jsonl"
                path.write_text(
                    "".join(json.dumps({"text": "w w w", "source": source}) + "\n" for _ in range(10)),
                    encoding="utf-8",
                )
                sources.append(path.as_posix())
            output = root / "mixed.jsonl"
            argv = [
                "data_mixture.py",
                "--data_path",
                "1",
                sources[0],
                "1",
                sources[1],
                "--export_path",
                str(output),
                "--num_proc",
                "1",
                "--shard_by_tokens",
                "--token_budget",
                "10",
            ]
            with patch.object(sys, "argv", argv):
                self.mixture.run_mixture()
            shards = sorted(root.glob("mixed-*.jsonl"))
            self.assertGreater(len(shards), 1)
            rows = []
            for shard in shards:
                shard_rows = [json.loads(line) for line in shard.read_text(encoding="utf-8").splitlines()]
                self.assertLessEqual(sum(len(row["text"].split()) for row in shard_rows), 10)
                rows.extend(shard_rows)
            self.assertEqual(len(rows), 20)

    def test_token_shards_use_selected_text_column(self):
        rows = [{"id": 1, "content": "one two"}, {"id": 2, "content": "three four"}]
        for suffix in ("jsonl", "parquet"):
            for with_text in (False, True):
                with self.subTest(suffix=suffix, with_text=with_text), tempfile.TemporaryDirectory() as directory:
                    root = Path(directory)
                    source = root / f"input.{suffix}"
                    inputs = [dict(row, text="x") for row in rows] if with_text else rows
                    if suffix == "jsonl":
                        source.write_text("".join(json.dumps(row) + "\n" for row in inputs), encoding="utf-8")
                    else:
                        pq.write_table(pa.Table.from_pylist(inputs), source)

                    output = root / "mixed.jsonl"
                    argv = [
                        "data_mixture.py",
                        "--data_path",
                        str(source),
                        "--export_path",
                        str(output),
                        "--num_proc",
                        "1",
                        "--shard_by_tokens",
                        "--token_budget",
                        "2",
                        "--text_field",
                        "content",
                        "--publish_manifest",
                    ]
                    with patch.object(sys, "argv", argv):
                        self.mixture.run_mixture()

                    manifest = json.loads(shard_manifest_path(output).read_text(encoding="utf-8"))
                    self.assertEqual((manifest["rows"], manifest["tokens"]), (2, 4))
                    self.assertEqual([shard["tokens"] for shard in manifest["shards"]], [2, 2])
                    actual = [
                        json.loads((root / shard["path"]).read_text(encoding="utf-8")) for shard in manifest["shards"]
                    ]
                    self.assertEqual(actual, inputs)

    def test_token_shards_reject_missing_column_before_publication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "valid.jsonl"
            source.write_text(
                '{"text":"x","content":""}\n{"text":"x","content":null}\n{"text":"x","content":"one two"}\n',
                encoding="utf-8",
            )
            missing = root / "missing.parquet"
            pq.write_table(pa.table({"text": ["x"]}), missing)
            output = root / "mixed.jsonl"
            argv = [
                "data_mixture.py",
                "--export_path",
                str(output),
                "--num_proc",
                "1",
                "--shard_by_tokens",
                "--token_budget",
                "2",
                "--publish_manifest",
            ]
            with patch.object(sys, "argv", [*argv, "--text_field", "content", "--data_path", str(source)]):
                self.mixture.run_mixture()

            manifest = shard_manifest_path(output)
            previous = manifest.read_bytes()
            snapshot = json.loads(previous)
            self.assertEqual((snapshot["rows"], snapshot["tokens"]), (2, 2))
            shard = root / snapshot["shards"][0]["path"]
            payload = shard.read_bytes()
            self.assertEqual([json.loads(line)["content"] for line in payload.splitlines()], ["", "one two"])

            for field, sources, extra, expected_source in (
                ("contents", [str(source)], [], source),
                ("content", [str(source), str(missing)], [], missing),
                ("content", [str(source), str(missing)], ["--max_samples", "1"], missing),
            ):
                with self.subTest(field=field, extra=extra):
                    with patch.object(sys, "argv", [*argv, *extra, "--text_field", field, "--data_path", *sources]):
                        with self.assertRaises(ValueError) as error:
                            self.mixture.run_mixture()
                    self.assertIn(str(expected_source), str(error.exception))
                    self.assertIn(f"[{field}]", str(error.exception))
                    self.assertEqual(manifest.read_bytes(), previous)
                    self.assertEqual(shard.read_bytes(), payload)

    def test_token_shards_can_sample_source_with_only_null_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text('{"text":"x","content":null}\n', encoding="utf-8")
            output = root / "mixed.jsonl"
            argv = [
                "data_mixture.py",
                "--data_path",
                str(source),
                "--export_path",
                str(output),
                "--num_proc",
                "1",
                "--shard_by_tokens",
                "--token_budget",
                "2",
                "--text_field",
                "content",
                "--max_samples",
                "1",
                "--publish_manifest",
            ]
            with patch.object(sys, "argv", argv):
                self.mixture.run_mixture()
            manifest = json.loads(shard_manifest_path(output).read_text(encoding="utf-8"))
            self.assertEqual((manifest["shards"], manifest["rows"], manifest["tokens"]), ([], 0, 0))

    def test_streamed_writer_is_one_pass_and_publishes_only_after_encoding(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mixed.jsonl"
            output.write_text("existing\n", encoding="utf-8")

            def broken_rows():
                yield {"text": "a b"}
                yield {"text": "c d"}
                yield {"text": object()}

            with self.assertRaises(TypeError):
                write_streamed_jsonl_shards(broken_rows(), str(output), budget=3)
            self.assertEqual(output.read_text(encoding="utf-8"), "existing\n")
            self.assertEqual(list(output.parent.iterdir()), [output])

    def test_manifest_export_rerun_publishes_only_current_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "mixed.jsonl"
            manifest = shard_manifest_path(output)
            source = root / "input.jsonl"
            rows = [{"id": index, "text": "é b c"} for index in range(12)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            argv = [
                "data_mixture.py",
                "--data_path",
                str(source),
                "--export_path",
                str(output),
                "--num_proc",
                "1",
                "--shard_by_tokens",
                "--token_budget",
                "10",
                "--publish_manifest",
            ]
            with patch.object(sys, "argv", argv):
                self.mixture.run_mixture()
            old = json.loads(manifest.read_text(encoding="utf-8"))
            with patch.object(sys, "argv", [*argv, "--max_samples", "2"]):
                self.mixture.run_mixture()
            new = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(old["rows"], 12)
            self.assertEqual(new["rows"], 2)
            self.assertEqual(len(old["shards"]), 4)
            self.assertEqual(len(new["shards"]), 1)
            self.assertNotEqual(Path(old["shards"][0]["path"]).parent, Path(new["shards"][0]["path"]).parent)
            self.assertEqual(list(root.glob("mixed*.jsonl")), [])
            for snapshot in (old, new):
                self.assertEqual(snapshot["version"], 1)
                self.assertEqual(snapshot["format"], "jsonl")
                self.assertEqual(snapshot["tokens"], snapshot["rows"] * 3)
                self.assertEqual(snapshot["token_budget"], 10)
                exported = []
                for entry in snapshot["shards"]:
                    payload = (root / entry["path"]).read_bytes()
                    self.assertEqual(len(payload), entry["bytes"])
                    self.assertEqual(hashlib.sha256(payload).hexdigest(), entry["sha256"])
                    shard_rows = [json.loads(line) for line in payload.splitlines()]
                    self.assertEqual(len(shard_rows), entry["rows"])
                    self.assertEqual(len(shard_rows) * 3, entry["tokens"])
                    exported.extend(shard_rows)
                if snapshot is old:
                    self.assertEqual(exported, rows)
                else:
                    self.assertEqual(len(exported), 2)
                    self.assertTrue(all(row in rows for row in exported))

    def test_manifest_keeps_previous_generation_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "mixed.jsonl"
            write_streamed_jsonl_shards([{"text": "previous"}], str(output), budget=2, publish_manifest=True)
            manifest = shard_manifest_path(output)
            previous = manifest.read_bytes()
            entries = set(root.iterdir())
            original_replace = Path.replace

            def fail_manifest_replace(path, target):
                if target == manifest:
                    raise OSError("simulated manifest replacement failure")
                return original_replace(path, target)

            with self.assertRaises(TypeError):
                rows = [{"text": "new shard"}, {"text": object()}]
                write_streamed_jsonl_shards(rows, str(output), budget=2, publish_manifest=True)
            self.assertEqual(manifest.read_bytes(), previous)
            self.assertEqual(set(root.iterdir()), entries)

            with patch.object(Path, "replace", fail_manifest_replace):
                with self.assertRaisesRegex(OSError, "simulated manifest replacement failure"):
                    write_streamed_jsonl_shards([{"text": "new"}], str(output), budget=2, publish_manifest=True)
            self.assertEqual(manifest.read_bytes(), previous)
            self.assertEqual(set(root.iterdir()), entries)
            shard = root / json.loads(previous)["shards"][0]["path"]
            self.assertEqual(json.loads(shard.read_text(encoding="utf-8")), {"text": "previous"})

    def test_manifest_can_publish_empty_shard_set(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mixed.jsonl"
            write_streamed_jsonl_shards([{"text": "previous"}], str(output), budget=2, publish_manifest=True)
            result = write_streamed_jsonl_shards([], str(output), budget=2, publish_manifest=True)
            self.assertEqual(result, ([], 0, 0))
            manifest = json.loads(shard_manifest_path(output).read_text(encoding="utf-8"))
            self.assertEqual((manifest["shards"], manifest["rows"], manifest["tokens"]), ([], 0, 0))

    def test_streamed_single_and_empty_output_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(write_streamed_jsonl_shards(iter(()), str(root / "none.jsonl"), budget=3), ([], 0, 0))
            path = root / "empty.jsonl"
            self.assertEqual(write_streamed_jsonl_shards(iter(()), str(path)), ([str(path)], 0, 0))
            self.assertEqual(path.read_bytes(), b"")
            path = root / "one.jsonl"
            rows = iter([{"text": "é a", "meta": {"lang": "fr"}}, {"text": None}])
            self.assertEqual(write_streamed_jsonl_shards(rows, str(path), budget=3), ([str(path)], 2, 2))
            self.assertIn("é", path.read_text(encoding="utf-8"))

    def test_seeded_export_order_preserves_nested_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            rows = [{"text": f"row {index}", "quality": index % 3, "meta": {"source": "real"}} for index in range(12)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            output = root / "mixed.jsonl"
            argv = [
                "data_mixture.py",
                "--data_path",
                str(source),
                "--export_path",
                str(output),
                "--num_proc",
                "1",
                "--quality_field",
                "quality",
                "--quality_weight",
                "2",
                "--shuffle",
                "--seed",
                "17",
            ]
            with patch.object(sys, "argv", argv):
                self.mixture.run_mixture()
            actual = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            expected = shuffle_rows(quality_weighted_rows(rows, "quality", 2, 17), 17)
            self.assertEqual(actual, expected)

    def test_arrow_reads_repeat_selected_indices_across_source_batches(self):
        left = Dataset.from_dict({"text": ["a", "b"], "quality": [2, None]})
        right = Dataset.from_dict({"text": ["c", "d"], "quality": [None, 5]})
        selected = concatenate_datasets([left, right]).select([3, 0, 3, 1, 2]).select([4, 2, 2, 1])
        with patch.object(self.mixture, "MIXTURE_GATHER_ROWS", 2):
            self.assertEqual(list(self.mixture._iter_rows(selected)), selected.to_list())

    def test_shuffle_exports_parquet_in_seeded_order(self):
        script = Path(self.mixture.__file__)
        checkout = script.parents[2]
        python_path = os.pathsep.join(filter(None, [str(checkout), os.environ.get("PYTHONPATH")]))
        env = {**os.environ, "PYTHONPATH": python_path}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            rows = [{"text": f"{index} " + "word " * 60000, "index": index} for index in range(6)]
            source.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            expected = shuffle_rows(rows, seed=17)
            self.assertNotEqual(expected, rows)
            for shard_size in (0, 1 << 20):
                with self.subTest(shard_size=shard_size):
                    output = root / f"mixed-{shard_size}.parquet"
                    argv = [
                        sys.executable,
                        str(script),
                        "--data_path",
                        str(source),
                        "--export_path",
                        str(output),
                        "--export_shard_size",
                        str(shard_size),
                        "--num_proc",
                        "1",
                        "--shuffle",
                        "--seed",
                        "17",
                    ]
                    result = subprocess.run(
                        argv, cwd=checkout, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
                    )
                    self.assertEqual(result.returncode, 0, result.stdout)
                    paths = sorted(root.glob(f"{output.stem}-*-of-*.parquet")) if shard_size else [output]
                    self.assertEqual(len(paths), 2 if shard_size else 1)
                    exported = [row for path in paths for row in pq.read_table(path).to_pylist()]
                    self.assertEqual(exported, expected)


if __name__ == "__main__":
    unittest.main()
