"""Unit tests for datasets_json_compat.py monkey patch."""

import importlib
import json
import os
import tempfile
import unittest

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_ENV_FLAG = "DATA_JUICER_USE_STDLIB_JSON"


class DatasetsJsonCompatTest(DataJuicerTestCaseBase):
    """Tests for apply_stdlib_json_patch_for_datasets()."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        import datasets.utils.json as ds_json

        import data_juicer.utils.datasets_json_compat as mod

        # Restore all bindings so one opt-in test cannot change another test's reader.
        loader = importlib.import_module("datasets.packaged_modules.json.json")
        features = importlib.import_module("datasets.features.features")
        for module in (ds_json, loader, features):
            for name in ("ujson_loads", "ujson_dumps"):
                if hasattr(module, name):
                    self.addCleanup(setattr, module, name, getattr(module, name))
        self.addCleanup(setattr, mod, "_PATCHED", mod._PATCHED)
        mod._PATCHED = False
        previous = os.environ.pop(_ENV_FLAG, None)
        if previous is not None:
            self.addCleanup(os.environ.__setitem__, _ENV_FLAG, previous)

    def tearDown(self):
        os.environ.pop(_ENV_FLAG, None)
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_patch_not_applied_without_env(self):
        """Without env flag, patch should not be applied."""
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        import datasets.utils.json as ds_json

        encode = ds_json.ujson_dumps
        result = apply_stdlib_json_patch_for_datasets()
        self.assertFalse(result)
        self.assertIs(ds_json.ujson_dumps, encode)

    def test_patch_applied_with_env(self):
        """With env flag, patch should be applied."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        result = apply_stdlib_json_patch_for_datasets()
        self.assertTrue(result)

    def test_patch_is_idempotent(self):
        """Calling patch multiple times should be safe."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        result1 = apply_stdlib_json_patch_for_datasets()
        result2 = apply_stdlib_json_patch_for_datasets()
        self.assertTrue(result1)
        self.assertTrue(result2)

    def test_both_modules_are_patched(self):
        """Both datasets.utils.json and datasets.packaged_modules.json.json should be patched."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets
        apply_stdlib_json_patch_for_datasets()

        import datasets.utils.json as ds_json
        ds_json_loader = importlib.import_module("datasets.packaged_modules.json.json")

        self.assertEqual(ds_json.ujson_loads.__name__, "_stdlib_loads")
        self.assertEqual(ds_json_loader.ujson_loads.__name__, "_stdlib_loads")
        # Same function object
        self.assertIs(ds_json.ujson_loads, ds_json_loader.ujson_loads)

    def test_reader_bindings_preserve_decoder_keywords(self):
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        os.environ[_ENV_FLAG] = "1"
        self.assertTrue(apply_stdlib_json_patch_for_datasets())
        for name in ("datasets.utils.json", "datasets.packaged_modules.json.json", "datasets.features.features"):
            module = importlib.import_module(name)
            if hasattr(module, "ujson_loads"):
                with self.subTest(module=name):
                    self.assertEqual(module.ujson_loads(obj=b"[1.5]", precise_float=True), [1.5])
                    self.assertEqual(module.ujson_loads(obj="[0.500000000001]"), [0.500000000001])
                    self.assertEqual(module.ujson_loads(data="[1.25]"), [1.25])
                    with self.assertRaises(TypeError):
                        module.ujson_loads("[1]", obj="[2]")

    def test_patch_preserves_explicit_encoder_options(self):
        import datasets.utils.json as ds_json

        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        expected = ds_json.ujson_dumps(obj=[1.2345], double_precision=2)
        os.environ[_ENV_FLAG] = "1"
        self.assertTrue(apply_stdlib_json_patch_for_datasets())
        loader = importlib.import_module("datasets.packaged_modules.json.json")
        for module in (ds_json, loader):
            self.assertEqual(module.ujson_dumps(obj=[1.2345], double_precision=2), expected)
            self.assertEqual(module.ujson_dumps([1.2345], double_precision=2), expected)

    def _read_scores(self, filename, rows):
        from data_juicer.format.load import load_formatter
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        os.environ[_ENV_FLAG] = "1"
        self.assertTrue(apply_stdlib_json_patch_for_datasets())
        path = os.path.join(self.tmp_dir, filename)
        with open(path, "w", encoding="utf-8") as handle:
            if filename.endswith(".jsonl"):
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
            else:
                json.dump(rows, handle)
        dataset = load_formatter(path).load_dataset()
        self.assertEqual(list(dataset["text"]), [row["text"] for row in rows])
        self.assertEqual(list(dataset["score"]), [row["score"] for row in rows])
        return dataset

    def test_inclusive_score_boundary_survives_stats_round_trip(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import SpecifiedNumericFieldFilter

        low = 0.499999999999
        dataset = self._read_scores("bounds.jsonl", [
            {"text": "below", "score": 0.499999999998},
            {"text": "equal", "score": low},
            {"text": "above", "score": 0.500000000001},
        ])
        op = SpecifiedNumericFieldFilter(field_key="score", min_value=low, num_proc=1)
        self.assertEqual(list(op.run(dataset)["text"]), ["equal", "above"])

    def test_json_array_preserves_distinct_scores(self):
        self._read_scores("scores.json", [
            {"text": "above", "score": 0.500000000001},
            {"text": "below", "score": 0.499999999999},
        ])

    def test_mixed_jsonl_preserves_unrelated_scores(self):
        dataset = self._read_scores("mixed.jsonl", [
            {"text": "above", "score": 0.500000000001, "label": 1},
            {"text": "below", "score": 0.499999999999, "label": "other"},
        ])
        self.assertEqual(list(dataset["label"]), [1, "other"])

    def test_plain_jsonl_scores(self):
        self._read_scores("plain.jsonl", [
            {"text": "above", "score": 0.500000000001},
            {"text": "below", "score": 0.499999999999},
        ])

    def test_encoder_preserves_explicit_options_and_non_finite_values(self):
        import datasets.utils.json as ds_json

        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets

        encode = ds_json.ujson_dumps
        os.environ[_ENV_FLAG] = "1"
        self.assertTrue(apply_stdlib_json_patch_for_datasets())
        self.assertEqual(ds_json.ujson_dumps(1.2345, double_precision=2), encode(1.2345, double_precision=2))
        self.assertEqual(ds_json.ujson_dumps([float("nan")]), encode([float("nan")]))

    def test_stdlib_loads_handles_bytes(self):
        """_stdlib_loads should accept bytes input."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets
        apply_stdlib_json_patch_for_datasets()

        import datasets.utils.json as ds_json
        data = b'{"key": "value"}'
        result = ds_json.ujson_loads(data)
        self.assertEqual(result, {"key": "value"})

    def test_stdlib_loads_handles_str(self):
        """_stdlib_loads should accept string input."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets
        apply_stdlib_json_patch_for_datasets()

        import datasets.utils.json as ds_json
        data = '{"key": "value"}'
        result = ds_json.ujson_loads(data)
        self.assertEqual(result, {"key": "value"})

    def test_stdlib_loads_handles_big_integer(self):
        """_stdlib_loads should handle big integers that ujson rejects."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets
        apply_stdlib_json_patch_for_datasets()

        import datasets.utils.json as ds_json
        big_int = 9999999999999999999999999999999999999999
        data = f'{{"big": {big_int}}}'
        result = ds_json.ujson_loads(data)
        # stdlib json parses big ints as floats, but doesn't raise
        self.assertIn("big", result)

    def test_load_dataset_with_big_int_succeeds(self):
        """End-to-end: load_dataset should succeed with big integers when patch is applied."""
        os.environ[_ENV_FLAG] = "1"
        from data_juicer.utils.datasets_json_compat import apply_stdlib_json_patch_for_datasets
        apply_stdlib_json_patch_for_datasets()

        # Create a JSONL file with big integer
        jsonl_path = os.path.join(self.tmp_dir, "big_int.jsonl")
        big_int = 9999999999999999999999999999999999999999
        with open(jsonl_path, "w") as f:
            f.write(json.dumps({"text": "hello", "big": big_int}) + "\n")

        from datasets import load_dataset
        ds = load_dataset("json", data_files=jsonl_path, split="train")
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]["text"], "hello")


if __name__ == "__main__":
    unittest.main()
