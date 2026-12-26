import gc
import os
import unittest
import gzip
import tempfile
import shutil

from data_juicer.format.json_formatter import JsonFormatter
from data_juicer.format.load import load_formatter
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

try:
    import zstandard as zstd  # type: ignore

    HAS_ZSTD = True
except Exception:
    zstd = None
    HAS_ZSTD = False


class JsonFormatterTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self._path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "structured")
        self._file = os.path.join(self._path, "demo-dataset.jsonl")
        # create compressed variants for testing
        # create a temp directory to hold generated compressed files
        self._temp_dir = tempfile.mkdtemp()
        with open(self._file, "rb") as f:
            raw = f.read()

        # .jsonl.gz
        self._jsonl_gz = os.path.join(self._temp_dir, "demo-dataset.jsonl.gz")
        with gzip.open(self._jsonl_gz, "wb") as f:
            f.write(raw)

        # .json.gz (same content, different suffix)
        self._json_gz = os.path.join(self._temp_dir, "demo-dataset.json.gz")
        with gzip.open(self._json_gz, "wb") as f:
            f.write(raw)

        # .json.zst and .jsonl.zst if zstandard available
        if HAS_ZSTD:
            self._jsonl_zst = os.path.join(self._temp_dir, "demo-dataset.jsonl.zst")
            self._json_zst = os.path.join(self._temp_dir, "demo-dataset.json.zst")
            cctx = zstd.ZstdCompressor()
            compressed = cctx.compress(raw)
            with open(self._jsonl_zst, "wb") as f:
                f.write(compressed)
            with open(self._json_zst, "wb") as f:
                f.write(compressed)

    def test_json_file(self):
        formatter = JsonFormatter(self._file)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    def test_json_path(self):
        formatter = JsonFormatter(self._path)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    def test_load_formatter_with_file(self):
        """Test load_formatter with a direct file path"""
        formatter = load_formatter(self._file)
        self.assertIsInstance(formatter, JsonFormatter)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    def test_load_formatter_with_specified_suffix(self):
        """Test load_formatter with specified suffixes"""
        formatter = load_formatter(self._path, suffixes=[".jsonl"])
        self.assertIsInstance(formatter, JsonFormatter)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    def tearDown(self):
        if hasattr(self, "_temp_dir") and os.path.exists(self._temp_dir):
            if os.name == "nt":
                # Windows cannot unlink gzip inputs until cyclic file wrappers are released.
                gc.collect()
            shutil.rmtree(self._temp_dir)
        super().tearDown()

    def test_jsonl_gz_file(self):
        formatter = JsonFormatter(self._jsonl_gz)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    def test_json_gz_file(self):
        formatter = JsonFormatter(self._json_gz)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    @unittest.skipUnless(HAS_ZSTD, "zstandard not installed")
    def test_json_zst_file(self):
        formatter = JsonFormatter(self._json_zst)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])

    @unittest.skipUnless(HAS_ZSTD, "zstandard not installed")
    def test_jsonl_zst_file(self):
        formatter = JsonFormatter(self._jsonl_zst)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ["text", "meta"])


class JsonFormatterLenientTest(DataJuicerTestCaseBase):
    """Test JsonFormatter's lenient JSONL loading with real files."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        os.environ.pop("DATA_JUICER_JSONL_LENIENT", None)
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def _write_jsonl(self, filename, lines):
        import json
        path = os.path.join(self.tmp_dir, filename)
        with open(path, "w") as f:
            for line in lines:
                f.write(json.dumps(line) + "\n")
        return path

    def test_lenient_env_var(self):
        self._write_jsonl("data.jsonl", [
            {"text": "hello"},
            {"text": "world"},
        ])
        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"

        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 2)

    def test_lenient_skips_bad_lines(self):
        import json
        path = os.path.join(self.tmp_dir, "data.jsonl")
        with open(path, "w") as f:
            f.write('{"text": "good1"}\n')
            f.write('bad json line\n')
            f.write('{"text": "good2"}\n')

        os.environ["DATA_JUICER_JSONL_LENIENT"] = "true"
        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 2)
        texts = sorted(ds["text"])
        self.assertEqual(texts, ["good1", "good2"])

    def test_lenient_cfg_flag(self):
        from jsonargparse import Namespace
        self._write_jsonl("data.jsonl", [
            {"text": "test"},
        ])
        cfg = Namespace(load_jsonl_lenient=True)
        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset(global_cfg=cfg)
        self.assertEqual(len(ds), 1)

    def test_non_lenient_uses_default(self):
        self._write_jsonl("data.jsonl", [
            {"text": "normal"},
        ])
        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 1)
        self.assertEqual(ds[0]["text"], "normal")

    def test_lenient_keeps_fields_missing_from_the_first_record(self):
        """An optional field that only some records carry must survive the load."""
        self._write_jsonl("data.jsonl", [
            {"text": "a"},
            {"text": "b", "meta": {"source": "web"}, "score": 0.5},
            {"text": "c"},
        ])
        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"

        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset()

        self.assertEqual(sorted(ds.features.keys()), ["meta", "score", "text"])
        rows = sorted(ds.to_list(), key=lambda row: row["text"])
        self.assertEqual([row["text"] for row in rows], ["a", "b", "c"])
        self.assertEqual(rows[1]["meta"], {"source": "web"})
        self.assertEqual(rows[1]["score"], 0.5)
        self.assertIsNone(rows[0]["score"])

    def test_lenient_matches_the_default_loader_columns(self):
        """Lenient mode keeps the same columns as the default HuggingFace loader."""
        records = [
            {"text": "a"},
            {"text": "b", "extra": 1},
        ]
        self._write_jsonl("data.jsonl", records)

        strict = JsonFormatter(self.tmp_dir, text_keys=["text"]).load_dataset()
        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"
        lenient = JsonFormatter(self.tmp_dir, text_keys=["text"]).load_dataset()

        self.assertEqual(sorted(lenient.features.keys()), sorted(strict.features.keys()))
        self.assertEqual(
            sorted(lenient.to_list(), key=lambda row: row["text"]),
            sorted(strict.to_list(), key=lambda row: row["text"]),
        )

    def test_lenient_field_appearing_after_the_first_block(self):
        """A field first seen well beyond the first record is still kept."""
        records = [{"text": f"row{i}"} for i in range(1500)]
        records.append({"text": "late", "tag": "rare"})
        self._write_jsonl("data.jsonl", records)
        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"

        ds = JsonFormatter(self.tmp_dir, text_keys=["text"]).load_dataset()

        self.assertEqual(len(ds), 1501)
        self.assertIn("tag", ds.features)
        self.assertEqual([row["tag"] for row in ds.to_list() if row["tag"] is not None], ["rare"])

    def test_lenient_optional_fields_across_shards_with_mixed_types(self):
        self._write_jsonl("a.jsonl", [{"text": "a", "value": {"x": 1}}])
        self._write_jsonl("b.jsonl", [{"text": "b", "value": [1, 2], "tag": "rare"}])
        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"

        ds = JsonFormatter(self.tmp_dir, text_keys=["text"]).load_dataset()

        # Iterate to decode the datasets Json feature in the mixed column.
        rows = sorted(ds, key=lambda row: row["text"])
        self.assertEqual(rows[0]["value"], {"x": 1})
        self.assertIsNone(rows[0]["tag"])
        self.assertEqual(rows[1]["value"], [1, 2])
        self.assertEqual(rows[1]["tag"], "rare")

    def test_lenient_no_jsonl_files_falls_back(self):
        import json
        path = os.path.join(self.tmp_dir, "data.json")
        with open(path, "w") as f:
            json.dump([{"text": "from_json"}], f)

        os.environ["DATA_JUICER_JSONL_LENIENT"] = "1"
        formatter = JsonFormatter(self.tmp_dir, text_keys=["text"])
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 1)


if __name__ == "__main__":
    unittest.main()
