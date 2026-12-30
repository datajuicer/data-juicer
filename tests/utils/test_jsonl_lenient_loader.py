import json
import os
import tempfile
import unittest

from data_juicer.utils.constant import Fields
from data_juicer.utils.jsonl_lenient_loader import (
    dataset_from_lenient_jsonl_files,
    iter_lenient_jsonl_records,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class JsonlLenientLoaderTest(DataJuicerTestCaseBase):
    """Tests for jsonl_lenient_loader module."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        super().tearDown()
        import shutil
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_iter_lenient_jsonl_skips_bad_lines(self):
        """iter_lenient_jsonl_records should skip invalid JSON and non-object lines."""
        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl")
        huge_int = 2**65  # ujson may reject; stdlib ok
        lines = [
            json.dumps({"ok": 1, "id": huge_int}),
            "not json",
            json.dumps(["not", "an", "object"]),
            json.dumps({"ok": 2}),
        ]
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["ok"], 1)
        self.assertEqual(rows[0]["id"], huge_int)
        self.assertEqual(rows[1]["ok"], 2)

    def test_iter_lenient_jsonl_adds_suffix(self):
        """iter_lenient_jsonl_records should add suffix column when requested."""
        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"x": 1}) + "\n")

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl")],
                add_suffix_column=True,
            )
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][Fields.suffix], ".jsonl")

    def test_dataset_from_lenient_jsonl_files(self):
        """dataset_from_lenient_jsonl_files should build a Dataset skipping bad lines."""
        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl")
        body = (
            json.dumps({"a": 1}) + "\n" + "oops\n" + json.dumps({"a": 2}) + "\n"
        )
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(body)

        ds = dataset_from_lenient_jsonl_files(
            [(jsonl_path, ".jsonl")],
            add_suffix_column=False,
        )
        self.assertEqual(len(ds), 2)
        self.assertEqual(list(ds["a"]), [1, 2])

    def test_schema_retry_does_not_repeat_warnings(self):
        path = os.path.join(self.tmp_dir, "sparse.jsonl")
        with open(path, "wb") as f:
            f.write(b'bad\n{"a": 1}\n[]\n\xff\n{"a": 2, "b": 3}\nnull\n\x80\n')
        with self.assertLogs("data_juicer.utils.jsonl_lenient_loader", level="WARNING") as logs:
            ds = dataset_from_lenient_jsonl_files([(path, ".jsonl")], add_suffix_column=False)
        os.remove(path)  # On Windows this fails if the first pass still holds the file open.
        self.assertEqual(list(ds["b"]), [None, 3])
        self.assertEqual(len(logs.output), 5)
        for line, number in zip(logs.output, (1, 3, 4, 6, 7)):
            self.assertIn(f"{path}:{number}:", line)

    def test_schema_retry_after_arrow_finalize_error(self):
        # Closing an unfinished Arrow writer can mask the change of columns.
        nested = 0
        for _ in range(64):
            nested = {"child": nested}
        path = os.path.join(self.tmp_dir, "deep.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"a": nested}) + "\n")
            f.write('{"a": 1, "extra": 2}\n')

        ds = dataset_from_lenient_jsonl_files([(path, ".jsonl")], add_suffix_column=False)
        self.assertEqual(ds[0]["a"], nested)
        self.assertEqual(ds[1], {"a": 1, "extra": 2})

    def test_windows_writer_cleanup_only_retries_masked_column_changes(self):
        from unittest.mock import patch, sentinel

        from data_juicer.utils import jsonl_lenient_loader as loader

        changed = loader._VaryingColumns(2)
        masked = loader.pa.ArrowInvalid("invalid schema")
        masked.__context__ = changed
        unrelated = loader.pa.ArrowInvalid("unrelated error")
        for code, cause in [(5, masked), (32, changed), (32, unrelated), (32, masked)]:
            with self.subTest(code=code, cause=cause):
                generation = loader.DatasetGenerationError("generation failed")
                generation.__cause__ = cause
                denied = PermissionError("cache file in use")
                denied.winerror = code
                denied.__context__ = generation
                with patch.object(loader.Dataset, "from_generator", side_effect=[denied, sentinel.dataset]) as build:
                    if code == 32 and cause is masked:
                        result = dataset_from_lenient_jsonl_files([], add_suffix_column=False)
                        self.assertIs(result, sentinel.dataset)
                        self.assertEqual(build.call_args.kwargs["gen_kwargs"]["replay"], 2)
                    else:
                        with self.assertRaises(PermissionError) as raised:
                            dataset_from_lenient_jsonl_files([], add_suffix_column=False)
                        self.assertIs(raised.exception, denied)
                        build.assert_called_once()

    def test_cached_sparse_file_does_not_read_or_warn_about_a_prefix(self):
        from unittest.mock import patch

        path = os.path.join(self.tmp_dir, "cached.jsonl")
        with open(path, "w", encoding="utf-8") as f:
            f.write('{"a": 1}\nbad\n{"a": 2, "b": 3}\nnull\n')
        pairs = [(path, ".jsonl")]
        first = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
        with patch("data_juicer.utils.jsonl_lenient_loader._iter_text_lines") as read:
            cached = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
            read.assert_not_called()
        self.assertEqual(cached.to_list(), first.to_list())
        self.assertEqual(list(cached["b"]), [None, 3])

    def test_dataset_from_lenient_jsonl_files_reloads_edited_file(self):
        """An edited file should not be served from the stale HF cache."""
        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "v1"}) + "\n")
        pairs = [(jsonl_path, ".jsonl")]
        ds = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
        self.assertEqual(list(ds["text"]), ["v1"])

        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "v2"}) + "\n" + json.dumps({"text": "v3"}) + "\n")
        ds = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
        self.assertEqual(list(ds["text"]), ["v2", "v3"])

    def test_dataset_from_lenient_jsonl_files_reloads_same_size_edit(self):
        """A same-size edit with a newer mtime should not hit the stale cache."""
        jsonl_path = os.path.join(self.tmp_dir, "same_size.jsonl")
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "aaaa"}) + "\n")
        pairs = [(jsonl_path, ".jsonl")]
        ds = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
        self.assertEqual(list(ds["text"]), ["aaaa"])

        st = os.stat(jsonl_path)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "cccc"}) + "\n")
        os.utime(jsonl_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        ds = dataset_from_lenient_jsonl_files(pairs, add_suffix_column=False)
        self.assertEqual(list(ds["text"]), ["cccc"])

    def test_dataset_from_lenient_jsonl_files_missing_file(self):
        """A missing path should be skipped without crashing the stat step."""
        good = os.path.join(self.tmp_dir, "good.jsonl")
        with open(good, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "ok"}) + "\n")
        missing = os.path.join(self.tmp_dir, "missing.jsonl")
        ds = dataset_from_lenient_jsonl_files([(missing, ".jsonl"), (good, ".jsonl")], add_suffix_column=False)
        self.assertEqual(list(ds["text"]), ["ok"])

    def test_handles_big_integer(self):
        """Should handle big integers that ujson rejects."""
        jsonl_path = os.path.join(self.tmp_dir, "big_int.jsonl")
        big_int = 9999999999999999999999999999999999999999
        with open(jsonl_path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"text": "hello", "big": big_int}) + "\n")

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(len(rows), 1)
        self.assertIn("big", rows[0])

    def test_handles_gzip_file(self):
        """Should handle .jsonl.gz files."""
        import gzip

        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl.gz")
        with gzip.open(jsonl_path, "wt", encoding="utf-8") as f:
            f.write(json.dumps({"x": 1}) + "\n")
            f.write(json.dumps({"x": 2}) + "\n")

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl.gz")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(len(rows), 2)


    def test_handles_zstd_file(self):
        """Should handle .jsonl.zst files via zstandard decompression."""
        import zstandard as zstd_mod

        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl.zst")
        raw = (json.dumps({"z": 1}) + "\n" + json.dumps({"z": 2}) + "\n").encode("utf-8")
        cctx = zstd_mod.ZstdCompressor()
        with open(jsonl_path, "wb") as f:
            f.write(cctx.compress(raw))

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl.zst")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["z"], 1)
        self.assertEqual(rows[1]["z"], 2)

    def test_missing_file_skipped(self):
        """Missing files should be skipped gracefully, not raise."""
        rows = list(
            iter_lenient_jsonl_records(
                [("/nonexistent/file.jsonl", ".jsonl")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(rows, [])

    def test_empty_lines_skipped(self):
        """Blank lines in JSONL should be silently skipped."""
        jsonl_path = os.path.join(self.tmp_dir, "blanks.jsonl")
        with open(jsonl_path, "w") as f:
            f.write("\n\n" + json.dumps({"k": 1}) + "\n\n")
        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl")],
                add_suffix_column=False,
            )
        )
        self.assertEqual(len(rows), 1)

    def test_zstd_with_suffix_column(self):
        """Zstd file with add_suffix_column=True should add suffix."""
        import zstandard as zstd_mod

        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl.zst")
        raw = (json.dumps({"x": 1}) + "\n").encode("utf-8")
        cctx = zstd_mod.ZstdCompressor()
        with open(jsonl_path, "wb") as f:
            f.write(cctx.compress(raw))

        rows = list(
            iter_lenient_jsonl_records(
                [(jsonl_path, ".jsonl.zst")],
                add_suffix_column=True,
            )
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][Fields.suffix], ".jsonl.zst")


if __name__ == "__main__":
    unittest.main()
