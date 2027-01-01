import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ParquetInfoTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "tools"), *sys.path]):
            import count_rows
        self.count_rows = count_rows

    def run_count(self, *args):
        output = io.StringIO()
        with patch.object(sys, "argv", ["count_rows.py", *args]), redirect_stdout(output):
            self.assertEqual(self.count_rows.main(), 0)
        return output.getvalue()

    def test_info_reports_file_size_including_data_pages(self):
        path = self.root / "data.parquet"
        pq.write_table(
            pa.table({"id": range(10000)}), path, compression=None, use_dictionary=False, row_group_size=5000
        )
        report = self.run_count(str(path), "--info")
        self.assertIn("Total rows: 10,000", report)
        self.assertIn("Number of row groups: 2", report)
        self.assertIn("id: INT64", report)
        self.assertIn(f"File size: {path.stat().st_size / 1024**2:.2f} MB", report)

    def test_direct_info_accepts_uris_and_existing_streams(self):
        path = self.root / "local shard.parquet"
        pq.write_table(pa.table({"id": range(2048)}), path, compression=None, use_dictionary=False)
        data = path.read_bytes()
        with path.open("rb") as stream, io.BytesIO(data) as memory, pa.BufferReader(data) as arrow:
            for source in (path.as_uri(), stream, memory, arrow, pa.py_buffer(data)):
                output = io.StringIO()
                with self.subTest(source=type(source).__name__), redirect_stdout(output):
                    if isinstance(source, (str, pa.Buffer)):
                        position = None
                    else:
                        pq.ParquetFile(source)
                        position = source.tell()
                        source.seek(0)
                    self.count_rows.get_parquet_info(source)
                    if position is not None:
                        self.assertFalse(source.closed)
                        self.assertEqual(source.tell(), position)
                    self.assertIn("Total rows: 2,048", output.getvalue())
                    self.assertIn(f"File size: {len(data) / 1024**2:.2f} MB", output.getvalue())
                    self.assertIn("id: INT64", output.getvalue())

    def test_direct_info_uses_the_same_file_for_home_paths_and_uris(self):
        path = self.root / "batch #1.parquet"
        pq.write_table(pa.table({"id": range(13000)}), path, compression=None, use_dictionary=False)
        # A literal ~ directory can hide a size lookup that did not expand the home path.
        shadow = self.root / "~" / path.name
        shadow.parent.mkdir()
        pq.write_table(pa.table({"other": [1]}), shadow)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        with patch.dict(os.environ, HOME=str(self.root), USERPROFILE=str(self.root)):
            home_path = Path("~") / path.name
            for source in (str(home_path), home_path, Path(path.as_uri())):
                output = io.StringIO()
                with self.subTest(source=source), redirect_stdout(output):
                    self.count_rows.get_parquet_info(source)
                    self.assertIn("Total rows: 13,000", output.getvalue())
                    self.assertIn("id: INT64", output.getvalue())
                    self.assertIn(f"File size: {path.stat().st_size / 1024**2:.2f} MB", output.getvalue())

    def test_directory_info_includes_schema_only_shard(self):
        schema = pa.schema([("meta", pa.struct([("score", pa.int32())]))])
        with pq.ParquetWriter(self.root / "empty.parquet", schema):
            pass
        pq.write_table(pa.table({"id": [1, 2]}), self.root / "full.parquet")
        report = self.run_count(str(self.root), "-i")
        self.assertIn("Total files: 2", report)
        self.assertIn("Total rows: 2", report)
        self.assertIn("Number of row groups: 0", report)
        self.assertIn("meta.score: INT32", report)
        self.assertIn("id: INT64", report)

    def test_count_without_info_skips_schema(self):
        path = self.root / "empty.parquet"
        with pq.ParquetWriter(path, pa.schema([("id", pa.int32())])):
            pass
        report = self.run_count(str(path))
        self.assertIn("Row count: 0", report)
        self.assertNotIn("Columns:", report)


if __name__ == "__main__":
    unittest.main()
