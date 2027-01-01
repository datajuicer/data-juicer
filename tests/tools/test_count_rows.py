import codecs
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.feather as feather

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"


class CountRowsTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        with patch.object(sys, "path", [str(TOOLS_DIR), *sys.path]):
            import count_rows
        self.count_rows = count_rows

    def tearDown(self):
        self.temp_dir.cleanup()
        super().tearDown()

    def _count(self, name, content):
        path = self.root / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
        return self.count_rows.count_rows_auto(path)[0]

    def test_count_rows_of_one_line_json_files(self):
        nested = json.dumps({"text": "a", "meta": {"lang": "en", "source": "web", "id": 3}}) + "\n"
        scalars = json.dumps({"text": "a", "id": 1}) + "\n"
        tags = json.dumps({"text": "a", "tags": ["x", "y", "z"]}) + "\n"
        for name, content in [("nested.jsonl", nested), ("scalars.jsonl", scalars), ("tags.json", tags)]:
            self.assertEqual(self._count(name, content), 1, name)

    def test_count_json_lines(self):
        rows = [json.dumps({"text": text}, ensure_ascii=False) for text in ["a", "b\u2028c", "中文"]]
        # Blank lines are skipped and the last line may lack a newline.
        self.assertEqual(self._count("data.jsonl", "\n".join(rows[:2]) + "\n\n" + rows[2]), 3)
        self.assertEqual(self._count("crlf.jsonl", "\r\n".join(rows) + "\r\n"), 3)
        self.assertEqual(self._count("empty.jsonl", ""), 0)

    def test_count_json_documents(self):
        content = codecs.BOM_UTF8 + b"\n  " + json.dumps([{"text": "a"}, {"text": "b"}], indent=2).encode()
        self.assertEqual(self._count("array.json", content), 2)
        self.assertEqual(self._count("columns.json", json.dumps({"text": ["a", "b", "c"]}, indent=2)), 3)
        with self.assertRaises(ValueError):
            self._count("info.json", json.dumps({"builder_name": "json", "splits": ["train"]}, indent=2))

    def test_compact_column_mapping_and_single_line_records(self):
        columns = json.dumps({"text": ["a", "b"], "id": [1, 2]})
        self.assertEqual(self._count("columns.json", columns), 2)
        self.assertEqual(self._count("nested.jsonl", columns), 1)
        self.assertEqual(self._count("mixed.json", columns + "\n" + columns), 2)
        self.assertEqual(self._count("empty.jsonl", codecs.BOM_UTF8 + b"\n"), 0)

    def test_invalid_json_line_is_not_counted(self):
        with self.assertRaisesRegex(ValueError, "line 3"):
            self._count("invalid.jsonl", '{}\n\n{"text":')

    def test_no_files(self):
        self.assertEqual(self.count_rows.count_directory(self.root), ([], 0))

    def test_count_arrow_stream_and_file(self):
        table = pa.table({"text": ["a", "b", "c", "d", "e"]})
        stream = self.root / "data-00000-of-00001.arrow"
        with pa.OSFile(str(stream), "wb") as sink, pa.ipc.new_stream(sink, table.schema) as writer:
            writer.write_table(table, max_chunksize=2)
        self.assertEqual(self.count_rows.count_rows_auto(stream), (5, "pyarrow ipc stream"))
        feather_path = self.root / "data.feather"
        feather.write_feather(table, str(feather_path), chunksize=2)
        self.assertEqual(self.count_rows.count_rows_auto(feather_path), (5, "pyarrow ipc file"))

    def test_count_tsv_with_tab_delimiter(self):
        # A comma followed by a quote would open a quoted field in a CSV reader.
        self.assertEqual(self._count("data.tsv", 'text\tid\nHe said,"hi\t1\nnext\t2\nlast\t3\n'), 3)
        self.assertEqual(self._count("data.csv", 'text,id\n"a\nb",1\nc,2\n'), 2)

    def test_count_saved_dataset_directory(self):
        from datasets import Dataset

        Dataset.from_dict({"text": [str(i) for i in range(5)]}).save_to_disk(str(self.root / "saved"))
        # dataset_info.json and state.json describe the dataset and hold no rows.
        file_counts, total_rows = self.count_rows.count_directory(self.root / "saved")
        self.assertEqual([item["file"].name for item in file_counts], ["data-00000-of-00001.arrow"])
        self.assertEqual(total_rows, 5)

    def test_directory_without_readable_files(self):
        (self.root / "broken.arrow").write_bytes(b"not arrow")
        file_counts, total_rows = self.count_rows.count_directory(self.root)
        self.assertEqual((file_counts, total_rows), ([], 0))


if __name__ == "__main__":
    unittest.main()
