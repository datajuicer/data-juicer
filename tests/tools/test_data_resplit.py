import runpy
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "tools/data_resplit.py"


class DataResplitInputsTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.discover = runpy.run_path(str(SCRIPT))["get_jsonl_file_names"]

    def test_select_only_data_files(self):
        paths = [self.root / "train.part.jsonl", self.root / "valid.json", self.root / "test.JSONL"]
        for path in paths:
            path.touch()
            self.assertEqual(self.discover(str(path)), [str(path)])
        (self.root / "README.md").touch()
        (self.root / "cache.jsonl").mkdir()
        self.assertCountEqual(self.discover(str(self.root)), [str(path) for path in paths])

    def test_no_data_files(self):
        (self.root / "README.md").touch()
        with self.assertRaisesRegex(ValueError, "No"):
            self.discover(str(self.root))

    def test_missing_json_file(self):
        with self.assertRaises(ValueError):
            self.discover(str(self.root / "missing.json"))

    def test_reject_colliding_shard_names(self):
        for name in ("train.json", "train.jsonl"):
            (self.root / name).touch()
        with self.assertRaisesRegex(ValueError, "train"):
            self.discover(str(self.root))


class DataResplitTest(unittest.TestCase):
    def _split(self, rows, budget):
        split_jsonl = runpy.run_path(str(SCRIPT))["split_jsonl"]
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "train.part.jsonl"
            target = Path(directory) / "shards"
            source.write_bytes(b"".join(rows))
            split_jsonl(str(source), budget / 1024**2, str(target))
            count = len(list(target.iterdir()))
            shards = [(target / f"train.part_{i}.jsonl").read_bytes() for i in range(count)]
            self.assertEqual(b"".join(shards), source.read_bytes())
            return shards

    def test_utf8_byte_budget(self):
        rows = ['{"text":"中文"}\n'.encode(), '{"text":"🙂"}\n'.encode(), b'{"text":"a"}\n']
        budget = len(rows[1]) + len(rows[2])
        self.assertEqual(self._split(rows, budget), [rows[0], rows[1] + rows[2]])

    def test_move_overflowing_line_to_next_shard(self):
        rows = [b'{"i":1}\n', b'{"i":23}\n', b'{"i":4}']
        self.assertEqual(self._split(rows, 16), [rows[0], rows[1] + rows[2]])

    def test_oversized_row_is_isolated(self):
        rows = [b'{"i":1}\n', b'{"text":"larger than a single shard"}\n', b'{"i":2}\n']
        self.assertEqual(self._split(rows, 16), rows)

    def test_crlf_is_counted_and_preserved(self):
        rows = [b'{"i":1}\r\n', b'{"i":2}\r\n']
        self.assertEqual(self._split(rows, 16), rows)

    def test_invalid_utf8_still_fails(self):
        with self.assertRaises(UnicodeDecodeError):
            self._split([b'{"text":"\xff"}\n'], 16)

    def test_nonpositive_budget_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "max_size"):
            self._split([b'{"i":1}\n'], 0)

    def test_exact_fit_and_empty_input(self):
        rows = [b'{"i":1}\n', b'{"i":2}\n']
        self.assertEqual(self._split(rows, 16), [b"".join(rows)])
        self.assertEqual(self._split([], 16), [])


if __name__ == "__main__":
    unittest.main()
