import gzip
import os
import tempfile
import unittest
from pathlib import Path

import zstandard as zstd
from datasets.exceptions import DatasetGenerationError

from data_juicer.format.csv_formatter import CsvFormatter
from data_juicer.format.load import load_formatter
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class CsvFormatterTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self._path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                  'data', 'structured')
        self._file = os.path.join(self._path, 'demo-dataset.csv')
        print(self._file)

    def test_csv_file(self):
        formatter = CsvFormatter(self._file)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ['text', 'meta'])

    def test_csv_path(self):
        formatter = CsvFormatter(self._path)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ['text', 'meta'])


class CompressedCsvFormatterTest(DataJuicerTestCaseBase):
    """Local gzip/zstd CSV detection, loading, mixed directory, and error tests."""

    CSV_TEXT = 'text,label,note\n"row 1, alpha",1,"a""q"""\n,2,"skip"\n"row 3, beta",3,"third"\n'

    @staticmethod
    def _write(path: Path, raw: bytes, kind: str = "") -> Path:
        if kind == "gz":
            with gzip.open(path, "wb") as fh:
                fh.write(raw)
        else:
            path.write_bytes(zstd.ZstdCompressor().compress(raw) if kind == "zst" else raw)
        return path

    def test_csv_gz_zst_mixed_dir_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, raw = Path(tmp), self.CSV_TEXT.encode("utf-8")
            plain = self._write(root / "s.csv", raw)
            gz, zst = self._write(root / "s.csv.gz", raw, "gz"), self._write(root / "s.csv.zst", raw, "zst")
            ds_plain = load_formatter(str(plain), text_keys=["text"]).load_dataset(num_proc=1)
            for path in (gz, zst):
                with self.subTest(file=path.name):
                    fmt = load_formatter(str(path), text_keys=["text"])
                    self.assertIsInstance(fmt, CsvFormatter)
                    ds = fmt.load_dataset(num_proc=1)
                    self.assertEqual((ds.features, ds.to_list()), (ds_plain.features, ds_plain.to_list()))
            with self.assertRaises(ValueError):
                load_formatter(str(gz), text_keys=["missing"]).load_dataset(num_proc=1)
            mix = root / "mix"
            mix.mkdir()
            for tag, suf in (("plain", ""), ("gz", ".gz"), ("zst", ".zst")):
                self._write(mix / f"p_{tag}.csv{suf}", f'text,label\n"r,{tag}",{len(tag)}\n'.encode(), tag)
            (mix / "ignore.txt").write_text("ignored\n", encoding="utf-8")
            rows = load_formatter(str(mix), add_suffix=True).load_dataset(num_proc=1).to_list()
            self.assertEqual(
                {(r["text"], r["label"], r["__dj__suffix__"]) for r in rows},
                {("r,plain", 5, ".csv"), ("r,gz", 2, ".csv.gz"), ("r,zst", 3, ".csv.zst")},
            )
            for name in ("fake.csv.gz", "fake.csv.zst", "bad.csv.xz", "missing.csv.gz"):
                if name != "missing.csv.gz":
                    (root / name).write_bytes(b"text,label\na,1\n")
                with self.subTest(bad=name), self.assertRaises(ValueError):
                    load_formatter(str(root / name))
            for path in (gz, zst):
                bad = bytearray(path.read_bytes())
                bad[-2] ^= 0xFF
                corrupt = root / f"corrupt.{path.name}"
                corrupt.write_bytes(bytes(bad))
                with self.subTest(corrupt=path.name), self.assertRaises(DatasetGenerationError):
                    load_formatter(str(corrupt)).load_dataset(num_proc=1)


if __name__ == '__main__':
    unittest.main()
