import gzip
import os
import tempfile
import unittest
from pathlib import Path

import zstandard as zstd
from datasets.exceptions import DatasetGenerationError

from data_juicer.format.load import load_formatter
from data_juicer.format.tsv_formatter import TsvFormatter
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TsvFormatterTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self._path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                  'data', 'structured')
        self._file = os.path.join(self._path, 'demo-dataset.tsv')
        print(self._file)

    def test_tsv_file(self):
        formatter = TsvFormatter(self._file)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ['text', 'meta'])

    def test_tsv_path(self):
        formatter = TsvFormatter(self._path)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertEqual(list(ds.features.keys()), ['text', 'meta'])


class CompressedTsvFormatterTest(DataJuicerTestCaseBase):
    """Local gzip/zstd TSV detection, tab parsing, mixed directory, and error tests."""

    TSV_TEXT = 'text\tlabel\tnote\n"row 1, alpha"\t1\t"n1"\n\t2\t"skip"\nrow 3, beta\t3\t"n3"\n'

    @staticmethod
    def _write(path: Path, raw: bytes, kind: str = "") -> Path:
        if kind == "gz":
            with gzip.open(path, "wb") as fh:
                fh.write(raw)
        else:
            path.write_bytes(zstd.ZstdCompressor().compress(raw) if kind == "zst" else raw)
        return path

    def test_tsv_gz_zst_mixed_dir_and_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root, raw = Path(tmp), self.TSV_TEXT.encode("utf-8")
            plain = self._write(root / "s.tsv", raw)
            gz, zst = self._write(root / "s.tsv.gz", raw, "gz"), self._write(root / "s.tsv.zst", raw, "zst")
            ds_plain = load_formatter(str(plain), text_keys=["text"]).load_dataset(num_proc=1)
            for path in (gz, zst):
                with self.subTest(file=path.name):
                    fmt = load_formatter(str(path), text_keys=["text"])
                    self.assertIsInstance(fmt, TsvFormatter)
                    ds = fmt.load_dataset(num_proc=1)
                    self.assertEqual((ds.features, ds.to_list()), (ds_plain.features, ds_plain.to_list()))
            with self.assertRaises(ValueError):
                load_formatter(str(gz), text_keys=["missing"]).load_dataset(num_proc=1)
            mix = root / "mix"
            mix.mkdir()
            for tag, suf in (("plain", ""), ("gz", ".gz"), ("zst", ".zst")):
                self._write(mix / f"p_{tag}.tsv{suf}", f'text\tlabel\n"r,{tag}"\t{len(tag)}\n'.encode(), tag)
            (mix / "ignore.txt").write_text("ignored\n", encoding="utf-8")
            rows = load_formatter(str(mix), add_suffix=True).load_dataset(num_proc=1).to_list()
            self.assertEqual(
                {(r["text"], r["label"], r["__dj__suffix__"]) for r in rows},
                {("r,plain", 5, ".tsv"), ("r,gz", 2, ".tsv.gz"), ("r,zst", 3, ".tsv.zst")},
            )
            for name in ("fake.tsv.gz", "fake.tsv.zst", "bad.tsv.bz2"):
                (root / name).write_bytes(b"text\tlabel\na\t1\n")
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
