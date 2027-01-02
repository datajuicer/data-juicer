import os
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from cryptography.fernet import Fernet

from data_juicer.format.load import load_formatter
from data_juicer.format.text_formatter import TextFormatter, _decrypt_and_extract
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def _make_global_cfg(key_path, decrypt=True):
    """Helper: return a minimal cfg namespace understood by load_dataset."""
    return SimpleNamespace(
        decrypt_after_reading=decrypt,
        encryption_key_path=key_path,
    )


class TextFormatterTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self._path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "text")
        self._file = os.path.join(self._path, "sample1.txt")

    def test_text_file(self):
        formatter = TextFormatter(self._file)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 1)
        self.assertIn("text", list(ds.features.keys()))

    def test_text_path(self):
        formatter = TextFormatter(self._path)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertIn("text", list(ds.features.keys()))

    def test_text_path_with_suffixes(self):
        formatter = TextFormatter(self._path, suffixes=[".txt"])
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertIn("text", list(ds.features.keys()))

    def test_text_path_with_add_suffix(self):
        formatter = TextFormatter(self._path, add_suffix=True)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertIn("text", list(ds.features.keys()))
        self.assertIn("__dj__suffix__", list(ds.features.keys()))

    def test_text_path_with_dotless_suffixes(self):
        files = {
            "Dockerfile": "FROM python:3.12",
            "Makefile": "all: echo ok",
            "notes.txt": "hello",
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            for name, content in files.items():
                with open(os.path.join(tmp_dir, name), "w") as f:
                    f.write(content)
            formatter = TextFormatter(tmp_dir, suffixes=["Dockerfile", "Makefile", ".txt"], add_suffix=True)
            ds = formatter.load_dataset()
            self.assertEqual(len(ds), len(files))
            self.assertEqual(set(ds["text"]), set(files.values()))
            self.assertEqual(set(ds["__dj__suffix__"]), {".dockerfile", ".makefile", ".txt"})

    def test_load_formatter_with_file(self):
        """Test load_formatter with a direct text file path"""
        formatter = load_formatter(self._file)
        self.assertIsInstance(formatter, TextFormatter)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 1)
        self.assertIn("text", list(ds.features.keys()))

    def test_load_formatter_with_specified_suffix(self):
        """Test load_formatter with specified suffixes"""
        formatter = load_formatter(self._path, suffixes=[".txt"])
        self.assertIsInstance(formatter, TextFormatter)
        ds = formatter.load_dataset()
        self.assertEqual(len(ds), 6)
        self.assertIn("text", list(ds.features.keys()))

    def _load_docx_datasets(self, docs):
        """Write .docx files under a temp dir and load each dataset dir in turn."""
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("data_juicer.format.text_formatter.DATA_JUICER_CACHE_HOME", os.path.join(tmp, "cache")),
        ):
            for rel_path, text in docs:
                path = os.path.join(tmp, rel_path)
                os.makedirs(os.path.dirname(path), exist_ok=True)
                doc = Document()
                doc.add_paragraph(text)
                doc.save(path)
            dataset_dirs = sorted({rel_path.split(os.sep)[0] for rel_path, _ in docs})
            return [
                sorted(TextFormatter(os.path.join(tmp, d, "docs")).load_dataset(num_proc=1)["text"])
                for d in dataset_dirs
            ]

    def test_unreadable_docx_is_reported_not_dropped(self):
        """Report the source of an extraction failure even if another file succeeds."""
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("data_juicer.format.text_formatter.DATA_JUICER_CACHE_HOME", os.path.join(tmp, "cache")),
        ):
            docs_dir = os.path.join(tmp, "docs")
            os.makedirs(docs_dir)
            good = Document()
            good.add_paragraph("readable document")
            good.save(os.path.join(docs_dir, "good.docx"))
            # A .docx is a zip archive; plain bytes make python-docx raise.
            with open(os.path.join(docs_dir, "broken.docx"), "wb") as fh:
                fh.write(b"not a docx archive")

            formatter = TextFormatter(docs_dir)
            with self.assertRaises(RuntimeError) as ctx:
                formatter.load_dataset(num_proc=2)
            self.assertIn("broken.docx", str(ctx.exception))
            self.assertIsNotNone(ctx.exception.__cause__)

    def test_retry_after_pdf_failure_preserves_docx_source(self):
        from importlib.util import find_spec

        if find_spec("pdfplumber") is None:
            self.skipTest("pdfplumber not installed")
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("data_juicer.format.text_formatter.DATA_JUICER_CACHE_HOME", os.path.join(tmp, "cache")),
        ):
            docs = os.path.join(tmp, "docs")
            os.makedirs(docs)
            good = os.path.join(docs, "good.docx")
            broken = os.path.join(docs, "broken.pdf")
            document = Document()
            document.add_paragraph("first file")
            document.save(good)
            with open(broken, "wb") as fh:
                fh.write(b"not a PDF")

            formatter = TextFormatter(docs)
            # Force a successful extraction before the failing file type.
            formatter.data_files = {".docx": [good], ".pdf": [broken]}
            for _ in range(2):
                with self.assertRaisesRegex(RuntimeError, "broken[.]pdf"):
                    formatter.load_dataset(num_proc=1)
                self.assertEqual(formatter.data_files[".docx"], [good])
                self.assertEqual(os.listdir(os.path.join(tmp, "cache", "docs")), [])

    def test_docx_files_with_the_same_name(self):
        (texts,) = self._load_docx_datasets(
            [
                (os.path.join("a", "docs", "ch1", "intro.docx"), "chapter one"),
                (os.path.join("a", "docs", "ch2", "intro.docx"), "chapter two"),
            ]
        )
        self.assertEqual(texts, ["chapter one", "chapter two"])

    def test_docx_datasets_with_the_same_dir_name(self):
        texts_a, texts_b = self._load_docx_datasets(
            [
                (os.path.join("a", "docs", "notes_a.docx"), "dataset a"),
                (os.path.join("b", "docs", "notes_b.docx"), "dataset b"),
            ]
        )
        self.assertEqual(texts_a, ["dataset a"])
        self.assertEqual(texts_b, ["dataset b"])


# ---------------------------------------------------------------------------
# Tests for the decrypt_after_reading multiprocessing path
# ---------------------------------------------------------------------------


class TextFormatterDecryptTest(DataJuicerTestCaseBase):
    """Tests for the encrypted-read path added to TextFormatter.

    These tests exercise:
    - ``_decrypt_and_extract``: the top-level worker function used by Pool
    - ``TextFormatter.load_dataset`` with a ``global_cfg`` that enables
      ``decrypt_after_reading`` for plain .txt files
    - ``TextFormatter.load_dataset`` with a ``global_cfg`` that enables
      ``decrypt_after_reading`` for .docx files (parallel decrypt+extract)
    """

    def setUp(self):
        super().setUp()
        # Generate a fresh Fernet key for every test so tests are independent.
        self.fernet = Fernet.generate_key()
        self.f = Fernet(self.fernet)
        self._text_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "data", "text")

    # ------------------------------------------------------------------
    # Helper utilities
    # ------------------------------------------------------------------

    def _write_key_file(self, tmp_dir):
        key_path = os.path.join(tmp_dir, "test.key")
        with open(key_path, "wb") as fh:
            fh.write(self.fernet)
        return key_path

    def _encrypt_text_file(self, src_path, dst_dir):
        """Return path to encrypted copy of *src_path* in *dst_dir*."""
        fname = os.path.basename(src_path)
        dst_path = os.path.join(dst_dir, fname)
        with open(src_path, "rb") as fh:
            plaintext = fh.read()
        with open(dst_path, "wb") as fh:
            fh.write(self.f.encrypt(plaintext))
        return dst_path

    # ------------------------------------------------------------------
    # _decrypt_and_extract (worker function)
    # ------------------------------------------------------------------

    def test_decrypt_and_extract_docx(self):
        """_decrypt_and_extract correctly decrypts a .docx and writes .txt."""
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        with tempfile.TemporaryDirectory() as tmp:
            # Create a minimal .docx in memory
            doc = Document()
            doc.add_paragraph("Hello from encrypted docx")
            src_docx = os.path.join(tmp, "sample.docx")
            doc.save(src_docx)

            # Encrypt the docx
            enc_docx = os.path.join(tmp, "sample_enc.docx")
            with open(src_docx, "rb") as fh:
                plaintext = fh.read()
            with open(enc_docx, "wb") as fh:
                fh.write(self.f.encrypt(plaintext))

            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            # Run the worker — must not raise and must produce a .txt file
            _decrypt_and_extract(enc_docx, self.fernet, out_dir, ".docx")

            txt_files = [f for f in os.listdir(out_dir) if f.endswith(".txt")]
            self.assertEqual(len(txt_files), 1)
            with open(os.path.join(out_dir, txt_files[0])) as fh:
                content = fh.read()
            self.assertIn("Hello from encrypted docx", content)

    def test_decrypt_and_extract_pdf(self):
        """_decrypt_and_extract correctly decrypts a .pdf and writes .txt."""
        try:
            import pdfplumber  # noqa: F401
            from reportlab.pdfgen import canvas as rl_canvas
        except ImportError:
            self.skipTest("pdfplumber or reportlab not installed")

        with tempfile.TemporaryDirectory() as tmp:
            src_pdf = os.path.join(tmp, "sample.pdf")
            c = rl_canvas.Canvas(src_pdf)
            c.drawString(100, 750, "Hello from encrypted pdf")
            c.save()

            enc_pdf = os.path.join(tmp, "sample_enc.pdf")
            with open(src_pdf, "rb") as fh:
                plaintext = fh.read()
            with open(enc_pdf, "wb") as fh:
                fh.write(self.f.encrypt(plaintext))

            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            _decrypt_and_extract(enc_pdf, self.fernet, out_dir, ".pdf")

            txt_files = [f for f in os.listdir(out_dir) if f.endswith(".txt")]
            self.assertEqual(len(txt_files), 1)

    def test_decrypt_and_extract_wrong_key_raises(self):
        """_decrypt_and_extract raises InvalidToken for wrong key."""
        from cryptography.fernet import InvalidToken

        with tempfile.TemporaryDirectory() as tmp:
            try:
                from docx import Document
            except ImportError:
                self.skipTest("python-docx not installed")

            doc = Document()
            doc.add_paragraph("secret")
            src_docx = os.path.join(tmp, "sample.docx")
            doc.save(src_docx)

            enc_docx = os.path.join(tmp, "sample_enc.docx")
            with open(src_docx, "rb") as fh:
                plaintext = fh.read()
            with open(enc_docx, "wb") as fh:
                fh.write(self.f.encrypt(plaintext))

            wrong_key = Fernet.generate_key()
            out_dir = os.path.join(tmp, "out")
            os.makedirs(out_dir)

            with self.assertRaises(InvalidToken):
                _decrypt_and_extract(enc_docx, wrong_key, out_dir, ".docx")

    # ------------------------------------------------------------------
    # TextFormatter.load_dataset — plain .txt decrypt path
    # ------------------------------------------------------------------

    @contextmanager
    def _encrypted_txt_files(self, *texts):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _make_global_cfg(self._write_key_file(tmp))
            stage_dir = Path(tmp) / "stage"
            stage_dir.mkdir()
            sources = {Path(tmp) / f"{i}.txt": self.f.encrypt(text.encode()) for i, text in enumerate(texts)}
            for path, ciphertext in sources.items():
                path.write_bytes(ciphertext)
            formatter = TextFormatter(tmp, suffixes=[".txt"])
            with patch("data_juicer.utils.encryption_utils.get_secure_tmpdir", return_value=stage_dir):
                yield formatter, cfg, stage_dir
            for path, ciphertext in sources.items():
                self.assertEqual(path.read_bytes(), ciphertext)

    def test_decrypt_cleans_up_when_next_file_is_missing(self):
        with self._encrypted_txt_files("secret row A") as (formatter, cfg, stage_dir):
            (enc_a,) = formatter.data_files[".txt"]
            missing_b = os.path.join(formatter.dataset_path, "missing.txt")
            formatter.data_files = {".txt": [enc_a, missing_b]}
            with patch("data_juicer.format.text_formatter.load_dataset") as loader:
                with self.assertRaises(FileNotFoundError) as error:
                    formatter.load_dataset(num_proc=1, global_cfg=cfg)
            self.assertEqual(error.exception.filename, missing_b)
            loader.assert_not_called()
            self.assertEqual(os.listdir(stage_dir), [])

    def test_decrypt_cleans_up_after_write_failure(self):
        named_tempfile = tempfile.NamedTemporaryFile
        remove = os.remove
        created = []

        def failing_tempfile(**kwargs):
            tmp = named_tempfile(**kwargs)
            created.append(tmp)
            write = tmp.write

            def fail_write(data):
                write(data[:1])
                raise OSError("simulated write failure")

            tmp.write = fail_write
            return tmp

        def remove_closed(path):
            self.assertEqual(path, created[0].name)
            self.assertTrue(created[0].closed)
            remove(path)

        with self._encrypted_txt_files("secret row A") as (formatter, cfg, stage_dir):
            with (
                patch("tempfile.NamedTemporaryFile", side_effect=failing_tempfile),
                patch("os.remove", side_effect=remove_closed) as cleanup,
                patch("data_juicer.format.text_formatter.load_dataset") as loader,
                self.assertRaisesRegex(OSError, "simulated write failure"),
            ):
                formatter.load_dataset(num_proc=1, global_cfg=cfg)
            loader.assert_not_called()
            self.assertEqual(os.listdir(stage_dir), [])
            cleanup.assert_called_once_with(created[0].name)

    def test_decrypt_cleans_up_after_loader_failure(self):
        with self._encrypted_txt_files("secret row A", "secret row B") as (formatter, cfg, stage_dir):
            with (
                patch(
                    "data_juicer.format.text_formatter.load_dataset", side_effect=RuntimeError("loader failed")
                ) as loader,
                self.assertRaisesRegex(RuntimeError, "loader failed"),
            ):
                formatter.load_dataset(num_proc=1, global_cfg=cfg)
            loader.assert_called_once()
            self.assertEqual(os.listdir(stage_dir), [])

    def test_decrypt_cleanup_continues_without_masking_loader_failure(self):
        remove = os.remove
        attempts = []

        def fail_first_remove(path):
            attempts.append(path)
            if len(attempts) == 1:
                raise OSError("simulated removal failure")
            remove(path)

        with self._encrypted_txt_files("secret row A", "secret row B") as (formatter, cfg, stage_dir):
            with (
                patch("os.remove", side_effect=fail_first_remove),
                patch("data_juicer.format.text_formatter.load_dataset", side_effect=RuntimeError("loader failed")),
                self.assertRaisesRegex(RuntimeError, "loader failed"),
            ):
                formatter.load_dataset(num_proc=1, global_cfg=cfg)
            self.assertEqual(len(attempts), 2)
            self.assertEqual(os.listdir(stage_dir), [os.path.basename(attempts[0])])

    def test_decrypt_cleans_up_after_loading_multiple_files(self):
        texts = ["secret row A", "secret row B"]
        with self._encrypted_txt_files(*texts) as (formatter, cfg, stage_dir):
            dataset = formatter.load_dataset(num_proc=1, global_cfg=cfg)
            self.assertCountEqual(dataset["text"], texts)
            self.assertEqual(os.listdir(stage_dir), [])

    def test_load_dataset_decrypt_txt_files(self):
        """load_dataset decrypts .txt files in-memory and loads them correctly."""
        with tempfile.TemporaryDirectory() as tmp:
            key_path = self._write_key_file(tmp)

            # Encrypt all sample .txt files into tmp/
            enc_dir = os.path.join(tmp, "enc_txt")
            os.makedirs(enc_dir)
            src_files = [os.path.join(self._text_path, f) for f in os.listdir(self._text_path) if f.endswith(".txt")]
            for src in src_files:
                self._encrypt_text_file(src, enc_dir)

            formatter = TextFormatter(enc_dir, suffixes=[".txt"])
            global_cfg = _make_global_cfg(key_path)
            ds = formatter.load_dataset(num_proc=1, global_cfg=global_cfg)

            self.assertEqual(len(ds), len(src_files))
            self.assertIn("text", list(ds.features.keys()))

    def test_load_dataset_decrypt_txt_content_matches_plaintext(self):
        """Decrypted content loaded by load_dataset matches original plaintext."""
        with tempfile.TemporaryDirectory() as tmp:
            key_path = self._write_key_file(tmp)

            # Use a single known-content file
            sample_path = os.path.join(self._text_path, "sample4.txt")
            enc_dir = os.path.join(tmp, "enc")
            os.makedirs(enc_dir)
            self._encrypt_text_file(sample_path, enc_dir)

            formatter = TextFormatter(enc_dir, suffixes=[".txt"])
            global_cfg = _make_global_cfg(key_path)
            ds = formatter.load_dataset(num_proc=1, global_cfg=global_cfg)

            # Load the plaintext version for comparison
            plain_formatter = TextFormatter(sample_path)
            plain_ds = plain_formatter.load_dataset(num_proc=1)

            self.assertEqual(ds[0]["text"], plain_ds[0]["text"])

    def test_load_dataset_decrypt_false_skips_encryption(self):
        """When decrypt_after_reading=False, plaintext files load normally."""
        formatter = TextFormatter(self._text_path, suffixes=[".txt"])
        global_cfg = _make_global_cfg(key_path=None, decrypt=False)
        ds = formatter.load_dataset(num_proc=1, global_cfg=global_cfg)
        self.assertEqual(len(ds), 6)

    # ------------------------------------------------------------------
    # TextFormatter.load_dataset — .docx parallel decrypt path
    # ------------------------------------------------------------------

    def test_load_dataset_decrypt_docx_multiproc(self):
        """load_dataset runs _decrypt_and_extract in parallel for .docx files."""
        try:
            from docx import Document
        except ImportError:
            self.skipTest("python-docx not installed")

        with tempfile.TemporaryDirectory() as tmp:
            key_path = self._write_key_file(tmp)

            enc_dir = os.path.join(tmp, "enc_docx")
            os.makedirs(enc_dir)

            # Create and encrypt two minimal .docx files
            expected_texts = []
            for i in range(2):
                doc = Document()
                msg = f"Paragraph {i} content"
                doc.add_paragraph(msg)
                expected_texts.append(msg)
                plain_path = os.path.join(tmp, f"doc{i}.docx")
                doc.save(plain_path)
                enc_path = os.path.join(enc_dir, f"doc{i}.docx")
                with open(plain_path, "rb") as fh:
                    plaintext = fh.read()
                with open(enc_path, "wb") as fh:
                    fh.write(self.f.encrypt(plaintext))

            formatter = TextFormatter(enc_dir, suffixes=[".docx"])
            global_cfg = _make_global_cfg(key_path)

            from multiprocessing import Pool

            with (
                patch("data_juicer.format.text_formatter.DATA_JUICER_CACHE_HOME", os.path.join(tmp, "cache")),
                patch("data_juicer.format.text_formatter.Pool", wraps=Pool) as pool_cls,
            ):
                dataset = formatter.load_dataset(num_proc=2, global_cfg=global_cfg)
                pool_cls.assert_called_once_with(2)
            self.assertEqual(len(dataset), len(expected_texts))
            self.assertCountEqual([row["text"].strip() for row in dataset], expected_texts)


if __name__ == "__main__":
    unittest.main()
