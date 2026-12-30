import json
import pickle
import runpy
import sys
import tempfile
import unittest
from multiprocessing.pool import ThreadPool
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


def _load_reformatter(extension):
    script = Path(__file__).resolve().parents[2] / f"tools/preprocess/reformat_{extension}_nan_value.py"
    # Restore only Fire so datasets and its Arrow extension registrations stay cached.
    missing = object()
    previous = sys.modules.get("fire", missing)
    sys.modules["fire"] = ModuleType("fire")
    try:
        return runpy.run_path(str(script))
    finally:
        if previous is missing:
            del sys.modules["fire"]
        else:
            sys.modules["fire"] = previous


class TestReformatWorkerErrors(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp_path = Path(temp.name)

    def _check_failed_output(self, extension):
        main = _load_reformatter(extension)["main"]
        # The pool API still delivers worker exceptions, without spawning a dataset runtime per file.
        pool = patch.dict(main.__globals__, Pool=ThreadPool)
        pool.start()
        self.addCleanup(pool.stop)

        source = self.tmp_path / "source"
        source.mkdir()
        target = self.tmp_path / "target"
        blocked = target / "second.jsonl"
        blocked.mkdir(parents=True)
        for name in ("first", "second"):
            content = f"text\n{name}\n" if extension == "csv" else json.dumps({"text": name}) + "\n"
            (source / f"{name}.{extension}").write_text(content, encoding="utf-8")

        with self.assertRaises(OSError):
            main(str(source), str(target), num_proc=1)

        self.assertEqual(json.loads((target / "first.jsonl").read_text(encoding="utf-8")), {"text": "first"})
        blocked.rmdir()
        main(str(source), str(target), num_proc=1)
        for name in ("first", "second"):
            self.assertEqual(json.loads((target / f"{name}.jsonl").read_text(encoding="utf-8")), {"text": name})

    def test_csv_failed_output(self):
        self._check_failed_output("csv")

    def test_jsonl_failed_output(self):
        self._check_failed_output("jsonl")

    def test_invalid_jsonl_worker_error_survives_pickling(self):
        reformat_jsonl = _load_reformatter("jsonl")["reformat_jsonl"]
        source = self.tmp_path / "part.jsonl"
        source.write_text('{"text": "ok"}\n{"text": "unfinished"\n', encoding="utf-8")

        with self.assertRaises(ValueError) as error:
            reformat_jsonl(str(source), str(self.tmp_path / "out.jsonl"), features=None)

        # Exercise the pool's serialization boundary without hanging on a broken exception.
        restored = pickle.loads(pickle.dumps(error.exception))
        self.assertEqual(str(restored), f"Invalid JSONL in {source} at line 2")


if __name__ == "__main__":
    unittest.main()
