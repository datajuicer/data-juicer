import json
import pickle
import runpy
import sys
from multiprocessing.pool import ThreadPool
from pathlib import Path
from types import ModuleType

import pytest


def _load_reformatter(monkeypatch, extension):
    script = Path(__file__).resolve().parents[2] / f"tools/preprocess/reformat_{extension}_nan_value.py"
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "fire", ModuleType("fire"))
        return runpy.run_path(str(script))


@pytest.mark.parametrize("extension", ["csv", "jsonl"])
def test_reformat_reports_failed_output(tmp_path, monkeypatch, extension):
    main = _load_reformatter(monkeypatch, extension)["main"]
    # The pool API still delivers worker exceptions, without spawning a dataset runtime per file.
    monkeypatch.setitem(main.__globals__, "Pool", ThreadPool)

    source = tmp_path / "source"
    source.mkdir()
    target = tmp_path / "target"
    blocked = target / "second.jsonl"
    blocked.mkdir(parents=True)
    for name in ("first", "second"):
        content = f"text\n{name}\n" if extension == "csv" else json.dumps({"text": name}) + "\n"
        (source / f"{name}.{extension}").write_text(content, encoding="utf-8")

    with pytest.raises(OSError):
        main(str(source), str(target), num_proc=1)

    assert json.loads((target / "first.jsonl").read_text(encoding="utf-8")) == {"text": "first"}
    blocked.rmdir()
    main(str(source), str(target), num_proc=1)
    for name in ("first", "second"):
        assert json.loads((target / f"{name}.jsonl").read_text(encoding="utf-8")) == {"text": name}


def test_invalid_jsonl_worker_error_survives_pickling(tmp_path, monkeypatch):
    reformat_jsonl = _load_reformatter(monkeypatch, "jsonl")["reformat_jsonl"]
    source = tmp_path / "part.jsonl"
    source.write_text('{"text": "ok"}\n{"text": "unfinished"\n', encoding="utf-8")

    with pytest.raises(ValueError) as error:
        reformat_jsonl(str(source), str(tmp_path / "out.jsonl"), features=None)

    # Exercise the pool's serialization boundary without hanging on a broken exception.
    restored = pickle.loads(pickle.dumps(error.value))
    assert str(restored) == f"Invalid JSONL in {source} at line 2"
