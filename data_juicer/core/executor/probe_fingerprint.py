"""Conservative identities for measured GPU plans, never safety guarantees.

Unrepresentable inputs disable reuse. Full logical input is hashed on workers;
configured local assets are content-hashed once per resolve, including weights.
"""

import base64
import datetime
import hashlib
import importlib.metadata
import inspect
import json
import math
import os
import re
import sys
from decimal import Decimal
from pathlib import Path

_MODULUS = 1 << 256
_BASE = int.from_bytes(hashlib.sha256(b"dj-probe-input-v1").digest(), "big") | 1


def normalized_config(value):
    if hasattr(value, "as_dict"):
        value = value.as_dict()
    if isinstance(value, dict):
        return {str(k): normalized_config(v) for k, v in value.items() if k != "work_dir"}
    if isinstance(value, (list, tuple)):
        return [normalized_config(v) for v in value]
    return value


def _canonical(value):
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else {"float": repr(value)}
    if isinstance(value, (bytes, bytearray, memoryview)):
        return {"bytes": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time, Decimal)):
        return {"type": type(value).__name__, "value": str(value)}
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Probe identity requires string mapping keys")
        return {key: _canonical(value[key]) for key in sorted(value)}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    if hasattr(value, "dtype") and hasattr(value, "shape") and hasattr(value, "tolist"):
        return {"dtype": str(value.dtype), "shape": list(value.shape), "values": _canonical(value.tolist())}
    raise TypeError(f"No stable probe identity for {type(value).__name__}")


def stable_hash(value):
    payload = json.dumps(_canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash_rows(rows):
    value, count = 0, 0
    for row in rows:
        value = (value * _BASE + int(stable_hash(row), 16)) % _MODULUS
        count += 1
    return count, value


def _hash_arrow_batch(batch):
    import pyarrow as pa

    count, value = _hash_rows(batch.to_pylist())
    return pa.table({"count": [count], "digest": [f"{value:064x}"]})


def input_fingerprint(dataset):
    # The in-memory surface is also useful for callers without a Ray wrapper.
    if isinstance(getattr(dataset, "rows", None), (list, tuple)):
        count, value = _hash_rows(dataset.rows)
    elif hasattr(dataset, "data") and callable(getattr(dataset.data, "map_batches", None)):
        dataset.data = dataset.data.materialize()
        parts = dataset.data.map_batches(_hash_arrow_batch, batch_format="pyarrow").take_all()
        count, value = 0, 0
        for part in parts:
            size = part["count"]
            value = (value * pow(_BASE, size, _MODULUS) + int(part["digest"], 16)) % _MODULUS
            count += size
    elif callable(getattr(dataset, "iter_rows", None)):
        count, value = _hash_rows(dataset.iter_rows())
    else:
        raise TypeError("Dataset cannot expose a stable full-input identity")
    return stable_hash({"rows": count, "sequence": f"{value:064x}"})


def _file_digest(path, memo):
    path = Path(path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
    if key not in memo:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        after = path.stat()
        if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns, after.st_ctime_ns) != key[1:]:
            raise ValueError(f"Asset changed while fingerprinting: {path}")
        memo[key] = digest.hexdigest()
    return memo[key]


def _assets(value, memo, runtime_only_fields=()):
    if isinstance(value, (str, os.PathLike)):
        path = Path(value)
        # Text prompts and registry model IDs usually are not local paths.
        try:
            if path.is_file():
                return {"path": str(path), "sha256": _file_digest(path, memo)}
            if path.is_dir() and str(path) not in ("", ".", "/"):
                return {
                    "path": str(path),
                    "files": [
                        (str(file.relative_to(path)), _file_digest(file, memo))
                        for file in sorted(path.rglob("*"))
                        if file.is_file()
                    ],
                }
        except OSError as error:
            # A path-like string too long to be a filename is ordinary text.
            if error.errno != 36:
                raise
        return os.fspath(value)
    if isinstance(value, dict):
        return {
            key: item if key in runtime_only_fields else _assets(item, memo, runtime_only_fields)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_assets(item, memo, runtime_only_fields) for item in value]
    return value


def _require_model_revision(config, revision=None):
    if not isinstance(config, dict):
        return
    revision = config.get("revision", config.get("model_revision", revision))
    for key, value in config.items():
        if key in {
            "model",
            "model_id",
            "model_name",
            "model_path",
            "hf_model",
            "pretrained_model_name_or_path",
            "tokenizer",
            "tokenizer_name",
            "checkpoint_path",
        }:
            if isinstance(value, str) and value and not Path(value).exists():
                if not isinstance(revision, str) or not re.fullmatch(r"[0-9a-fA-F]{40,64}", revision):
                    raise ValueError(
                        f"Unversioned remote model {value!r}; cache needs a local snapshot or commit revision"
                    )
        _require_model_revision(value, revision)


def cache_contexts(dataset, ops, sample_rows, *, extra_runtime=()):
    memo = {}
    versions = {"python": list(sys.version_info[:3])}
    for name in ("py-data-juicer", "ray", "torch", "transformers", "pyarrow", "datasets"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    if extra_runtime:
        for name in ("paddlepaddle-gpu", "paddlex", "numpy"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        versions["numeric_env"] = {
            key: os.environ.get(key)
            for key in (
                "NVIDIA_TF32_OVERRIDE",
                "FLAGS_cudnn_deterministic",
                "CUBLAS_WORKSPACE_CONFIG",
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
            )
        }
    runtime = stable_hash(
        {
            name: _file_digest(Path(__file__).with_name(name), memo)
            for name in ("gpu_memory_probe.py", "probe_fingerprint.py", *extra_runtime)
        }
    )
    source = input_fingerprint(dataset)
    previous = stable_hash(
        {"input": source, "sample_assets": _assets(sample_rows, memo), "runtime": runtime, "versions": versions}
    )
    result = {}
    for index, op in enumerate(ops):
        config = normalized_config(getattr(op, "_op_cfg", None) or getattr(op, "_init_kwargs", {}))
        runtime_only_fields = getattr(type(op), "elastic_juicer_runtime_only_fields", ())
        if not isinstance(runtime_only_fields, (list, tuple)) or not all(
            isinstance(field, str) for field in runtime_only_fields
        ):
            raise ValueError("elastic_juicer_runtime_only_fields must be a list/tuple of config field names")
        _require_model_revision(config)
        module_path = inspect.getsourcefile(type(op))
        if module_path is None:
            raise ValueError("Operator has no inspectable code version")
        previous = stable_hash(
            {
                "upstream": previous,
                "class": f"{type(op).__module__}.{type(op).__qualname__}",
                "code": _file_digest(module_path, memo),
                "config": _assets(config, memo, runtime_only_fields),
                "args": _assets(getattr(op, "_init_args", ()), memo),
                "init": _assets(normalized_config(getattr(op, "_init_kwargs", {})), memo, runtime_only_fields),
            }
        )
        result[index] = previous
    return result
