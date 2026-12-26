"""
HuggingFace ``datasets`` parses JSON/JSON lines via pandas, which may call
``ujson``. UltraJSON rejects some values that CPython's ``json`` accepts,
notably very large integers, raising ``ValueError: Value is too big!``.

Set environment variable ``DATA_JUICER_USE_STDLIB_JSON=1`` (or ``true`` /
``yes`` / ``on``) before running ``dj-process`` (or any code path that calls
``init_configs``) to use stdlib JSON when the datasets reader parses and
re-encodes records. This preserves float precision in JSON arrays and JSONL
batches that need mixed-type conversion. For previously cached local data,
use ``load_dataset_kwargs: {download_mode: force_redownload}`` once to rebuild
the cached Arrow data from the original files.
"""

from __future__ import annotations

import importlib
import json
import os
from typing import Any

from loguru import logger

_ENV_FLAG = "DATA_JUICER_USE_STDLIB_JSON"
_PATCHED = False


def _truthy_env(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


def apply_stdlib_json_patch_for_datasets() -> bool:
    """
    If ``DATA_JUICER_USE_STDLIB_JSON`` is enabled, use stdlib JSON for
    parsing and re-encoding ordinary JSON values in the datasets reader.

    The reader and decoded Json features bind their own copies of the
    codec functions, so the opt-in must cover both stages of the round trip.

    :return: whether the patch was applied in this process.
    """
    global _PATCHED
    if _PATCHED:
        return True
    if not _truthy_env(_ENV_FLAG):
        return False
    try:
        import datasets.utils.json as ds_json
    except ImportError:
        logger.warning(f"{_ENV_FLAG} is set but `datasets` is not installed; skipping JSON patch.")
        return False
    if not hasattr(ds_json, "ujson_loads"):
        logger.warning(
            f"{_ENV_FLAG} is set but `datasets.utils.json` has no ujson_loads; "
            "skipping JSON patch (your datasets version may differ)."
        )
        return False

    def _stdlib_loads(data: Any = None, *_args: Any, **kwargs: Any) -> Any:
        # pandas names the input obj. Existing callers of this workaround also use data.
        if "obj" in kwargs:
            if data is not None:
                raise TypeError("Multiple values for JSON input")
            data = kwargs["obj"]
        if isinstance(data, (bytes, bytearray)):
            data = data.decode("utf-8")
        return json.loads(data)

    original_dumps = getattr(ds_json, "ujson_dumps", None)

    def _stdlib_dumps(*args: Any, **kwargs: Any) -> str:
        # The reader re-encodes whole rows with ujson's default ten decimal places.
        if len(args) == 1 and not kwargs:
            try:
                return json.dumps(args[0], separators=(",", ":"), allow_nan=False)
            except (TypeError, ValueError):
                pass  # Keep pandas handling for non-JSON values such as NaN.
        return original_dumps(*args, **kwargs)

    # The reader and Json feature codec import the functions by name.
    modules = [ds_json]
    for name in ("datasets.packaged_modules.json.json", "datasets.features.features"):
        try:
            modules.append(importlib.import_module(name))
        except ImportError:
            continue  # Module layout differs across datasets versions.

    for module in modules:
        if hasattr(module, "ujson_loads"):
            module.ujson_loads = _stdlib_loads
        if original_dumps is not None and hasattr(module, "ujson_dumps"):
            module.ujson_dumps = _stdlib_dumps

    _PATCHED = True
    logger.info(f"Applied datasets JSON workaround: {_ENV_FLAG}=1 (using stdlib JSON in the reader).")
    return True
