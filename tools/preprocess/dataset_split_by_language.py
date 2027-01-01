# This tool is used to split datasets to sub-datasets
# by fast-text language model.

import json
import math
import os
from collections import defaultdict
from datetime import date, time, timedelta
from decimal import Decimal
from functools import partial
from tempfile import TemporaryDirectory

from datasets.exceptions import DatasetGenerationError
from loguru import logger

from data_juicer.config.config import get_default_cfg
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.format.formatter import FORMATTERS
from data_juicer.format.load import load_formatter
from data_juicer.ops.filter.language_id_score_filter import LanguageIDScoreFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.file_utils import find_files_with_suffix


def _normalize_suffixes(suffixes):
    if suffixes is None:
        return []
    raw_items = [suffixes] if isinstance(suffixes, str) else list(suffixes)
    normalized = []
    for item in raw_items:
        if item is None:
            continue
        text = str(item).strip()
        if not text:
            continue
        if text.startswith("[") and text.endswith("]"):
            text = text[1:-1].strip()
        parts = text.split(",") if "," in text else [text]
        for part in parts:
            part = part.strip().strip("'\"")
            if part:
                normalized.append(part)
    return normalized


def _validate_single_formatter(src_dir, suffixes):
    file_dict = find_files_with_suffix(src_dir, suffixes)
    if not file_dict:
        raise OSError(f"Unable to find files matching the suffix from {src_dir}")

    matched_formatters = {}
    covered_suffixes = set()
    for name, formatter in FORMATTERS.modules.items():
        matched = sorted(ext for ext in file_dict if ext in formatter.SUFFIXES)
        if matched:
            matched_formatters[name] = matched
            covered_suffixes.update(matched)

    if len(matched_formatters) > 1:
        details = ", ".join(f"{name}({','.join(exts)})" for name, exts in sorted(matched_formatters.items()))
        raise ValueError(
            f"Mixing multiple dataset formats in {src_dir} is not supported "
            f"(matched {details}). Please separate files by format or pass "
            f"--suffixes for a single format."
        )

    unmatched = sorted(set(file_dict) - covered_suffixes)
    if suffixes and unmatched:
        raise ValueError(
            f"Unsupported suffix(es) {unmatched} in {src_dir}. "
            f"Please pass --suffixes for a single supported format."
        )

    if not covered_suffixes:
        raise ValueError(f"No supported dataset files in {src_dir}")
    return [fp for ext, paths in file_dict.items() if ext in covered_suffixes for fp in paths]


def _is_empty_dataset_error(exc):
    if isinstance(exc, StopIteration):
        return True
    if isinstance(exc, ValueError) and "corresponds to no data" in str(exc):
        return True
    cause = getattr(exc, "__cause__", None)
    return type(cause).__name__ == "EmptyDataError"


def _normalize_stats(stats):
    if isinstance(stats, str):
        try:
            stats = json.loads(stats.strip() or "null", parse_float=Decimal)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in {Fields.stats}") from exc
    if stats is None:
        return {}
    if not isinstance(stats, dict):
        raise ValueError(f"Expected {Fields.stats} to be a dict or JSON object string, got {type(stats).__name__}.")
    if isinstance(stats.get(StatsKeys.lang), bytes):
        stats[StatsKeys.lang] = stats[StatsKeys.lang].decode("utf-8")
    if stats.get(StatsKeys.lang) is None or stats.get(StatsKeys.lang_score) is None:
        stats.pop(StatsKeys.lang, None)
    return stats


def _load_shards(cfg, file_paths, num_proc):
    # Loading dissimilar Parquet shards together can silently cast later decimals
    # to the first shard's float type, before the writer ever sees them.
    if len(file_paths) == 1 or not file_paths[0].lower().endswith(".parquet"):
        try:
            return [DatasetBuilder(cfg).load_dataset(num_proc=num_proc)]
        except (DatasetGenerationError, StopIteration, ValueError) as exc:
            if not isinstance(exc, DatasetGenerationError) and not _is_empty_dataset_error(exc):
                raise
            if len(file_paths) == 1 and _is_empty_dataset_error(exc):
                return []

    shards = []
    for fp in sorted(file_paths):
        # Select one shard but resolve relative media against the original dataset root.
        formatter = load_formatter(fp, text_keys=cfg.text_keys, suffixes=cfg.suffixes)
        try:
            ds = formatter.load_dataset(1, cfg)
        except Exception as exc:
            if _is_empty_dataset_error(exc):
                logger.info(f"Skipping empty file {fp}")
                continue
            raise
        if len(ds) > 0:
            shards.append(ds)

    return shards


_encode_json = json.JSONEncoder(ensure_ascii=False, allow_nan=False).encode


def _json_value(value):
    # Encode ordinary rows (including vectors) in one pass.
    try:
        return _encode_json(value)
    except (TypeError, ValueError):
        pass
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError("Cannot write non-finite Decimal to JSONL")
        return str(value)
    if isinstance(value, dict):
        fields = (f"{_encode_json(k)}: {_json_value(v)}" for k, v in value.items())
        return "{" + ", ".join(fields) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(map(_json_value, value)) + "]"
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    elif isinstance(value, float) and not math.isfinite(value):
        value = None
    elif isinstance(value, (date, time)):
        value = value.isoformat()
    elif isinstance(value, timedelta):
        value = value // timedelta(milliseconds=1)
    elif hasattr(value, "item"):
        return _json_value(value.item())
    return _encode_json(value)


def _encode_batch(table, *, features, op, keep_stats):
    batch = features.decode_batch(table.to_pydict())
    langs, lines = [], []
    for values in zip(*batch.values()):
        row = dict(zip(batch, values))
        row[Fields.stats] = _normalize_stats(row.get(Fields.stats))
        op.compute_stats_single(row)
        lang = row[Fields.stats][StatsKeys.lang]
        if not isinstance(lang, str) or not lang or "/" in lang or "\\" in lang:
            raise ValueError(f"Invalid language label: {lang!r}")
        if not keep_stats:
            del row[Fields.stats]
        langs.append(lang)
        lines.append(_json_value(row) + "\n")
    # Keep heterogeneous stats out of Arrow's fixed struct schema.
    return {"lang": langs, "line": lines}


def _write_subsets(shards, target_dir, op, num_proc):
    keep_stats = any(Fields.stats in ds.features for ds in shards)
    counts = defaultdict(int)
    with TemporaryDirectory(dir=target_dir) as tmp:
        for ds in shards:
            if not len(ds):
                continue
            encode = partial(_encode_batch, features=ds.features, op=op, keep_stats=keep_stats)
            rows = ds.with_format("arrow").map(encode, batched=True, remove_columns=ds.column_names, num_proc=num_proc)
            for batch in rows.with_format(None).iter(batch_size=1000):
                grouped = defaultdict(list)
                for lang, line in zip(batch["lang"], batch["line"]):
                    grouped[lang].append(line)
                for lang, lines in grouped.items():
                    with open(os.path.join(tmp, lang + ".jsonl"), "a", encoding="utf-8") as stream:
                        stream.writelines(lines)
                    counts[lang] += len(lines)

        for lang, count in sorted(counts.items()):
            name = lang + ".jsonl"
            os.replace(os.path.join(tmp, name), os.path.join(target_dir, name))
            logger.info(f"There are {count} with language [{lang}]")


def main(src_dir, target_dir, text_key=None, suffixes=None, num_proc=1):
    """
    Load dataset from the source directory, then apply language identification
    using the operation filter called `LanguageIDScoreFilter`,
    finally, split the dataset by language and save it.
    :param src_dir: path to store the dataset.
    :param target_dir: path to store subset files(`jsonl` format)
    :param text_key: key name of field that stores sample text, default `text`:
    :param suffixes: files with suffixes to be loaded, default None
    :param num_proc: number of processes to process dataset, default 1.
    """
    if text_key is None:
        text_key = "text"

    # check if the source directory exists.
    if not os.path.exists(src_dir):
        raise ValueError("The raw source data directory does not exist," " Please check and retry.")

    normalized_suffixes = _normalize_suffixes(suffixes)
    file_paths = _validate_single_formatter(src_dir, normalized_suffixes)

    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)

    cfg = get_default_cfg()
    cfg.dataset_path = src_dir
    cfg.text_keys = text_key
    cfg.suffixes = normalized_suffixes
    shards = _load_shards(cfg, file_paths, num_proc)
    if not any(len(ds) for ds in shards):
        logger.info("There are 0 in dataset")
        return
    _write_subsets(shards, target_dir, LanguageIDScoreFilter(text_key=text_key), num_proc)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
