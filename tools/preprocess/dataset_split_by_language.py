# This tool is used to split datasets to sub-datasets
# by fast-text language model.

import json
import os

from datasets import concatenate_datasets
from datasets.exceptions import DatasetGenerationError
from datasets.features import Json
from loguru import logger

from data_juicer.config.config import get_default_cfg
from data_juicer.core.data import NestedDataset, add_same_content_to_new_column
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.core.exporter import Exporter
from data_juicer.format.formatter import FORMATTERS
from data_juicer.ops.filter.language_id_score_filter import LanguageIDScoreFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.file_utils import find_files_with_suffix


def keep_by_lang(sample, lang):
    """
    Keep samples with the specified language.
    :param sample: a sample in dataset
    :param lang: the specified language
    :return: True to keep,  False to discard
    """
    if sample[Fields.stats][StatsKeys.lang] == lang:
        return True
    return False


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


def _normalize_stats(sample):
    stats = sample.get(Fields.stats)
    if stats is None:
        return {Fields.stats: {}}
    if isinstance(stats, str):
        text = stats.strip()
        if not text:
            return {Fields.stats: {}}
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON string in {Fields.stats}") from exc
        if parsed is None:
            return {Fields.stats: {}}
        if not isinstance(parsed, dict):
            raise ValueError(
                f"Expected {Fields.stats} to be a dict or JSON object string, got {type(parsed).__name__}."
            )
        return {Fields.stats: parsed}
    if not isinstance(stats, dict):
        raise ValueError(f"Expected {Fields.stats} to be a dict, got {type(stats).__name__}.")
    return {Fields.stats: stats}


def _load_dataset(cfg, file_paths, num_proc):
    try:
        return DatasetBuilder(cfg).load_dataset(num_proc=num_proc)
    except (DatasetGenerationError, StopIteration, ValueError) as exc:
        if not isinstance(exc, DatasetGenerationError) and not _is_empty_dataset_error(exc):
            raise
        if len(file_paths) == 1 and _is_empty_dataset_error(exc):
            return None

    shards = []
    for fp in sorted(file_paths):
        file_cfg = get_default_cfg()
        file_cfg.dataset_path = fp
        file_cfg.text_keys = cfg.text_keys
        try:
            ds = DatasetBuilder(file_cfg).load_dataset(num_proc=1)
        except Exception as exc:
            if _is_empty_dataset_error(exc):
                logger.info(f"Skipping empty file {fp}")
                continue
            raise
        if len(ds) > 0:
            shards.append(ds)

    if not shards:
        return None
    if len(shards) == 1:
        return shards[0]

    if any(Fields.stats in ds.features for ds in shards):
        aligned = []
        for ds in shards:
            if Fields.stats not in ds.features:
                ds = ds.add_column(Fields.stats, [{}] * len(ds))
            if not isinstance(ds.features[Fields.stats], Json):
                ds = ds.cast_column(Fields.stats, Json())
            aligned.append(ds)
        shards = aligned

    return NestedDataset(concatenate_datasets(shards))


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
    dataset = _load_dataset(cfg, file_paths, num_proc=num_proc)
    if dataset is None or len(dataset) == 0:
        logger.info("There are 0 in dataset")
        return

    op = LanguageIDScoreFilter(text_key=text_key)

    added_stats = Fields.stats not in dataset.features
    if added_stats:
        # only add stats when calling filter op
        dataset = dataset.map(
            add_same_content_to_new_column,
            fn_kwargs={"new_column_name": Fields.stats, "initial_value": {}},
            num_proc=num_proc,
            desc="Adding new column for stats",
        )
    else:
        if not isinstance(dataset.features[Fields.stats], Json):
            dataset = dataset.cast_column(Fields.stats, Json())
        dataset = dataset.map(_normalize_stats, num_proc=num_proc, desc="Normalizing existing stats")

    # identify language
    dataset = dataset.map(op.compute_stats, num_proc=num_proc)

    unique_langs = sorted({stats[StatsKeys.lang] for stats in dataset[Fields.stats]})

    logger.info(f"There are {len(dataset)} in dataset")
    logger.info(f"Languages in dataset are {unique_langs}")

    # split and save subset of dataset by language
    for lang in unique_langs:
        ds = dataset.filter(keep_by_lang, num_proc=num_proc, fn_kwargs=dict(lang=lang))

        logger.info(f"There are {len(ds)} with language [{lang}]")
        if added_stats:
            # keep the subsets in the input schema, as the default exporter does
            ds = ds.remove_columns([Fields.stats])
        jsonl_fp = os.path.join(target_dir, lang + ".jsonl")
        Exporter.to_jsonl(ds, jsonl_fp)


if __name__ == "__main__":
    import fire

    fire.Fire(main)
