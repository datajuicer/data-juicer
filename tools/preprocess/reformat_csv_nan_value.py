# This tool is used to reformat csv or tsv files which may contain Nan values
# in some field to several jsonl files.

import json
import math
import os
import pathlib
from multiprocessing import Pool

import fire
import fsspec
import pyarrow as pa
from datasets import Dataset


def reformat_nan_value(fp, jsonl_fp, keep_default_na, kwargs):
    """
    Preserve float precision in JSONL for CSV/TSV files with standard scalar columns.
    The C parser uses round-trip precision for CSV and TSV by default.
    Explicit float_precision settings take precedence.
    :param fp: a csv/tsv file
    :param jsonl_fp: path to save jsonl file
    :param keep_default_na: if False, no string will be parsed as NaN,
            otherwise only the default NaN values are used for parsing.
    :param kwargs: extra CSV reader arguments, e.g. sep for tab-separated files.
    """
    sep = kwargs.get("delimiter") or kwargs.get("sep", ",")
    # Non-ASCII quotes may select the Python parser, which rejects float_precision.
    quote = kwargs.get("quotechar")
    if kwargs.get("engine") in (None, "c") and sep in (",", "\t") and (quote is None or quote.isascii()):
        kwargs = {"float_precision": "round_trip", **kwargs}
    ds = Dataset.from_csv(fp, keep_default_na=keep_default_na, **kwargs)

    # Dataset.to_json uses pandas, which rounds floats to ten decimal places.
    # Keep its handling of custom types such as dates and binary columns.
    schema = ds.data.schema
    floats = [field.name for field in schema if pa.types.is_floating(field.type)]
    scalar_types = (pa.bool_(), pa.string(), pa.large_string(), pa.null())
    if not floats or not all(
        pa.types.is_floating(t) or pa.types.is_integer(t) or t in scalar_types for t in schema.types
    ):
        ds.to_json(jsonl_fp, force_ascii=False)
        return

    with fsspec.open(jsonl_fp, "wt", encoding="utf-8", compression="infer") as output:
        for batch in ds.data.to_reader(max_chunksize=1000):
            for row in batch.to_pylist():
                for key in floats:
                    if row[key] is not None and not math.isfinite(row[key]):
                        row[key] = None
                output.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")


def fp_iter(src_dir, suffix):
    """
    Find all files endswith the specified suffix in the source directory.
    :param src_dir: path to source dataset directory
    :return: iterator over files,
    """
    for fp in pathlib.Path(src_dir).glob(f"*{suffix}"):
        yield fp


def main(src_dir, target_dir, suffixes=[".csv"], is_tsv=False, keep_default_na=False, num_proc=1, **kwargs):
    """
    Reformat csv or tsv files that may contain Nan values using HuggingFace
    to load with extra args, e.g. set `keep_default_na` to False
    :param src_dir: path that's stores filenames are like "*.csv" or "*.tsv".
    :param target_dir: path to store the converted jsonl files.
    :param suffixes: files with suffixes to be to process, multi-suffixes args
                   like `--suffixes "'.tsv', '.csv'"
    :param is_tsv: if True, sep will be set to '\t'. Default ','.
    :param keep_default_na: if False, no strings will be parsed as NaN,
                otherwise only the default NaN values are used for parsing.
    :param num_proc: number of process workers, Default 1.
    :param kwargs: optional extra args for Dataset loading csv/tsv
    """
    # check if the source directory exists
    if not os.path.exists(src_dir):
        raise ValueError("The raw source data directory does not exist," " Please check and retry.")
    if not os.path.exists(target_dir):
        os.makedirs(target_dir, exist_ok=True)

    if kwargs is None:
        kwargs = {}

    if is_tsv:
        kwargs["sep"] = "\t"

    if isinstance(suffixes, str):
        suffixes = [suffixes]

    pool = Pool(num_proc)
    for suffix in suffixes:
        for fp in fp_iter(src_dir, suffix):
            jsonl_fp = os.path.join(target_dir, fp.name.replace(suffix, ".jsonl"))
            pool.apply_async(reformat_nan_value, args=(str(fp), jsonl_fp, keep_default_na, kwargs))
    pool.close()
    pool.join()


if __name__ == "__main__":
    fire.Fire(main)
