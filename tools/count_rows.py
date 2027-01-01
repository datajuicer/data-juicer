#!/usr/bin/env python3
"""
Count records in a file or dataset directory.
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def get_parquet_info(file_path):
    """Get detailed information about the parquet file"""
    print(f"\nParquet file information for: {file_path}")
    print("-" * 50)

    parquet_file = pq.ParquetFile(file_path)
    metadata = parquet_file.metadata

    print(f"Total rows: {metadata.num_rows:,}")
    print(f"Total columns: {metadata.num_columns}")
    print(f"Number of row groups: {metadata.num_row_groups}")
    print(f"File size: {metadata.serialized_size / 1024 / 1024:.2f} MB")

    # Show column information
    print("\nColumns:")
    for i in range(metadata.num_columns):
        col_meta = metadata.row_group(0).column(i)
        print(f"  {col_meta.path_in_schema}: {col_meta.physical_type}")


def count_json_rows(file_path):
    """Stream JSON Lines, including datasets stored with a .json suffix.

    A single .json document can also be a row array or a mapping of columns.
    A .jsonl file always has one record per non-blank line.
    """
    lines_only = file_path.suffix.lower() == ".jsonl"
    count = 0
    first = None
    with file_path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                if count or lines_only:
                    raise ValueError(f"Invalid JSON at line {lineno}: {exc.msg}") from exc
                # An indented JSON document spans multiple physical lines.
                f.seek(0)
                first = json.load(f)
                break
            count += 1
            if count == 1 and not lines_only:
                first = value
        else:
            if lines_only or count != 1:
                return count, "JSON Lines"
            if not isinstance(first, list) and not (
                isinstance(first, dict) and first and all(isinstance(v, list) for v in first.values())
            ):
                return 1, "JSON Lines"

    if isinstance(first, list):
        return len(first), "json document"
    if isinstance(first, dict) and first and all(isinstance(v, list) for v in first.values()):
        lengths = {len(v) for v in first.values()}
        if len(lengths) == 1:
            return lengths.pop(), "json document"
    raise ValueError("Not a list of rows or a mapping of equal-length columns")


def count_arrow_rows(file_path):
    """Count the rows of an Arrow IPC file or stream from its record batches.

    Feather V2 files use the IPC file format. Hugging Face ``save_to_disk`` and
    Data-Juicer checkpoints write the IPC stream format.
    """
    # Only one record batch is held in memory at a time.
    try:
        with pa.OSFile(str(file_path)) as source, pa.ipc.open_file(source) as reader:
            return sum(reader.get_batch(i).num_rows for i in range(reader.num_record_batches)), "pyarrow ipc file"
    except pa.ArrowInvalid:
        with pa.OSFile(str(file_path)) as source, pa.ipc.open_stream(source) as reader:
            return sum(batch.num_rows for batch in reader), "pyarrow ipc stream"


def count_rows_auto(file_path):
    """Automatically choose the best method based on file extension and count rows"""
    file_path = Path(file_path)
    extension = file_path.suffix.lower()

    if extension == ".parquet":
        # Use pyarrow metadata for parquet - fastest and most efficient
        parquet_file = pq.ParquetFile(file_path)
        row_count = parquet_file.metadata.num_rows
        method_used = "pyarrow metadata"
    elif extension in [".csv", ".tsv"]:
        # For CSV files, use pandas. TSV fields are separated by tabs.
        df = pd.read_csv(file_path, sep="\t" if extension == ".tsv" else ",")
        row_count = len(df)
        method_used = "pandas read_csv"
    elif extension in [".json", ".jsonl"]:
        row_count, method_used = count_json_rows(file_path)
    elif extension in [".arrow", ".feather"]:
        row_count, method_used = count_arrow_rows(file_path)
    else:
        # Default to pandas for unknown extensions
        try:
            df = pd.read_csv(file_path)
            row_count = len(df)
            method_used = "pandas read_csv (default)"
        except Exception as e:
            print(f"Error: Could not read file with extension {extension}: {e}")
            return None, None

    return row_count, method_used


def get_supported_extensions():
    """Return list of supported file extensions"""
    return [".parquet", ".csv", ".tsv", ".json", ".jsonl", ".arrow", ".feather"]


def count_directory(directory_path, show_info=False):
    """Count rows for all supported files in a directory"""
    directory_path = Path(directory_path)
    supported_extensions = get_supported_extensions()

    # Find all supported files in directory (recursive)
    files = []
    for ext in supported_extensions:
        files.extend(directory_path.rglob(f"*{ext}"))

    if not files:
        print(f"No supported files found in directory: {directory_path}")
        return [], 0

    # Sort files for consistent output
    files = sorted(files)

    print(f"Found {len(files)} supported files in: {directory_path}")
    print("=" * 80)

    total_rows = 0
    file_counts = []

    for file_path in files:
        try:
            row_count, method_used = count_rows_auto(file_path)
            if row_count is not None:
                file_counts.append(
                    {
                        "file": file_path,
                        "rows": row_count,
                        "method": method_used,
                        "size_mb": file_path.stat().st_size / 1024 / 1024,
                    }
                )
                total_rows += row_count
                print(f"{file_path.name:<50} {row_count:>10,} rows ({method_used})")
            else:
                print(f"{file_path.name:<50} {'ERROR':>10}")
        except Exception as e:
            print(f"{file_path.name:<50} {'ERROR':>10} - {e}")

    # Print summary
    print("=" * 80)
    print(f"Total files: {len(file_counts)}")
    print(f"Total rows: {total_rows:,}")
    if file_counts:
        print(f"Average rows per file: {total_rows // len(file_counts):,}")

    # Show detailed info for parquet files if requested
    if show_info:
        parquet_files = [f for f in file_counts if f["file"].suffix.lower() == ".parquet"]
        if parquet_files:
            print("\n" + "=" * 80)
            print("DETAILED PARQUET FILE INFORMATION")
            print("=" * 80)
            for file_info in parquet_files:
                get_parquet_info(file_info["file"])
                print()

    return file_counts, total_rows


def main():
    parser = argparse.ArgumentParser(description="Count rows in data files using the most appropriate method")
    parser.add_argument("path", help="Path to a data file or directory containing data files")
    parser.add_argument("--info", "-i", action="store_true", help="Show detailed file information (for parquet files)")

    args = parser.parse_args()

    path = Path(args.path)

    if not path.exists():
        print(f"Error: Path not found: {args.path}")
        return 1

    if path.is_file():
        # Single file mode
        print(f"Counting rows in: {args.path}")
        print("=" * 60)

        row_count, method_used = count_rows_auto(args.path)

        if row_count is not None:
            print(f"Row count: {row_count:,}")
            print(f"Method used: {method_used}")
        else:
            return 1

        # Show detailed info for parquet files if requested
        if args.info and path.suffix.lower() == ".parquet":
            get_parquet_info(args.path)

    elif path.is_dir():
        # Directory mode
        count_directory(args.path, show_info=args.info)

    else:
        print(f"Error: Path is neither a file nor a directory: {args.path}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())
