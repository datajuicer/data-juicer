import argparse
import os
from typing import List

DEFAULT_MAX_FILE_SIZE = 128  # 128 MB
DEFAULT_MIN_FILE_SIZE = 1  # 1 MB


def split_jsonl(file_path: str, max_size: float, output_dir: str):
    """Split a UTF-8 JSONL file at line boundaries, preserving its bytes and row order.

    A row larger than the budget occupies a shard by itself.

    Args:
        file_path (`str`): path of the original jsonl file
        max_size (`float`): max size of each sub file (in MiB)
        output_dir (`str`): directory to save the sub files
    """
    if max_size <= 0:
        raise ValueError("max_size must be positive")
    os.makedirs(output_dir, exist_ok=True)
    max_byte_size = max_size * 1024**2
    file_name = os.path.splitext(os.path.basename(file_path))[0]

    def write_shard(index, lines):
        output_path = os.path.join(output_dir, f"{file_name}_{index}.jsonl")
        with open(output_path, "wb") as outfile:
            outfile.writelines(lines)

    file_index = 0
    buffer = []
    buffer_size = 0
    with open(file_path, "r", encoding="utf-8", newline="") as infile:
        for line in infile:
            encoded = line.encode("utf-8")
            if buffer and buffer_size + len(encoded) > max_byte_size:
                write_shard(file_index, buffer)
                file_index += 1
                buffer = []
                buffer_size = 0
            buffer.append(encoded)
            buffer_size += len(encoded)
    if buffer:
        write_shard(file_index, buffer)


def get_jsonl_file_names(dataset_dir_path: str) -> List[str]:
    """Collect regular JSONL inputs, including line-delimited files named .json."""
    extensions = (".jsonl", ".json")
    if os.path.isdir(dataset_dir_path):
        with os.scandir(dataset_dir_path) as entries:
            paths = [
                entry.path
                for entry in entries
                if os.path.splitext(entry.name)[1].lower() in extensions and entry.is_file()
            ]
    elif os.path.splitext(dataset_dir_path)[1].lower() in extensions and os.path.isfile(dataset_dir_path):
        return [dataset_dir_path]
    else:
        raise ValueError(f"Expected a directory or a .jsonl or .json file: {dataset_dir_path}")

    if not paths:
        raise ValueError(f"No .jsonl or .json files found in {dataset_dir_path}")

    # split_jsonl names shards <stem>_<index>.jsonl, regardless of the input extension.
    sources = {}
    for path in paths:
        stem = os.path.normcase(os.path.splitext(path)[0])
        if stem in sources:
            raise ValueError(f"Inputs {sources[stem]} and {path} would write the same shards")
        sources[stem] = path
    return paths


def main(args):
    import pandas as pd
    import ray
    from loguru import logger

    jsonl_files = get_jsonl_file_names(args.data_dir)
    ray.init(args.ray_address)
    df = pd.DataFrame({"jsonl_files": jsonl_files})
    data = ray.data.from_pandas(df)

    total_size = sum(os.path.getsize(f) for f in jsonl_files) / 1024 / 1024
    cpu_num = ray.cluster_resources().get("CPU", 1)
    max_size = max(DEFAULT_MIN_FILE_SIZE, min(DEFAULT_MAX_FILE_SIZE, total_size / cpu_num / 4))
    logger.info(f"Number of files: {len(jsonl_files)}, Total size: {total_size} MB, max size: {max_size} MB")

    def split_jsonl_dataset(
        jsonl_paths: pd.DataFrame,
    ) -> List[str]:
        for jsonl_path in jsonl_paths["jsonl_files"]:
            split_jsonl(jsonl_path, max_size, args.resplit_dir)
        return jsonl_paths

    data.map_batches(split_jsonl_dataset).materialize()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ray-address", type=str, default="auto", help="The address of the Ray cluster.")
    parser.add_argument(
        "--data-dir",
        "-i",
        type=str,
        required=True,
        help="Directory or single file of line-delimited records (.jsonl or .json).",
    )
    parser.add_argument("--resplit-dir", "-o", type=str, required=True, help="Path to resplited dataset directory.")
    args = parser.parse_args()

    main(args)
