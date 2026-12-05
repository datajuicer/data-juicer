"""Publish a manifest for an ordered snapshot of scored Parquet files."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields

SHARD_MANIFEST_VERSION = 1


def file_version(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns


@contextmanager
def _temporary_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=path.suffix, delete=False) as file:
        temporary = Path(file.name)
    try:
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def atomic_output(path):
    with _temporary_output(path) as temporary:
        yield temporary
        os.replace(temporary, path)


def shard_receipt(path):
    with path.open("rb") as file:
        with pq.ParquetFile(file) as source:
            stats = source.schema_arrow.get_field_index(Fields.stats)
            if stats < 0 or not pa.types.is_struct(source.schema_arrow[stats].type):
                raise ValueError(f"expected a {Fields.stats!r} struct in scored shard {path}")
            rows = source.metadata.num_rows
        file.seek(0)
        checksum = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            checksum.update(chunk)
    return rows, checksum.hexdigest()


def validate_shard_paths(shards, output):
    if not shards or len(set(shards)) != len(shards):
        raise ValueError("provide each scored shard path exactly once")
    if output in shards:
        raise ValueError("output must be distinct from the scored shards")


def _manifest_records(shards, output):
    versions = [file_version(shard) for shard in shards]
    records = []
    for shard in shards:
        rows, checksum = shard_receipt(shard)
        try:
            path = Path(os.path.relpath(shard, output.parent)).as_posix()
        except ValueError:
            # A manifest and its shards can live on different Windows drives.
            path = shard.as_posix()
        records.append({"path": path, "rows": rows, "sha256": checksum})
    return records, versions


def write_shard_manifest(shards, output, *, discard_unpublished=None):
    """Publish completed scores and optionally clean up a known unpublished generation."""
    may_be_published = False
    try:
        output = Path(output).resolve()
        shards = [Path(shard).resolve() for shard in shards]
        validate_shard_paths(shards, output)
        records, versions = _manifest_records(shards, output)
        with _temporary_output(output) as temporary:
            manifest = {"version": SHARD_MANIFEST_VERSION, "shards": records}
            temporary.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            for shard, version in zip(shards, versions, strict=True):
                if file_version(shard) != version:
                    raise ValueError(f"scored shard changed while writing manifest: {shard}")
            # An interrupt can land after replacement, and another writer may
            # already have superseded this manifest. Preserve possible snapshots.
            may_be_published = True
            try:
                os.replace(temporary, output)
            except OSError:
                may_be_published = False
                raise
    except BaseException:
        if discard_unpublished is not None and not may_be_published:
            discard_unpublished()
        raise
    return len(records)
