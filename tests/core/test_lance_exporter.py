import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
from datasets import Dataset

from data_juicer.core.data import NestedDataset
from data_juicer.core.exporter import Exporter
from data_juicer.format import LanceFormatter
from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.lance_utils import (
    dataset_to_record_batch_reader,
    read_lance_table,
    write_lance_dataset,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def _large_column_selection(dtype):
    # Share one 4 MiB buffer across >2 GiB of logical data and only export the small rows.
    chunk = pa.array([b"ok", b"x" * (4 << 20)], type=dtype)
    payload = pa.chunked_array([chunk] * 520)
    table = pa.table({"id": range(len(payload)), "payload": payload})
    # Avoid hashing the entire logical column when constructing the HF dataset.
    ds = Dataset(table, fingerprint=f"large-{dtype}")
    ids = [0, 520, 1038]
    expected = pa.table({"id": ids, "payload": pa.array([b"ok"] * len(ids), type=dtype)})
    return ds.select(ids), expected


class LanceExporterValidationTest(DataJuicerTestCaseBase):
    def test_s3_credentials_and_native_overrides(self):
        ds = Dataset.from_dict({"text": ["a"]})
        options = {"aws_region": "native-region"}
        with (
            patch("data_juicer.utils.lance_utils.load_lance_module") as load,
            patch("data_juicer.utils.s3_utils.get_aws_credentials", return_value=(None,) * 4),
        ):
            exporter = Exporter(
                "s3://bucket/out.lance",
                aws_access_key_id="example-id",
                aws_secret_access_key="example-key",
                aws_session_token="example-session",
                aws_region="default-region",
                endpoint_url="https://example.invalid",
                anon=False,
                mode="overwrite",
                storage_options=options,
            )
            exporter.export(ds)
            kwargs = load.return_value.write_dataset.call_args.kwargs
            self.assertEqual(kwargs["mode"], "overwrite")
            self.assertEqual(
                kwargs["storage_options"],
                {
                    "aws_access_key_id": "example-id",
                    "aws_secret_access_key": "example-key",
                    "aws_session_token": "example-session",
                    "aws_region": "native-region",
                    "aws_endpoint": "https://example.invalid",
                },
            )
            self.assertEqual(options, {"aws_region": "native-region"})

    def test_reader_without_table_to_reader(self):
        table = pa.table({"id": [0, 1, 2]})
        source = SimpleNamespace(schema=table.schema, to_batches=table.to_batches)
        reader, schema = dataset_to_record_batch_reader(
            SimpleNamespace(data=SimpleNamespace(table=source)), batch_size=2
        )
        self.assertEqual(schema, table.schema)
        self.assertEqual(
            reader.read_next_batch().column(0).buffers()[1].address, table.column(0).chunk(0).buffers()[1].address
        )
        self.assertEqual(reader.read_next_batch().num_rows, 1)

    def test_remote_write_options(self):
        ds = Dataset.from_dict({"text": ["a"], Fields.stats: [{"n": 1}]})
        options = {"region": "example"}
        with (
            patch("data_juicer.utils.lance_utils.load_lance_module") as load,
            patch.object(Exporter, "to_jsonl") as stats,
        ):
            Exporter("gs://bucket/out.lance/", mode="append", storage_options=options, max_rows_per_group=32).export(ds)
            writer = load.return_value.write_dataset
            reader, uri = writer.call_args.args
            self.assertEqual(uri, "gs://bucket/out.lance")
            self.assertEqual(reader.read_all().column_names, ["text"])
            self.assertEqual(
                writer.call_args.kwargs, dict(mode="append", storage_options=options, max_rows_per_group=32)
            )
            self.assertEqual(stats.call_args.args[1], "gs://bucket/out_stats.jsonl")
            self.assertEqual(stats.call_args.kwargs["storage_options"], {})

    def test_invalid_options(self):
        for key, value in [
            ("mode", "replace"),
            ("max_rows_per_group", 0),
            ("max_rows_per_file", True),
            ("export_shard_size", 1),
            ("encrypt_before_export", True),
            ("other", True),
            ("storage_options", 1),
            ("schema", {}),
            ("data_storage_version", False),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                Exporter("sample.lance", **{key: value})
        with self.assertRaisesRegex(ValueError, "schema-less"):
            Exporter("sample.lance").export(Dataset.from_dict({}))

    def test_batch_order_and_size(self):
        ds = Dataset.from_dict({"id": [0, 1, 2]})
        for data in (ds, ds.select([2, 0, 2])):
            reader, schema = dataset_to_record_batch_reader(data, batch_size=2)
            batches = list(reader)
            self.assertEqual([b.num_rows for b in batches], [2, 1])
            self.assertEqual(pa.Table.from_batches(batches, schema=schema)["id"].to_pylist(), list(data["id"]))

    def test_indexed_reader_over_2gib(self):
        for dtype in (pa.binary(), pa.string()):
            with self.subTest(dtype=dtype):
                ds, expected = _large_column_selection(dtype)
                self.assertGreater(ds.data.table["payload"].nbytes, 2**31)
                reader, _ = dataset_to_record_batch_reader(ds, batch_size=1)
                self.assertTrue(reader.read_all().equals(expected))

    def test_indexed_reader_with_misaligned_chunks(self):
        table = pa.table(
            {
                "id": pa.chunked_array([[0, 1, 2, 3], [4, 5, 6, 7, 8, 9]]),
                "text": pa.chunked_array([["a", None, "c"], ["d", "e", "f"], ["g", "h", "i", "j"]]),
            }
        )
        ds = Dataset(table)
        for ids in ([7, 7, 1, 7], [9, 0, 5, 1], [9, 8, 7, 6], [6, 8, 7, 9], [1, 2, 3, 4, 5, 0], []):
            selected = ds.select(ids)
            expected = table.take(pa.array(ids, type=pa.int64()))
            for size in (1, 2, 16):
                with self.subTest(ids=ids, batch_size=size):
                    reader, schema = dataset_to_record_batch_reader(selected, batch_size=size)
                    self.assertTrue(schema.equals(ds.data.table.schema, check_metadata=True))
                    batches = list(reader)
                    self.assertTrue(all(0 < batch.num_rows <= size for batch in batches))
                    self.assertTrue(all(col.offset == 0 for batch in batches for col in batch.columns))
                    self.assertTrue(pa.Table.from_batches(batches, schema=schema).equals(expected))

    def test_reader_filtered_to_zero_rows(self):
        ds = Dataset.from_dict({"id": [0, 1, 2]})
        reader, schema = dataset_to_record_batch_reader(ds.filter(lambda row: False))
        self.assertTrue(schema.equals(ds.data.table.schema, check_metadata=True))
        self.assertTrue(reader.schema.equals(schema, check_metadata=True))
        self.assertEqual(list(reader), [])

    def test_indexed_contiguous_run_shares_buffers(self):
        ds = Dataset.from_dict({"id": [0, 1, 2, 3]})
        reader, _ = dataset_to_record_batch_reader(ds.select([0, 1, 2, 0]), batch_size=3)
        batch = reader.read_next_batch()
        self.assertEqual(batch.column(0).to_pylist(), [0, 1, 2])
        self.assertEqual(batch.column(0).buffers()[1].address, ds.data.table["id"].chunk(0).buffers()[1].address)

        # HF may represent a contiguous selection as a physical slice or an index table.
        for selected in (ds.select([1, 2, 3]), ds.select([1, 2, 3, 0])):
            reader, _ = dataset_to_record_batch_reader(selected, batch_size=3)
            batch = reader.read_next_batch()
            self.assertEqual(batch.column(0).to_pylist(), [1, 2, 3])
            self.assertEqual(batch.column(0).offset, 0)


@unittest.skipUnless(importlib.util.find_spec("lance"), "requires pylance")
class LanceExporterTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "sub dir" / "test.LANCE"
        self.table = pa.table(
            {
                "id": [0, 1, 2],
                "text": ["你好", "b", "é"],
                "images": [b"\x00", b"a", b"\xff"],
                "blob": pa.array([b"\x80", b"", None], type=pa.large_binary()),
                "embedding": pa.array([[i / 7 for i in range(128)]] * 3, type=pa.list_(pa.float32(), 128)),
                Fields.stats: [{"count": 2}] * 3,
                Fields.meta: [{"tags": ["é"]}] * 3,
                HashKeys.hash: ["a", "b", "c"],
            }
        )
        self.ds = NestedDataset(Dataset(self.table))

    def test_round_trip_and_sidecar(self):
        exporter = Exporter(str(self.path) + "/", keep_stats_in_res_ds=True, keep_hashes_in_res_ds=True)
        exporter.export(self.ds)
        self.assertTrue(LanceFormatter(self.path).load_dataset().data.table.equals(self.table))
        sidecar = self.path.with_name("test_stats.jsonl")
        self.assertEqual(json.loads(sidecar.read_text().splitlines()[0])[Fields.meta], {"tags": ["é"]})
        for keep_stats, keep_hashes in ((False, False), (True, False), (False, True)):
            Exporter(self.path, keep_stats_in_res_ds=keep_stats, keep_hashes_in_res_ds=keep_hashes).export(self.ds)
            columns = read_lance_table(self.path).column_names
            self.assertEqual(Fields.stats in columns, keep_stats)
            self.assertEqual(Fields.meta in columns, keep_stats)
            self.assertEqual(HashKeys.hash in columns, keep_hashes)

    def test_export_mapped_lance_scan(self):
        source = self.table.drop([Fields.stats, Fields.meta, HashKeys.hash])
        write_lance_dataset(Dataset(source), self.path)
        ds = LanceFormatter(self.path, batch_size=2).load_dataset()
        out = self.path.with_name("roundtrip.lance")
        Exporter(out).export(ds)
        self.assertTrue(read_lance_table(out).equals(source))
        Exporter(out).export(ds.select([2, 0, 2]))
        self.assertTrue(read_lance_table(out).equals(source.take([2, 0, 2])))

    def test_indexed_export_over_2gib(self):
        for dtype in (pa.binary(), pa.string()):
            with self.subTest(dtype=dtype):
                ds, expected = _large_column_selection(dtype)
                write_lance_dataset(ds, self.path, batch_size=1)
                self.assertTrue(read_lance_table(self.path).equals(expected))

    def test_indexed_export_nonzero_offset_slices(self):
        ids = range(8)
        table = pa.table(
            {
                "id": ids,
                "text": [f"row {i}" for i in ids],
                "images": [[f"{i}.png", None] for i in ids],
                "image_bytes": [bytes([i, 0, 255]) for i in ids],
                "embedding": pa.array([[float(i)] * 16 for i in ids], type=pa.list_(pa.float32(), 16)),
                "meta": [{"nested": {"tags": [i, i + 1]}} for i in ids],
            }
        )
        order = [5, 0, 4, 2, 3, 1]
        ds = Dataset(table).filter(lambda row: row["id"] < 6).select(order)
        write_lance_dataset(ds, self.path, batch_size=1)
        self.assertTrue(read_lance_table(self.path).equals(table.take(order)))

    def test_versions(self):
        path = self.path.with_suffix("")
        ds = self.ds.select_columns(["id", "text"])
        Exporter(path, export_type="LANCE").export(ds)
        Exporter(path, export_type="lance", mode="append").export(ds.select([1]))
        Exporter(path, export_type="lance", mode="overwrite").export(ds.select([2]))
        for version, ids in enumerate(([0, 1, 2], [0, 1, 2, 1], [2]), 1):
            self.assertEqual(read_lance_table(path, version=version)["id"].to_pylist(), ids)
        with self.assertRaises((OSError, ValueError)):
            write_lance_dataset(ds, path, mode="create")

    def test_file_uri(self):
        Exporter(self.path.as_uri()).export(self.ds)
        self.assertTrue(self.path.with_name("test_stats.jsonl").is_file())
        self.assertEqual(read_lance_table(self.path.as_uri())["id"].to_pylist(), [0, 1, 2])

    def test_indexed_and_empty(self):
        for ds, ids in [
            (self.ds.select([2, 0, 2]), [2, 0, 2]),
            (self.ds.filter(lambda row: row["id"] != 1), [0, 2]),
            (self.ds.filter(lambda row: False), []),
        ]:
            Exporter(self.path, export_stats=False).export(ds)
            expected = self.table.drop([Fields.stats, Fields.meta, HashKeys.hash]).take(pa.array(ids, type=pa.int64()))
            self.assertTrue(read_lance_table(self.path).equals(expected))

    def test_empty_with_explicit_schema(self):
        schema = pa.schema([("id", pa.int64()), ("text", pa.string())])
        write_lance_dataset(Dataset.from_dict({}), self.path, schema=schema)
        table = read_lance_table(self.path)
        self.assertEqual(table.num_rows, 0)
        self.assertEqual(table.schema, schema)

    def test_filter_stats_format(self):
        exporter = Exporter(self.path)
        path = self.path.parent.parent / "filter.jsonl"
        exporter.export_compute_stats(self.ds.select_columns(["text", Fields.stats]), str(path))
        self.assertEqual(json.loads(path.read_text().splitlines()[0])[Fields.stats], {"count": 2})
        self.assertFalse(exporter.keep_stats_in_res_ds)
