import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
from datasets import Dataset, config
from datasets.table import InMemoryTable, MemoryMappedTable
from jsonargparse import Namespace
from loguru import logger

from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.core.exporter import Exporter
from data_juicer.format import LanceFormatter
from data_juicer.format.load import load_formatter
from data_juicer.utils import lance_utils as lu
from data_juicer.utils.constant import Fields
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class LanceRoutingTest(DataJuicerTestCaseBase):
    def test_invalid_file_authority_is_not_a_lance_root(self):
        self.assertFalse(lu.is_lance_dataset_path("file://remote-host/foo.lance"))

    def test_take_respects_explicit_empty_projection(self):
        formatter = LanceFormatter("test.lance", columns=["id"])
        with patch("data_juicer.format.lance_formatter.take_lance_rows", return_value=pa.table({})) as take:
            formatter.take([], columns=[])
            self.assertEqual(take.call_args.kwargs["columns"], [])

    def test_lazy_import(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; from data_juicer.core import Exporter; "
                "from data_juicer.format import LanceFormatter; assert 'lance' not in sys.modules",
            ],
            check=True,
        )

    def test_missing_dependency(self):
        loader = LazyLoader("lance", package_name="pylance", auto_install=False)
        with (
            tempfile.TemporaryDirectory(suffix=".lance") as root,
            patch.object(lu, "_LANCE_LOADER", loader),
            patch.object(LazyLoader, "_install_package") as install,
        ):
            ds = Dataset.from_dict({"text": ["ok"]})
            with patch.dict(sys.modules, {"lance": None}):
                with self.assertRaisesRegex(ImportError, "pip install pylance"):
                    load_formatter(root).load_dataset()
                with self.assertRaisesRegex(ImportError, "pip install pylance"):
                    Exporter(root).export(ds)
                for ext in ("jsonl", "parquet"):
                    out = os.path.join(root, "sample." + ext)
                    Exporter(out).export(ds)
                    self.assertEqual(load_formatter(out).load_dataset()[0]["text"], "ok")
            install.assert_not_called()

    def test_native_import_failure_is_preserved(self):
        error = ImportError("incompatible native library")
        with patch.object(lu._LANCE_LOADER, "_load", side_effect=error):
            with self.assertRaises(ImportError) as caught:
                lu.load_lance_module()
            self.assertIs(caught.exception, error)

    def test_directory_detection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fragment = root / "fragment.lance"
            self.assertFalse(lu.is_lance_dataset_path(fragment))
            fragment.touch()
            self.assertFalse(lu.is_lance_dataset_path(fragment))
            with self.assertRaises(ValueError):
                lu.open_lance_dataset(fragment)
            with self.assertRaises(FileNotFoundError):
                lu.open_lance_dataset(root / "missing")
            with self.assertRaises(ValueError):
                load_formatter(fragment)
            child = root / "root with spaces.LANCE"
            child.mkdir()
            (root / "regular.jsonl").touch()
            self.assertFalse(lu.is_lance_dataset_path(root))
            self.assertEqual(load_formatter(root).type, "json")
            with patch("data_juicer.format.load.find_files_with_suffix", side_effect=AssertionError):
                self.assertIsInstance(load_formatter(str(child) + "/", suffixes="LANCE"), LanceFormatter)
                with self.assertRaises(IOError):
                    load_formatter(child, suffixes=[".jsonl"])
            for name in ("_versions", "data"):
                (root / name).mkdir()
            self.assertTrue(lu.is_lance_dataset_path(root))
            self.assertTrue(lu.is_lance_dataset_path(child.as_uri()))
            self.assertEqual(lu.normalize_lance_path("/"), "/")

    def test_invalid_options(self):
        for key, value in [
            ("columns", "text"),
            ("columns", [""]),
            ("version", 0),
            ("version", True),
            ("filter", 0),
            ("limit", -1),
            ("offset", False),
            ("batch_size", 0),
            ("storage_options", "none"),
            ("scan_in_order", 1),
            ("keep_row_id", 1),
            ("row_id_column", "   "),
            ("row_id_column", 42),
            ("unknown", True),
        ]:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                lu.validate_lance_read_options({key: value})
        for indices in ([True], [-1], [2.5], "1"):
            with self.assertRaisesRegex(ValueError, "indices"):
                lu.take_lance_rows("unused", indices)
        for params in ({"version": True}, {"columns": "text"}, {"path": "ftp://bucket/test"}):
            entry = {"type": "lance", "path": "s3://bucket/test", **params}
            with self.assertRaises(ValueError):
                DatasetBuilder(Namespace(dataset={"configs": [entry]}))

    def test_remote_media_anchor(self):
        table = pa.table({"images": [["a.png", None]]})
        with patch("data_juicer.format.lance_formatter.open_lance_scan") as scan:
            for scheme in ("s3", "gs", "az", "abfs", "abfss"):
                uri = f"{scheme}://bucket/data.lance"
                scan.return_value = 1, table.schema, iter(table.to_batches())
                ds = LanceFormatter(uri).load_dataset(global_cfg={"dataset_path": uri})
                scan.assert_called_with(uri, keep_row_id=False)
                self.assertEqual(ds[0]["images"], ["a.png", None])

    def test_remote_scan(self):
        entry = {"type": "lance", "path": "s3://bucket/sample.lance/", "version": 2, "columns": ["id"]}
        cfg = Namespace(dataset={"configs": [entry]})
        options = {"region": "mock-region-marker"}
        logs = []
        sink = logger.add(lambda msg: logs.append(str(msg)))
        try:
            with patch.object(lu, "load_lance_module") as load:
                native = load.return_value.dataset
                table = pa.table({"id": [1]})
                native.return_value.scanner.return_value.projected_schema = table.schema
                native.return_value.to_batches.return_value = iter(table.to_batches())
                result = DatasetBuilder(cfg).load_dataset(storage_options=options, columns=["text"])
                self.assertEqual(result.column_names, ["id"])
                native.assert_called_once_with("s3://bucket/sample.lance", version=2, storage_options=options)
                native.return_value.to_batches.assert_called_once_with(columns=["id"])
                native.return_value.to_table.assert_not_called()
        finally:
            logger.remove(sink)
        self.assertNotIn("mock-region-marker", "".join(logs))


@unittest.skipUnless(importlib.util.find_spec("lance"), "requires pylance")
class LanceFormatterTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        import lance

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = os.path.join(tmp.name, "with spaces.LANCE")
        self.table = pa.table(
            {
                "id": [0, 1, 2],
                "text": ["你好", None, "β"],
                "score": [0.2, 0.6, 0.8],
                "images": [b"a", b"b", b"c"],
                "audios": [[b"a"], [b"b"], [b"c"]],
                "videos": [["first.mp4"], [], ["last.mp4"]],
                "wide_paths": pa.array([["first.mp4"], [], ["last.mp4"]], type=pa.list_(pa.large_string())),
            }
        )
        lance.write_dataset(self.table, self.path)

    def test_projection_and_filter(self):
        columns = ["id", "text", "score"]
        result = load_formatter(self.path, columns=columns, filter="score > 0.5", text_keys=[]).load_dataset()
        self.assertTrue(result.data.table.equals(self.table.select(columns).slice(1)))
        cfg = Namespace(
            dataset={
                "configs": [
                    {
                        "type": "lance",
                        "path": self.path,
                        "version": 1,
                        "columns": ["id", "score"],
                        "filter": "score > 0.5",
                    }
                ]
            }
        )
        result = DatasetBuilder(cfg).load_dataset()
        self.assertEqual(result.column_names, ["id", "score"])
        self.assertEqual(list(result["id"]), [1, 2])
        self.assertEqual(lu.read_lance_table(self.path, offset=1, limit=1, batch_size=1)["id"].to_pylist(), [1])
        with self.assertRaisesRegex(ValueError, "custom"):
            LanceFormatter(self.path, columns=["id"], text_keys="custom").load_dataset()

    def test_row_id_scan(self):
        formatter = LanceFormatter(self.path, keep_row_id=True, storage_options={"region": "mock"})
        self.assertIsNone(formatter.resolved_version)
        ds = formatter.load_dataset()
        key = lu.DEFAULT_LANCE_ROW_ID_COLUMN
        self.assertEqual(ds.column_names, self.table.column_names + [key])
        self.assertEqual(ds.data.schema.field(key).type, pa.uint64())
        self.assertEqual(ds._lance_source, {"dataset_path": self.path, "version": 1, "row_id_column": key})
        self.assertEqual(ds._lance_source, formatter.source_metadata)
        with self.assertRaisesRegex(ValueError, "collides"):
            LanceFormatter(self.path, keep_row_id=True, row_id_column="text").load_dataset()
        schema, batches = lu.iter_lance_batches(
            self.path, columns=["id"], keep_row_id=True, row_id_column="text", offset=1, limit=1
        )
        self.assertEqual(schema.names, ["id", "text"])
        self.assertEqual(pa.Table.from_batches(batches, schema=schema)["text"].to_pylist(), [1])
        empty = lu.read_lance_table(self.path, columns=["id"], filter="id < 0", keep_row_id=True)
        self.assertEqual(empty.schema.field(key).type, pa.uint64())
        self.assertEqual(len(empty), 0)

    def test_row_id_load_strategy(self):
        entry = dict(type="lance", path=self.path, columns=["id"], keep_row_id=True, row_id_column="rid")
        ds = DatasetBuilder(Namespace(dataset={"configs": [entry]})).load_dataset()
        self.assertEqual(ds.column_names, ["id", "rid"])
        self.assertEqual(list(ds["rid"]), [0, 1, 2])

    def test_media_and_suffix(self):
        cfg = Namespace(dataset_path="", image_key="images", audio_key="audios", video_key="videos")
        result = load_formatter(self.path + "/", text_keys="text", add_suffix=True).load_dataset(global_cfg=cfg)
        self.assertEqual(list(result["id"]), [0, 2])
        self.assertEqual(result[0]["images"], b"a")
        self.assertEqual(result[1]["audios"], [b"c"])
        self.assertEqual(result[0]["videos"], [os.path.join(self.path, "first.mp4")])
        self.assertEqual(result[0][Fields.suffix], ".lance")
        self.assertEqual(cfg.dataset_path, "")
        self.assertEqual(cfg.image_key, "images")
        self.assertEqual(cfg.audio_key, "audios")

    def test_text_free_media_paths(self):
        cfg = Namespace(dataset_path="")
        result = LanceFormatter(self.path, text_keys=[]).load_dataset(global_cfg=cfg)
        self.assertEqual(len(result), 3)
        self.assertEqual(result[0]["videos"], [os.path.join(self.path, "first.mp4")])
        self.assertEqual(result[0]["images"], b"a")
        self.assertEqual(cfg.dataset_path, "")

    def test_projected_large_string_paths(self):
        cfg = Namespace(dataset_path="", video_key="wide_paths")
        formatter = LanceFormatter(self.path, text_keys="text", columns=["id", "wide_paths"])
        result = formatter.load_dataset(global_cfg=cfg)
        self.assertEqual(result.column_names, ["id", "wide_paths"])
        self.assertEqual(result[2]["wide_paths"], [os.path.join(self.path, "last.mp4")])
        self.assertEqual(cfg.video_key, "wide_paths")

    def test_nullable_paths(self):
        import lance

        absolute = os.path.join(self.path, "absolute.png")
        urls = ["http://example.org/a", "https://example.org/b", "s3://bucket/c", "az://bucket/d"]
        rows = [["a.png", None], [None, "b.png"], [None], None, [absolute, "c.png", None, "", *urls], []]
        expected = [
            [os.path.join(self.path, "a.png"), None],
            [None, os.path.join(self.path, "b.png")],
            [None],
            None,
            [absolute, os.path.join(self.path, "c.png"), None, "", *urls],
            [],
        ]
        for outer in (pa.list_, pa.large_list):
            for inner in (pa.string(), pa.large_string()):
                dtype = outer(inner)
                with self.subTest(dtype=dtype):
                    table = pa.table(
                        {
                            "images": pa.array(rows, type=dtype),
                            "text": ["", "b", "c", "d", "e", "f"],
                            "annotation": list(range(len(rows))),
                        }
                    )
                    lance.write_dataset(table, self.path, mode="overwrite")
                    cfg = Namespace(image_key="images", dataset_path="")
                    ds = LanceFormatter(self.path, text_keys="text", batch_size=2).load_dataset(global_cfg=cfg)
                    self.assertTrue(ds.data.table.equals(table.set_column(0, "images", pa.array(expected, type=dtype))))
                    self.assertEqual(cfg.dataset_path, "")

    def test_file_uri_anchors(self):
        uri = Path(self.path).as_uri()
        for path in (self.path, uri, uri.replace("%20", " "), uri.replace("file://", "file://localhost")):
            for anchor in ("", uri):
                with self.subTest(path=path, anchor=anchor):
                    cfg = Namespace(dataset_path=anchor)
                    ds = LanceFormatter(path).load_dataset(global_cfg=cfg)
                    self.assertEqual(ds[0]["videos"], [os.path.join(self.path, "first.mp4")])
                    self.assertEqual(cfg.dataset_path, anchor)
        cfg = {"dataset_path": Path(self.path).parent.as_uri()}
        ds = LanceFormatter(uri).load_dataset(global_cfg=cfg)
        self.assertEqual(ds[0]["videos"], [os.path.join(os.path.dirname(self.path), "first.mp4")])

    def test_scan_options(self):
        schema, batches = lu.iter_lance_batches(
            self.path,
            columns=["id"],
            filter="id >= 0",
            limit=1,
            offset=1,
            batch_size=1,
            use_scalar_index=False,
            scan_in_order=True,
            version=1,
        )
        self.assertTrue(pa.Table.from_batches(batches, schema=schema).equals(self.table.select(["id"]).slice(1, 1)))

    def test_streaming_and_workers(self):
        import lance

        with (
            tempfile.TemporaryDirectory() as cache,
            patch.object(config, "HF_DATASETS_CACHE", cache),
            patch.object(lance.LanceDataset, "to_table", side_effect=AssertionError),
        ):
            ds = LanceFormatter(self.path, batch_size=2, scan_in_order=True, use_scalar_index=False).load_dataset()
            self.assertIsInstance(ds.data, MemoryMappedTable)
            self.assertEqual(Path(ds.cache_files[0]["filename"]).parent, Path(cache) / "lance_cache")
            self.assertTrue(ds.data.table.equals(self.table))
            self.assertGreater(ds.data.column("id").num_chunks, 1)
            for workers in (1, 2):
                mapped = ds.map(lambda row: {"n": row["id"] + 1}, num_proc=workers, load_from_cache_file=False)
                self.assertEqual(list(mapped["n"]), [1, 2, 3])
            self.assertEqual(list(ds.filter(lambda row: row["id"] != 1)["id"]), [0, 2])
            self.assertEqual(list(ds.select([2, 0, 2])["id"]), [2, 0, 2])

    def test_empty_scan_and_failed_stream(self):
        def broken_scan():
            yield self.table.to_batches()[0]
            raise OSError("interrupted")

        with tempfile.TemporaryDirectory() as cache, patch.object(config, "HF_DATASETS_CACHE", cache):
            columns = ["id", "text"]
            ds = LanceFormatter(self.path, columns=columns, filter="id > 10", add_suffix=True).load_dataset()
            expected = self.table.select(columns).schema.append(pa.field(Fields.suffix, pa.string()))
            self.assertEqual(ds.data.schema, expected)
            self.assertIsInstance(ds.data, InMemoryTable)
            self.assertEqual(len(ds), 0)
            self.assertEqual(list(Path(cache).rglob("*.arrow")), [])
            with patch(
                "data_juicer.format.lance_formatter.open_lance_scan", return_value=(1, self.table.schema, broken_scan())
            ):
                with self.assertRaisesRegex(OSError, "interrupted"):
                    LanceFormatter(self.path).load_dataset()
            self.assertEqual(list(Path(cache).rglob("*.arrow")), [])

    def test_multiple_text_keys(self):
        import lance

        table = pa.table({"text": ["", None, "ok", "a"], "other": ["a", "b", None, ""], Fields.suffix: ["x"] * 4})
        lance.write_dataset(table, self.path, mode="overwrite")
        ds = LanceFormatter(self.path, batch_size=2, text_keys=["text", "other"], add_suffix=True).load_dataset()
        self.assertTrue(ds.data.table.equals(table.take([0, 3])))

    def test_take(self):
        formatter = LanceFormatter(self.path, columns=["id", "images"])
        result = formatter.take([2, 0, 2])
        self.assertTrue(result.data.table.equals(self.table.select(["id", "images"]).take([2, 0, 2])))
        self.assertTrue(formatter.take([], columns=["text"]).data.table.equals(self.table.select(["text"]).slice(0, 0)))
        self.assertTrue(lu.take_lance_rows(self.path, [1, 0]).equals(self.table.take([1, 0])))
