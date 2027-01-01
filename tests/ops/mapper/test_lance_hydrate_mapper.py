import importlib.util
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import yaml
from datasets import Dataset, config
from datasets.table import InMemoryTable, MemoryMappedTable

from data_juicer.config import init_configs
from data_juicer.core import DefaultExecutor, Exporter
from data_juicer.core.data import NestedDataset
from data_juicer.format import LanceFormatter
from data_juicer.ops import OPERATORS
from data_juicer.ops.mapper import LanceHydrateMapper
from data_juicer.utils import lance_utils as lu
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

ROW_ID = lu.DEFAULT_LANCE_ROW_ID_COLUMN
LIGHT = ["id", "text", "score"]
HEAVY = ["images", "image_bytes", "embedding", "meta"]
OPEN_DATASET = "data_juicer.ops.mapper.lance_hydrate_mapper.open_lance_dataset"


class LanceHydrateValidationTest(DataJuicerTestCaseBase):
    @patch(OPEN_DATASET, side_effect=AssertionError)
    def test_source_path_mismatch(self, opened):
        target = "s3://bucket/b.lance"
        mapper = LanceHydrateMapper(target, ["payload"])
        dataset = Dataset.from_dict({ROW_ID: [0]})
        for path in ("s3://bucket/a.lance", "s3://bucket/B.lance", Path("b.lance"), "ftp://bucket/b.lance", "s3:///b"):
            with self.subTest(path=path):
                dataset._lance_source = {"dataset_path": path}
                with self.assertRaisesRegex(ValueError, "source path mismatch") as error:
                    mapper.run(dataset)
                self.assertIn(str(path), str(error.exception))
                self.assertIn(target, str(error.exception))
        dataset._lance_source = {"dataset_path": 0}
        with self.assertRaisesRegex(ValueError, "dataset_path"):
            mapper.run(dataset)
        opened.assert_not_called()

    @patch(OPEN_DATASET, side_effect=AssertionError)
    def test_equivalent_remote_source(self, opened):
        mapper = LanceHydrateMapper("s3://bucket/a.lance", ["payload"])
        source = {"dataset_path": "S3://Bucket/a.lance/", "version": 7}
        mapper._validate_source_path(source)
        self.assertEqual(mapper._effective_version(source), 7)
        opened.assert_not_called()

    def test_missing_dependency(self):
        self.assertIs(OPERATORS.modules["lance_hydrate_mapper"], LanceHydrateMapper)
        loader = LazyLoader("lance", package_name="pylance", auto_install=False)
        with (
            tempfile.TemporaryDirectory(suffix=".lance") as root,
            patch.object(lu, "_LANCE_LOADER", loader),
            patch.dict(sys.modules, {"lance": None}),
            patch.object(LazyLoader, "_install_package") as install,
        ):
            mapper = LanceHydrateMapper(root, ["images"])
            with self.assertRaisesRegex(ImportError, "pip install pylance"):
                mapper.run(Dataset.from_dict({ROW_ID: [0]}))
            install.assert_not_called()

    def test_constructor(self):
        for key, values in {
            "columns": [[], ["a", "a"], [" "], "a", None, [ROW_ID]],
            "version": [False, 0, -1, 1.5],
            "storage_options": ["invalid"],
            "batch_size": [None, True, 0, -1, 2.5],
            "row_id_column": [None, 1, " ", "images"],
            "drop_row_id": [1],
            "overwrite_existing": ["false"],
            "media_path_anchor": [" ", 1],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    LanceHydrateMapper("s3://bucket/test.lance", **{"columns": ["images"], key: value})
        mapper = LanceHydrateMapper("s3://bucket/test.lance", ["images"])
        for process in (mapper.process_single, mapper.process_batched):
            with self.assertRaisesRegex(NotImplementedError, "run"):
                process({})


@unittest.skipUnless(importlib.util.find_spec("lance"), "requires pylance")
class LanceHydrateTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        import lance

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).absolute() / "space dir"
        self.root.mkdir()
        self.path = str(self.root / "mm.lance")
        self.cache = self.root / "cache"
        cache = patch.object(config, "HF_DATASETS_CACHE", self.cache)
        cache.start()
        self.addCleanup(cache.stop)
        ids = range(30)
        self.table = pa.table(
            {
                "id": ids,
                "text": ["keep me" if i % 5 == 0 else "x" for i in ids],
                "score": [i / 30 for i in ids],
                "images": [["a.png", None], [None, "b.png"], None, [], ["", "s3://bucket/a"], ["/abs.png"]] * 5,
                "image_bytes": [bytes([i, 0, 255]) for i in ids],
                "embedding": pa.array([[float(i)] * 16 for i in ids], type=pa.list_(pa.float32(), 16)),
                "meta": [{"nested": {"tags": [i, i + 1]}} for i in ids],
                "videos": [[f"{i}.mp4"] for i in ids],
            }
        )
        self.ds = lance.write_dataset(self.table, self.path, max_rows_per_file=10, max_rows_per_group=10)
        self.assertEqual(len(self.ds.get_fragments()), 3)

    def light(self, **kwargs):
        return LanceFormatter(self.path, columns=LIGHT, keep_row_id=True, **kwargs).load_dataset()

    def _write_table(self, name):
        import lance

        path = str(self.root / f"table_{name}.lance")
        table = pa.table({"id": [1], "text": [name], "score": [0.5], "payload": [f"payload_{name}".encode()]})
        ds = lance.write_dataset(table, path)
        self.assertEqual(ds.to_table(with_row_id=True)["_rowid"].to_pylist(), [0])
        return path

    def test_rejects_other_table_before_open(self):
        path_a, path_b = self._write_table("a"), self._write_table("b")
        original = LanceFormatter(path_a, columns=["id", "text"], keep_row_id=True).load_dataset()
        empty = original.filter(lambda row: False)
        self.assertEqual(len(empty), 0)
        first = LanceHydrateMapper(path_a, ["score"], drop_row_id=False).run(original)
        with patch(OPEN_DATASET) as opened, patch("lance.dataset") as native:
            for name, subset in (("original", original), ("empty", empty), ("second stage", first)):
                for version in (None, 1):
                    with self.subTest(view=name, version=version):
                        mapper = LanceHydrateMapper(path_b, columns=["payload"], version=version)
                        with self.assertRaisesRegex(ValueError, "source path mismatch") as error:
                            mapper.run(subset)
                        self.assertIn(path_a, str(error.exception))
                        self.assertIn(path_b, str(error.exception))
            opened.assert_not_called()
            native.assert_not_called()

    def test_equivalent_paths_inherit_snapshot(self):
        import lance

        path = self._write_table("a")
        formatter = LanceFormatter(path, columns=["id", "text"], keep_row_id=True)
        original = formatter.load_dataset()
        ds = lance.dataset(path)
        ds.delete("id = 1")
        self.assertEqual(ds.version, formatter.resolved_version + 1)
        uri = Path(path).as_uri()
        link = self.root / "alias.lance"
        link.symlink_to(path, target_is_directory=True)
        for alias in (
            path + "/",
            os.path.relpath(path),
            uri,
            uri.replace("%20", " "),
            uri.replace("file://", "file://localhost"),
            link,
        ):
            with self.subTest(alias=alias):
                result = LanceHydrateMapper(alias, ["payload"], drop_row_id=False).run(original)
                self.assertEqual(result._lance_source["version"], formatter.resolved_version)
                self.assertEqual(result[0]["payload"], b"payload_a")

    def test_unknown_source_uses_configured_path(self):
        path = self._write_table("a")
        mapper = LanceHydrateMapper(path, ["payload"])
        dataset = Dataset.from_dict({ROW_ID: [0]})
        self.assertEqual(mapper.run(dataset)[0]["payload"], b"payload_a")
        for source in (None, {}, "unknown", *({"dataset_path": p, "version": 999} for p in (None, "", "  "))):
            with self.subTest(source=source):
                dataset._lance_source = source
                self.assertEqual(mapper.run(dataset)[0]["payload"], b"payload_a")

    def test_eager_and_late_exports(self):
        import lance

        def select(dataset):
            return dataset.filter(lambda row: row["id"] % 5 == 0).select([5, 0, 4, 2, 3, 1])

        eager = select(LanceFormatter(self.path, text_keys="text").load_dataset())
        formatter = LanceFormatter(self.path, columns=LIGHT, keep_row_id=True)
        subset = select(formatter.load_dataset())
        self.assertIsNotNone(subset._indices)
        late = LanceHydrateMapper(self.path, HEAVY + ["videos"], version=formatter.resolved_version, batch_size=2).run(
            subset
        )
        self.assertIsInstance(late.data, MemoryMappedTable)
        self.assertNotIn(ROW_ID, late.column_names)
        for name, data in (("late", late), ("eager", eager)):
            Exporter.to_lance(data, str(self.root / f"{name}.lance"))
        actual, expected = [lance.dataset(str(self.root / f"{name}.lance")).to_table() for name in ("late", "eager")]
        self.assertEqual(actual["id"].to_pylist(), [25, 0, 20, 10, 15, 5])
        self.assertTrue(actual.equals(expected))

    def test_filtered_deleted_multifragment(self):
        import lance

        ds = lance.write_dataset(self.table.slice(0, 10), self.path, mode="overwrite")
        ds = lance.write_dataset(self.table.take(list(range(10, 30))), self.path, mode="append")
        ds.delete("id IN (1, 15, 19, 26)")
        subset = self.light(filter="score >= 0.5", row_id_column="rid")
        self.assertGreater(max(subset["rid"]), 2**32)
        actual = LanceHydrateMapper(self.path, ["image_bytes", "meta"], row_id_column="rid").run(subset)
        expected = ds.to_table(columns=LIGHT + ["image_bytes", "meta"], filter="score >= 0.5")
        self.assertTrue(actual.data.table.equals(expected))

    def test_duplicate_row_ids(self):
        subset = self.light()
        ids = list(subset[ROW_ID])
        order = [22, 0, 22, 11, 0, 22, 11, 11, 0]
        with (
            patch(OPEN_DATASET, return_value=self.ds) as opened,
            patch.object(self.ds, "_take_rows", wraps=self.ds._take_rows) as take,
        ):
            actual = LanceHydrateMapper(self.path, ["image_bytes"]).run(subset.select(order))
            opened.assert_called_once()
            take.assert_called_once_with([ids[22], ids[0], ids[11]], columns=["image_bytes"])
        self.assertTrue(actual.data.table.equals(self.table.select(LIGHT + ["image_bytes"]).take(order)))

    def test_hydration_windows_split_physical_chunks(self):
        ids = list(self.light()[ROW_ID])[:9]
        chunks = pa.chunked_array([ids[:3], ids[3:7], ids[7:]], type=pa.uint64())
        subset = Dataset(pa.table({"id": range(9), ROW_ID: chunks}))
        with (
            patch(OPEN_DATASET, return_value=self.ds),
            patch.object(self.ds, "_take_rows", wraps=self.ds._take_rows) as take,
        ):
            actual = LanceHydrateMapper(self.path, ["image_bytes"], batch_size=4).run(subset)
            self.assertEqual([call.args[0] for call in take.call_args_list], [ids[:4], ids[4:8], ids[8:]])
        self.assertTrue(actual.data.table.equals(self.table.select(["id", "image_bytes"]).slice(0, 9)))

    def test_snapshot_and_stale_ids(self):
        import lance

        formatter = LanceFormatter(self.path, columns=LIGHT, keep_row_id=True)
        original = formatter.load_dataset()
        version = formatter.resolved_version
        ds = lance.write_dataset(self.table.slice(0, 1), self.path, mode="append")
        self.assertEqual(ds.version, version + 1)
        ds.delete("id = 2")
        with self.assertRaisesRegex(ValueError, "deleted or missing"):
            lu.take_lance_rows_by_id(ds, [original[2][ROW_ID]], columns=["text"])
        ds.optimize.compact_files(target_rows_per_fragment=100)
        with self.assertRaisesRegex(ValueError, f"version={ds.version}"):
            LanceHydrateMapper(self.path, ["image_bytes"], version=ds.version).run(original)
        for pin in (version, None):
            result = LanceHydrateMapper(self.path, ["image_bytes"], version=pin).run(original)
            self.assertTrue(result.data.table.equals(self.table.select(LIGHT + ["image_bytes"])))

    def test_progressive_hydration(self):
        subset = self.light()
        first = LanceHydrateMapper(self.path, ["images"], drop_row_id=False).run(subset)
        self.assertEqual(first._lance_source, subset._lance_source)
        self.assertIn(ROW_ID, first.column_names)
        visual = first.filter(lambda row: bool(row["images"]))
        self.ds.delete("id = 0")
        second = LanceHydrateMapper(self.path, ["videos", "embedding"]).run(visual)
        self.assertNotIn(ROW_ID, second.column_names)
        expected = LanceFormatter(self.path, version=1, columns=second.column_names, text_keys="text").load_dataset()
        self.assertTrue(
            second.data.table.equals(expected.data.table.take([i for i in range(30) if i % 6 not in (2, 3)]))
        )

    def test_progressive_hydration_split_batches(self):
        light = LanceFormatter(self.path, columns=["id"], keep_row_id=True).load_dataset()
        first = LanceHydrateMapper(self.path, ["image_bytes"], batch_size=10, drop_row_id=False).run(light)
        self.assertEqual(first.data.column("image_bytes").num_chunks, 3)

        # Simulate Arrow retaining chunks at the binary offset limit without allocating 2 GiB.
        def keep_chunks(table):
            self.assertGreater(len(table.to_batches()), 1)
            return Mock(wraps=table, combine_chunks=lambda: table)

        def split_take(*args, **kwargs):
            table = lu.take_lance_rows_by_id(*args, **kwargs)
            return keep_chunks(pa.Table.from_batches(table.to_batches(max_chunksize=6)))

        module = "data_juicer.ops.mapper.lance_hydrate_mapper"
        with patch(f"{module}.pa", wraps=pa) as arrow, patch(f"{module}.take_lance_rows_by_id", side_effect=split_take):
            arrow.Table.from_batches.side_effect = lambda parts: keep_chunks(pa.Table.from_batches(parts))
            arrow.Table.from_arrays.side_effect = lambda *a, **kw: keep_chunks(pa.Table.from_arrays(*a, **kw))
            late = LanceHydrateMapper(self.path, ["score", "images"]).run(first)

        eager = LanceFormatter(self.path, columns=["id", "image_bytes", "score", "images"]).load_dataset(
            global_cfg={"dataset_path": self.path}
        )
        self.assertEqual([b.num_rows for b in late.data.table.to_batches()], [6, 4] * 3)
        self.assertTrue(late.data.table.equals(eager.data.table))

    def test_blob_v2_hydration(self):
        import lance

        path = str(self.root / "blob.lance")
        blob = pa.field("blob", pa.large_binary(), metadata={"lance-encoding:blob": "true"})
        table = pa.table(
            {"id": [0, 1], "blob": [b"abc", b"defgh"]}, schema=pa.schema([pa.field("id", pa.int64()), blob])
        )
        try:
            ds = lance.write_dataset(table, path, data_storage_version="2.2")
        except ValueError as exc:
            if "Unknown Lance storage version: 2.2" in str(exc):
                self.skipTest("requires Lance storage version 2.2")
            raise

        for predicate in (None, "id < 0"):
            with self.subTest(predicate=predicate):
                eager = LanceFormatter(path, filter=predicate).load_dataset()
                light = LanceFormatter(path, columns=["id"], keep_row_id=True, filter=predicate).load_dataset()
                late = LanceHydrateMapper(path, ["blob"]).run(light)
                self.assertIsInstance(late.data, InMemoryTable if predicate else MemoryMappedTable)
                self.assertEqual(late.data.schema, eager.data.schema)
                self.assertTrue(late.data.table.equals(eager.data.table))

        empty = lu.take_lance_rows_by_id(ds, [], columns=["blob"])
        self.assertEqual(empty.schema, ds.scanner(columns=["blob"]).projected_schema)

    def test_media_paths(self):
        for path in (self.path, Path(self.path).as_uri()):
            for anchor in (None, self.root.as_uri()):
                with self.subTest(path=path, anchor=anchor):
                    columns = LIGHT + HEAVY
                    eager = LanceFormatter(path, columns=columns).load_dataset(global_cfg={"dataset_path": anchor})
                    light = LanceFormatter(path, columns=LIGHT, keep_row_id=True).load_dataset()
                    late = LanceHydrateMapper(path, HEAVY, media_path_anchor=anchor).run(light)
                    self.assertTrue(late.data.table.equals(eager.data.table))
                    self.assertEqual(
                        late[1]["images"], [None, str((self.root if anchor else Path(self.path)) / "b.png")]
                    )
                    self.assertIsNone(late[2]["images"])
                    self.assertTrue(late.data.column("image_bytes").equals(self.table["image_bytes"]))

    def test_empty_and_interrupted(self):
        subset = self.light()
        empty = subset.filter(lambda row: False)
        before = set(self.cache.rglob("*.arrow"))
        with patch("data_juicer.ops.mapper.lance_hydrate_mapper.take_lance_rows_by_id") as take:
            result = LanceHydrateMapper(self.path, HEAVY).run(empty)
            self.assertIsInstance(result, NestedDataset)
            self.assertIsInstance(result.data, InMemoryTable)
            self.assertEqual(len(result), 0)
            self.assertEqual(result.data.schema, self.table.select(LIGHT + HEAVY).schema)
            self.assertEqual(
                LanceHydrateMapper(self.path, HEAVY, drop_row_id=False).run(empty)._lance_source, subset._lance_source
            )
            take.assert_not_called()
            take.side_effect = [self.table.select(["image_bytes"]).slice(0, 1), KeyboardInterrupt]
            with self.assertRaises(KeyboardInterrupt):
                LanceHydrateMapper(self.path, ["image_bytes"], batch_size=1).run(subset)
        self.assertEqual(set(self.cache.rglob("*.arrow")), before)

    def test_invalid_inputs_and_overwrite(self):
        subset = self.light()
        with self.assertRaisesRegex(ValueError, "version 999"):
            LanceHydrateMapper(self.path, HEAVY, version=999).run(subset)
        with self.assertRaisesRegex(ValueError, "missing_name"):
            LanceHydrateMapper(self.path, ["missing_name"]).run(subset)
        with self.assertRaisesRegex(ValueError, "keep_row_id"):
            LanceHydrateMapper(self.path, HEAVY).run(Dataset.from_dict({"text": ["a"]}))
        with self.assertRaisesRegex(ValueError, "already exist"):
            LanceHydrateMapper(self.path, ["text"]).run(subset)
        data = Dataset.from_dict({"text": [0], ROW_ID: [0], "other": [42]})
        actual = LanceHydrateMapper(self.path, ["image_bytes", "text"], overwrite_existing=True).run(data)
        self.assertEqual(actual.column_names, ["text", "other", "image_bytes"])
        self.assertEqual(actual[0], {"text": "keep me", "other": 42, "image_bytes": bytes([0, 0, 255])})

    def test_take_guards(self):
        with patch.object(self.ds, "_take_rows", side_effect=AssertionError):
            for ids in ("1", b"1", [None], [False], [-1], [2**64], [1.5], pa.array([None]), pa.chunked_array([[None]])):
                with self.subTest(ids=ids), self.assertRaises(ValueError):
                    lu.take_lance_rows_by_id(self.ds, ids, columns=["id"])
            for columns in ([], ["id", "id"], ["missing"]):
                with self.assertRaises(ValueError):
                    lu.take_lance_rows_by_id(self.ds, [], columns=columns)
            empty = lu.take_lance_rows_by_id(self.ds, [], columns=HEAVY)
            self.assertTrue(empty.equals(self.table.select(HEAVY).slice(0, 0)))
        with self.assertRaisesRegex(ValueError, "version=1"):
            lu.take_lance_rows_by_id(self.path, [999 << 32], columns=["id"])
        actual = lu.take_lance_rows_by_id(Path(self.path), pa.chunked_array([[1], [0, 1]]), columns=["id"])
        self.assertEqual(actual["id"].to_pylist(), [1, 0, 1])

    def test_yaml_executor(self):
        import lance

        entry = dict(type="lance", path=self.path, columns=LIGHT, keep_row_id=True, version=1)
        recipe = self.root / "hydrate.yaml"
        out = str(self.root / "out.lance")
        params = dict(
            dataset={"configs": [entry]},
            export_path=out,
            work_dir=str(self.root / "job"),
            np=1,
            use_cache=False,
            use_checkpoint=False,
            open_monitor=False,
            process=[
                {"text_length_filter": {"min_len": 5}},
                {"lance_hydrate_mapper": {"dataset_path": self.path, "columns": HEAVY, "version": 1}},
            ],
        )
        recipe.write_text(yaml.safe_dump(params))
        cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
        DefaultExecutor(cfg).run()
        expected = LanceFormatter(self.path, columns=LIGHT + HEAVY, text_keys="text").load_dataset()
        self.assertTrue(lance.dataset(out).to_table().equals(expected.data.table.take(list(range(0, 30, 5)))))
