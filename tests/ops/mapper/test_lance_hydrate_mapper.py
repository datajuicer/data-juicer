import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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


class LanceHydrateValidationTest(DataJuicerTestCaseBase):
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
            patch("data_juicer.ops.mapper.lance_hydrate_mapper.open_lance_dataset", return_value=self.ds) as opened,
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
            patch("data_juicer.ops.mapper.lance_hydrate_mapper.open_lance_dataset", return_value=self.ds),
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
