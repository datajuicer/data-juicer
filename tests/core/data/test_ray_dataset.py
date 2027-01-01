import json
import os
import unittest
from unittest.mock import MagicMock, patch

from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase


class RayKeyValueGrouperTest(DataJuicerTestCaseBase):

    @TEST_TAG("ray")
    def test_groups_across_blocks_with_nested_and_multiple_keys(self):
        import pyarrow
        import ray

        from data_juicer.core.data import NestedDataset
        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.base_op import convert_dict_list_to_list_dict
        from data_juicer.ops.grouper.key_value_grouper import KeyValueGrouper

        samples = [
            {"text": "one", "meta": {"language": "en"}, "source": "a", "group_key": "keep 1"},
            {"text": "two", "meta": {"language": None}, "source": "a", "group_key": "keep 2"},
            {"text": "three", "meta": {"language": "en"}, "source": "a", "group_key": "keep 3"},
            {"text": "four", "meta": {"language": "en"}, "source": "b", "group_key": "keep 4"},
        ]
        table = pyarrow.Table.from_pylist(samples)
        ray_data = ray.data.from_arrow([table.slice(i, 1) for i in range(len(samples))])
        dataset = RayDataset(ray_data, auto_op_parallelism=False)
        op = KeyValueGrouper(group_by_keys=["meta.language", "source"])

        expected = op.process(NestedDataset.from_list(samples))
        actual = dataset.process(op).data.take_all()

        def normalize(groups):
            rows = [sorted(convert_dict_list_to_list_dict(group), key=lambda row: row["text"]) for group in groups]
            return sorted(rows, key=lambda group: group[0]["text"])

        self.assertEqual(len(actual), 3)
        self.assertEqual(normalize(actual), normalize(expected))


class RayDatasetFuncsTest(DataJuicerTestCaseBase):

    def setUp(self):
        """Set up test data"""
        super().setUp()

        from data_juicer.core.data.ray_dataset import (
            convert_to_absolute_paths,
            get_abs_path,
            preprocess_dataset,
            set_dataset_to_absolute_path,
        )

        self.get_abs_path = get_abs_path
        self.convert_to_absolute_paths = convert_to_absolute_paths
        self.set_dataset_to_absolute_path = set_dataset_to_absolute_path
        self.preprocess_dataset = preprocess_dataset

        self.test_data = [
            {
                "text": "Hello",
                "images": ["image1.jpg", "subdir/image2.png"],
                "videos": ["video1.mp4"],
                "audios": ["audio1.wav", "audio2.mp3"],
            },
            {"text": "World", "images": ["image3.jpg"], "videos": ["subdir/video2.mp4"], "audios": ["audio3.wav"]},
        ]

        self.tmp_dir = "tmp/test_ray_executor/"
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        super().tearDown()
        if os.path.exists(self.tmp_dir):
            import shutil

            shutil.rmtree(self.tmp_dir)

    def _touch_a_file(self, path):
        """Create a file at the given path"""
        with open(path, "w") as f:
            f.write("test")

    @TEST_TAG("ray")
    def test_get_abs_path_local(self):
        """Test get_abs_path function for local paths"""
        import os

        # Test relative path
        dataset_dir = self.tmp_dir
        rel_path = "image.jpg"
        full_path = os.path.join(dataset_dir, rel_path)
        self._touch_a_file(full_path)
        expected = os.path.abspath(os.path.join(dataset_dir, rel_path))
        result = self.get_abs_path(rel_path, dataset_dir)
        self.assertEqual(result, expected)

        # Test absolute path (should remain unchanged)
        abs_path = os.path.abspath(full_path)
        result = self.get_abs_path(abs_path, dataset_dir)
        self.assertEqual(result, abs_path)

        # Test remote path (should remain unchanged)
        remote_path = "http://bucket/file.jpg"
        result = self.get_abs_path(remote_path, dataset_dir)
        self.assertEqual(result, remote_path)

    @TEST_TAG("ray")
    def test_remote_manifest_media_paths(self):
        import pyarrow as pa
        import ray
        from jsonargparse import Namespace

        samples = [
            {"videos": ["videos/clip.mp4", "s3://other/copy.mp4"], "audio": "tracks/clip.wav"},
            {"videos": [], "audio": None},
        ]
        cfg = Namespace(audio_key="audio")
        for manifest, base in (
            ("s3://bucket/shards/manifest.parquet", "s3://bucket/shards"),
            ("s3://bucket/manifest.parquet", "s3://bucket"),
            ("s3://bucket", "s3://bucket"),
            ("hdfs://namenode:8020/shards/manifest.parquet", "hdfs://namenode:8020/shards"),
        ):
            with self.subTest(manifest=manifest):
                dataset = ray.data.from_arrow(pa.Table.from_pylist(samples))
                actual = self.set_dataset_to_absolute_path(dataset, manifest, cfg).take_all()
                self.assertEqual(
                    actual,
                    [
                        {
                            "videos": [f"{base}/videos/clip.mp4", "s3://other/copy.mp4"],
                            "audio": f"{base}/tracks/clip.wav",
                        },
                        samples[1],
                    ],
                )

    @TEST_TAG("ray")
    def test_convert_to_absolute_paths(self):
        """Test convert_to_absolute_paths function"""
        import pyarrow as pa

        # Create a PyArrow table similar to what would be passed to the function

        sample_data = {
            "images": [["image1.jpg", "subdir/image2.png"], ["image3.jpg"]],
            "videos": [["video1.mp4"], ["subdir/video2.mp4"]],
        }

        for key, value_list in sample_data.items():
            for sub_list in value_list:
                for path in sub_list:
                    full_path = os.path.join(self.tmp_dir, path)
                    os.makedirs(os.path.dirname(full_path), exist_ok=True)
                    self._touch_a_file(full_path)

        table = pa.Table.from_pydict(sample_data)

        dataset_dir = self.tmp_dir
        path_keys = ["images", "videos"]

        result_table = self.convert_to_absolute_paths(table, dataset_dir, path_keys)

        result_dict = result_table.to_pydict()

        # Check that images were converted to absolute paths
        self.assertTrue(os.path.isabs(result_dict["images"][0][0]))
        self.assertTrue(os.path.isabs(result_dict["images"][0][1]))
        self.assertTrue(os.path.isabs(result_dict["images"][1][0]))

        # Check that videos were converted to absolute paths
        self.assertTrue(os.path.isabs(result_dict["videos"][0][0]))
        self.assertTrue(os.path.isabs(result_dict["videos"][1][0]))

    @TEST_TAG("ray")
    def test_get_abs_path_with_nonexistent_local_path(self):
        """Test get_abs_path when local path doesn't exist"""
        # When the joined path doesn't exist, it should return the current path
        dataset_dir = "./nonexistent_dataset"
        path = "existing_file.txt"
        tgt_path = os.path.join(dataset_dir, path)
        non_tgt_path = os.path.abspath(tgt_path)
        result = self.get_abs_path(path, dataset_dir)
        self.assertEqual(result, tgt_path)
        self.assertNotEqual(result, non_tgt_path)

    @TEST_TAG("ray")
    def test_media_paths_keep_the_arrow_schema_across_batches(self):
        import pyarrow as pa

        for dtype in (pa.list_(pa.string()), pa.large_list(pa.large_string()), pa.list_(pa.string(), 2)):
            with self.subTest(dtype=dtype):
                field = pa.field("images", dtype, metadata={b"source": b"paired"})
                schema = pa.schema([field, pa.field("audio", pa.large_string()), pa.field("data", pa.binary())])
                empty = [] if not pa.types.is_fixed_size_list(dtype) else [None, None]
                rows = [
                    {"images": empty, "audio": None, "data": b"raw"},
                    {"images": None, "audio": "", "data": None},
                    {"images": ["a.png", None], "audio": "a.wav", "data": b"x"},
                    {"images": ["", "s3://other/b.png"], "audio": None, "data": b"y"},
                ]
                table = pa.Table.from_pylist(rows, schema=schema)
                batches = [table.slice(0, 0), table.slice(0, 2), table.slice(2)]
                out = [
                    self.convert_to_absolute_paths(batch, "s3://bucket/shard", ["images", "audio", "missing", "data"])
                    for batch in batches
                ]
                for batch in out:
                    self.assertTrue(batch.schema.equals(schema, check_metadata=True))
                rows[2].update(images=["s3://bucket/shard/a.png", None], audio="s3://bucket/shard/a.wav")
                self.assertEqual(pa.concat_tables(out).to_pylist(), rows)

    @TEST_TAG("ray")
    def test_multimodal_parquet_directory_round_trip(self):
        import tempfile
        from pathlib import Path

        import pyarrow as pa
        import pyarrow.parquet as pq
        from jsonargparse import Namespace

        from data_juicer.core.data.ray_dataset import RayDataset

        # The Ray head and workers share the checkout, but not their system temp directories.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as tmp:
            root = Path(tmp) / "shards"
            root.mkdir()
            schema = pa.schema([("id", pa.int64()), ("images", pa.list_(pa.string()))])
            for i, images in enumerate([[], None, ["img.jpg", None, ""]]):
                table = pa.Table.from_pylist([{"id": i, "images": images}], schema=schema)
                pq.write_table(table, root / f"part-{i}.parquet")
            ds = RayDataset(RayDataset.read("parquet", str(root)), dataset_path=str(root), cfg=Namespace())
            out = str(Path(tmp) / "output")
            ds.data.write_parquet(out)
            exported = pq.read_table(out)
            self.assertEqual(exported.schema.field("images").type, pa.list_(pa.string()))
            rows = sorted(exported.to_pylist(), key=lambda row: row["id"])
            self.assertEqual([r["images"] for r in rows], [[], None, [str(root / "img.jpg"), None, ""]])

    @TEST_TAG("ray")
    def test_read_json_stream(self):
        """Test reading JSON stream with RayDataset"""
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import read_json_stream

        LONG_TEXT_MULTIPLIER = 100_000
        BLOCK_SIZE_MB = 3
        BLOCK_SIZE_BYTES = BLOCK_SIZE_MB * 1024 * 1024

        _text = "I have a very long text. " * LONG_TEXT_MULTIPLIER  # Create a long text to test large JSON objects
        self.test_data.append({"text": _text, "images": ["image4.jpg"], "videos": [], "audios": []})
        # Create a temporary JSONL file
        jsonl_path = os.path.join(self.tmp_dir, "test.jsonl")
        with open(jsonl_path, "w") as f:
            for item in self.test_data:
                f.write(f"{json.dumps(item)}\n")

        # In PyArrow 20.0.0+, a large record can cause a 'straddling object' error.
        # We set a larger block size to allow PyArrow to read larger records.
        read_options = js.ReadOptions(block_size=BLOCK_SIZE_BYTES)  # Set block size to 3MB
        dataset = read_json_stream(jsonl_path, read_options=read_options)
        self.assertEqual(len(dataset.take(3)[2]["text"]), len(_text))

    @TEST_TAG("ray")
    def test_read_json_stream_schema_evolution(self):
        """Regression test for #936: null -> concrete type schema evolution."""
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import read_json_stream

        jsonl_path = os.path.join(self.tmp_dir, "schema_evolution.jsonl")
        rows = [{"id": i, "meta": {"url": None}} for i in range(30)]
        rows.append({"id": 999, "meta": {"url": "https://example.com"}})
        with open(jsonl_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        read_options = js.ReadOptions(use_threads=False, block_size=256)
        dataset = read_json_stream(jsonl_path, override_num_blocks=1, read_options=read_options)
        result = dataset.take_all()
        self.assertEqual(result, rows)

    @TEST_TAG("ray")
    def test_read_json_stream_mid_file_promotion(self):
        import pyarrow as pa
        import pyarrow.json as js
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        # Force Ray to publish null-only blocks before the reader sees a concrete value.
        context = ray.data.DataContext.get_current()
        with patch.object(context, "target_min_block_size", 1), patch.object(context, "target_max_block_size", 128):
            for suffix, value in (("", "value"), ("", [1, 2]), ("", {"k": 1}), (".gz", "gzip"), (".zst", [3])):
                with self.subTest(suffix=suffix, value=value):
                    rows = [{"id": i, "x": None if i < 40 else value} for i in range(50)]
                    path = self._write_rows("promotion.jsonl" + suffix, rows)

                    options = js.ReadOptions(use_threads=False, block_size=128)
                    dataset = RayDataset.read_json(path, override_num_blocks=1, read_options=options)
                    result = dataset.map_batches(
                        lambda batch: batch, batch_format="pyarrow", batch_size=None
                    ).materialize()
                    self.assertGreater(result.num_blocks(), 1)
                    self.assertEqual(result.take_all(), rows)
                    self.assertEqual(pa.Table.from_pandas(result.to_pandas()).to_pylist(), rows)

    @TEST_TAG("ray")
    def test_read_json_stream_local_compressed_fallback(self):
        import pyarrow as pa
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import JSONStreamDatasource

        rows = [{"id": i, "x": None if i < 40 else "value"} for i in range(50)]
        for suffix in (".gz", ".zst"):
            with self.subTest(suffix=suffix):
                path = self._write_rows("local.jsonl" + suffix, rows)

                options = js.ReadOptions(use_threads=False, block_size=128)
                source = JSONStreamDatasource(path, arrow_json_args={"read_options": options})
                with patch.object(source, "_filesystem", None), pa.input_stream(path) as stream:
                    tables = source._read_stream(stream, path)
                    self.assertEqual([row for table in tables for row in table.to_pylist()], rows)

    @TEST_TAG("ray")
    def test_read_json_stream_progressive_schema(self):
        import pyarrow as pa
        import pyarrow.json as js
        import ray

        from data_juicer.core.data.ray_dataset import JSONStreamDatasource

        path = self._write_rows("progressive.jsonl", [])
        source = JSONStreamDatasource(path)
        first = pa.record_batch({"id": pa.array([1], type=pa.int32()), "x": [None]})
        second = pa.record_batch({"id": [2], "x": ["value"]})
        third = pa.record_batch({"id": pa.array([3], type=pa.int32()), "x": [None]})
        fourth = pa.record_batch({"id": [4]})
        with patch.object(js, "open_json") as open_json, pa.input_stream(path) as stream:
            read = open_json.return_value.read_next_batch
            read.side_effect = [first, first.slice(0, 0), second, third, fourth, StopIteration]
            tables = source._read_stream(stream, path)
            prefix = next(tables)
            self.assertEqual(read.call_count, 1)
            self.assertEqual(prefix.schema, first.schema)
            rest = list(tables)
            self.assertEqual([table.schema for table in rest], [second.schema] * 3)

        expected = [{"id": 1, "x": None}, {"id": 2, "x": "value"}, {"id": 3, "x": None}, {"id": 4, "x": None}]
        dataset = ray.data.from_arrow([prefix, *rest])
        self.assertEqual(dataset.take_all(), expected)
        self.assertEqual(dataset.to_pandas().to_dict(orient="records"), expected)

    @TEST_TAG("ray")
    def test_read_json_stream_fallback_after_last_row(self):
        import pyarrow as pa
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import JSONStreamDatasource

        path = self._write_rows("complete.jsonl", [{"id": 1}])
        source = JSONStreamDatasource(path)
        with patch.object(js, "open_json") as open_json, pa.input_stream(path) as stream:
            open_json.return_value.read_next_batch.side_effect = [pa.record_batch({"id": [1]}), pa.ArrowTypeError()]
            tables = list(source._read_stream(stream, path))
        self.assertEqual([table.to_pylist() for table in tables], [[{"id": 1}]])

    @TEST_TAG("ray")
    def test_read_json_stream_empty(self):
        from data_juicer.core.data.ray_dataset import RayDataset

        path = self._write_rows("empty.jsonl", [])
        self.assertEqual(RayDataset.read_json(path, override_num_blocks=1).take_all(), [])

    @TEST_TAG("ray")
    def test_read_json_stream_schema_evolution_with_filesystem(self):
        """Regression test: schema evolution fallback works with filesystem abstraction."""
        import pyarrow.fs as pafs
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import read_json_stream

        jsonl_path = os.path.join(self.tmp_dir, "schema_evolution_fs.jsonl")
        rows = [{"id": i, "meta": {"url": None}} for i in range(30)]
        rows.append({"id": 999, "meta": {"url": "https://example.com"}})
        with open(jsonl_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        fs = pafs.SubTreeFileSystem(self.tmp_dir, pafs.LocalFileSystem())
        relative_path = "schema_evolution_fs.jsonl"

        read_options = js.ReadOptions(use_threads=False, block_size=256)
        dataset = read_json_stream(
            relative_path,
            filesystem=fs,
            override_num_blocks=1,
            read_options=read_options,
        )
        result = dataset.take_all()
        self.assertEqual(result, rows)

    @TEST_TAG("ray")
    def test_read_json_stream_stable_schema_no_fallback(self):
        """Verify stable-schema files stream without buffering (no fallback)."""
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import read_json_stream

        jsonl_path = os.path.join(self.tmp_dir, "stable_schema.jsonl")
        rows = [{"id": i, "meta": {"url": f"https://example.com/{i}"}} for i in range(100)]
        with open(jsonl_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        read_options = js.ReadOptions(use_threads=False, block_size=256)
        dataset = read_json_stream(jsonl_path, override_num_blocks=1, read_options=read_options)
        result = dataset.take_all()
        self.assertEqual(len(result), 100)
        self.assertEqual(result[0]["id"], 0)
        self.assertEqual(result[99]["meta"]["url"], "https://example.com/99")

    def _write_rows(self, filename, rows):
        import pyarrow as pa

        path = os.path.join(self.tmp_dir, filename)
        with pa.output_stream(path) as f:
            for row in rows:
                f.write((json.dumps(row, ensure_ascii=False) + "\n").encode())
        return path

    @TEST_TAG("ray")
    def test_read_json_stream_read_options_dict_and_unset(self):
        """read_options accepts dicts, and unset values keep the reader default."""
        from data_juicer.core.data.ray_dataset import read_json_stream

        rows = [{"id": i, "text": f"row {i}"} for i in range(20)]
        jsonl_path = self._write_rows("read_options_forms.jsonl", rows)

        # A dict is converted to ReadOptions; an empty dict and None are treated
        # as unset so Ray's ReadOptions(use_threads=False) default still applies.
        for read_options in ({"block_size": 1 << 20}, {}, None):
            with self.subTest(read_options=read_options):
                dataset = read_json_stream(jsonl_path, read_options=read_options)
                result = dataset.take_all()
                self.assertEqual(len(result), 20)
                self.assertEqual(result[0]["text"], "row 0")

    @TEST_TAG("ray")
    def test_read_json_stream_read_options_keeps_use_threads_disabled(self):
        """use_threads defaults to False, and an explicit value is preserved."""
        import pyarrow.json as js

        from data_juicer.core.data import ray_dataset

        real_read_options = js.ReadOptions
        calls = []

        def _capture(**kwargs):
            calls.append(kwargs)
            return real_read_options(**kwargs)

        rows = [{"id": i} for i in range(5)]
        jsonl_path = self._write_rows("read_options_threads.jsonl", rows)

        # Ray's datasource also builds a ReadOptions(use_threads=False) default
        # eagerly, so only the first call comes from read_json_stream itself.
        for read_options, expected in (
            ({"block_size": 4096}, {"block_size": 4096, "use_threads": False}),
            ({"use_threads": True}, {"use_threads": True}),
        ):
            with self.subTest(read_options=read_options):
                calls.clear()
                with patch.object(js, "ReadOptions", _capture):
                    ray_dataset.read_json_stream(jsonl_path, read_options=read_options)
                self.assertEqual(calls[0], expected)

    @TEST_TAG("ray")
    def test_read_json_stream_old_pyarrow_fallback(self):
        """Regression test: the pre-20.0.0 PyArrow fallback must materialize.

        The fallback delegates to ray.data.read_json, which has no meta_provider
        parameter and rejects read_options=None. Both failures only surface when
        the blocks are read, so this test takes rows rather than just building
        the dataset.
        """
        import pyarrow.json as js

        from data_juicer.core.data.ray_dataset import read_json_stream

        rows = [{"id": i, "text": f"row {i}"} for i in range(10)]
        jsonl_path = self._write_rows("old_pyarrow_fallback.jsonl", rows)

        # Hide open_json so read_json_stream takes the older-PyArrow branch.
        open_json = js.__dict__.pop("open_json")
        try:
            self.assertFalse(hasattr(js, "open_json"))
            for read_options in (None, {}, {"block_size": 1 << 20}):
                with self.subTest(read_options=read_options):
                    dataset = read_json_stream(jsonl_path, read_options=read_options)
                    result = dataset.take_all()
                    self.assertEqual(len(result), 10)
                    self.assertEqual(result[0]["text"], "row 0")
        finally:
            js.__dict__["open_json"] = open_json


class TestRayDataset(DataJuicerTestCaseBase):
    def setUp(self):
        """Set up test data"""
        super().setUp()

        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        self.data = [
            {"text": "Hello", "score": 1, "metadata": {"lang": "en"}, "labels": [1, 2, 3]},
            {"text": "World", "score": 2, "metadata": {"lang": "es"}, "labels": [4, 5, 6]},
            {"text": "Test", "score": 3, "metadata": {"lang": "fr"}, "labels": [7, 8, 9]},
        ]

        # Create fresh dataset for each test
        self.dataset = RayDataset(ray.data.from_items(self.data))

    def tearDown(self):
        """Clean up test data"""
        self.dataset = None
        super().tearDown()

    @TEST_TAG("ray")
    def test_get_column_basic(self):
        """Test basic column retrieval"""
        # Test string column
        texts = self.dataset.get_column("text")
        self.assertEqual(texts, ["Hello", "World", "Test"])

        # Test numeric column
        scores = self.dataset.get_column("score")
        self.assertEqual(scores, [1, 2, 3])

        # Test dict column
        metadata = self.dataset.get_column("metadata")
        self.assertEqual(metadata, [{"lang": "en"}, {"lang": "es"}, {"lang": "fr"}])

        # Test list column
        labels = self.dataset.get_column("labels")
        self.assertEqual(labels, [[1, 2, 3], [4, 5, 6], [7, 8, 9]])

    @TEST_TAG("ray")
    def test_get_column_with_k(self):
        """Test column retrieval with k limit"""
        # Test k=2
        texts = self.dataset.get_column("text", k=2)
        self.assertEqual(texts, ["Hello", "World"])

        # Test k larger than dataset
        texts = self.dataset.get_column("text", k=5)
        self.assertEqual(texts, ["Hello", "World", "Test"])

        # Test k=0
        texts = self.dataset.get_column("text", k=0)
        self.assertEqual(texts, [])

        # Test k=1
        texts = self.dataset.get_column("text", k=1)
        self.assertEqual(texts, ["Hello"])

        # Ray's take() defaults to 20 rows, so explicitly requesting or
        # retrieving all rows must not truncate larger datasets.
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        large_data = [{"text": str(i)} for i in range(25)]
        large_dataset = RayDataset(ray.data.from_items(large_data))
        self.assertEqual(large_dataset.get_column("text", k=25), [str(i) for i in range(25)])
        self.assertEqual(large_dataset.get_column("text"), [str(i) for i in range(25)])

    @TEST_TAG("ray")
    def test_get_column_errors(self):
        """Test error handling"""
        # Test non-existent column
        with self.assertRaises(KeyError) as context:
            self.dataset.get_column("nonexistent")
        self.assertIn("not found in dataset", str(context.exception))

        # Test negative k
        with self.assertRaises(ValueError) as context:
            self.dataset.get_column("text", k=-1)
        self.assertIn("must be non-negative", str(context.exception))

    @TEST_TAG("ray")
    def test_get_column_empty_dataset(self):
        """Test with empty dataset"""
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        empty_dataset = RayDataset(ray.data.from_items([]))

        # Should raise ValuError for empty dataset/columns
        with self.assertRaises(KeyError):
            empty_dataset.get_column("text")

    @TEST_TAG("ray")
    def test_get_column_types(self):
        """Test return type consistency"""
        # All elements should be strings
        texts = self.dataset.get_column("text")
        self.assertTrue(all(isinstance(x, str) for x in texts))

        # All elements should be ints
        scores = self.dataset.get_column("score")
        self.assertTrue(all(isinstance(x, int) for x in scores))

        # All elements should be dicts
        metadata = self.dataset.get_column("metadata")
        self.assertTrue(all(isinstance(x, dict) for x in metadata))

        # All elements should be lists
        labels = self.dataset.get_column("labels")
        self.assertTrue(all(isinstance(x, list) for x in labels))

    @TEST_TAG("ray")
    def test_get_column_preserve_order(self):
        """Test that column order is preserved"""
        texts = self.dataset.get_column("text")
        self.assertEqual(texts[0], "Hello")
        self.assertEqual(texts[1], "World")
        self.assertEqual(texts[2], "Test")

        # Test with k
        texts = self.dataset.get_column("text", k=2)
        self.assertEqual(texts[0], "Hello")
        self.assertEqual(texts[1], "World")

    @TEST_TAG("ray")
    def test_get(self):
        """Test get method for RayDataset"""
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset

        # Test with simple data
        simple_data = [{"text": "hello", "score": 1}, {"text": "world", "score": 2}, {"text": "test", "score": 3}]
        dataset = RayDataset(ray.data.from_items(simple_data))

        # Basic get
        rows = dataset.get(2)
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], {"text": "hello", "score": 1})
        self.assertEqual(rows[1], {"text": "world", "score": 2})

        # Test with nested structures
        nested_data = [
            {"text": "hello", "metadata": {"lang": "en", "source": "web"}, "tags": [1, 2, 3]},
            {"text": "world", "metadata": {"lang": "es", "source": "book"}, "tags": [4, 5, 6]},
        ]
        nested_dataset = RayDataset(ray.data.from_items(nested_data))

        # Test nested structure preservation
        rows = nested_dataset.get(1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["lang"], "en")
        self.assertEqual(rows[0]["tags"], [1, 2, 3])

        # Test edge cases
        self.assertEqual(dataset.get(0), [])
        self.assertEqual(len(dataset.get(10)), 3)  # More than dataset size
        with self.assertRaises(ValueError):
            dataset.get(-1)

        # Test type preservation
        row = dataset.get(1)[0]
        self.assertIsInstance(row, dict)
        self.assertIsInstance(row["text"], str)
        self.assertIsInstance(row["score"], int)

        large_data = [{"text": str(i)} for i in range(25)]
        large_dataset = RayDataset(ray.data.from_items(large_data))
        self.assertEqual(large_dataset.get(25), large_data)

    @TEST_TAG("ray")
    def test_process_does_not_count_before_building_plan(self):
        from data_juicer.core.data.ray_dataset import RayDataset

        ray_data = MagicMock()
        ray_data.columns.return_value = ["text"]
        dataset = RayDataset.__new__(RayDataset)
        dataset.data = ray_data
        dataset._auto_proc = False
        dataset._run_single_op = MagicMock(return_value={"text"})

        result = dataset.process(MagicMock())

        self.assertIs(result, dataset)
        ray_data.count.assert_not_called()
        ray_data.columns.assert_called_once()

    @TEST_TAG("ray")
    def test_process_skips_empty_dataset_with_known_schema(self):
        """Empty datasets with a known schema (columns() returns []) must be
        skipped instead of running operators on zero rows."""
        import pyarrow
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.mapper.punctuation_normalization_mapper import (
            PunctuationNormalizationMapper,
        )

        empty_data = pyarrow.table({"text": []})
        dataset = RayDataset(ray.data.from_arrow(empty_data))
        self.assertEqual(dataset.data.columns(), ["text"])
        self.assertEqual(dataset.data.count(), 0)

        result = dataset.process([PunctuationNormalizationMapper()])

        self.assertIs(result, dataset)


class RayFilterBatchTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        import pyarrow as pa

        from data_juicer.utils.constant import Fields, HashKeys, StatsKeys

        self.batch = pa.table(
            {
                "text": pa.array(["keep", "x"], type=pa.large_string()),
                "images": [["a.jpg"], ["b.jpg"]],
                "image_bytes": pa.array([[b"a"], [b"b"]], type=pa.list_(pa.large_binary())),
                Fields.stats: [{StatsKeys.text_len: 4}, {StatsKeys.text_len: 1}],
                Fields.suffix: [".txt", ".pdf"],
                HashKeys.is_unique: [True, False],
            },
            metadata={b"source": b"test"},
        )

    def _decision_stage(self, op, tracer=None):
        from data_juicer.core.data.ray_dataset import RayDataset

        data = MagicMock()
        data.map_batches.return_value = data
        data.materialize.return_value = data
        RayDataset(data)._run_single_op(op, set(self.batch.column_names), tracer=tracer)
        data.filter.assert_not_called()
        call = data.map_batches.call_args
        self.assertEqual(call.kwargs["batch_format"], "pyarrow")
        self.assertTrue(call.kwargs["zero_copy_batch"])
        return call.args[0]

    @TEST_TAG("ray")
    def test_projects_decision_column_and_filters_original_table(self):
        from data_juicer.ops.deduplicator.ray_basic_deduplicator import DedupSet
        from data_juicer.ops.deduplicator.ray_document_deduplicator import (
            RayDocumentDeduplicator,
        )
        from data_juicer.ops.filter.specified_numeric_field_filter import (
            SpecifiedNumericFieldFilter,
        )
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.utils.constant import Fields, HashKeys, StatsKeys

        dedup = RayDocumentDeduplicator(num_proc=1)
        dedup.backend = DedupSet()
        for op, column in [
            (TextLengthFilter(min_len=2, num_proc=1), Fields.stats),
            (SpecifiedNumericFieldFilter(field_key=StatsKeys.text_len, min_value=2, num_proc=1), Fields.stats),
            (dedup, HashKeys.is_unique),
        ]:
            with self.subTest(op=op._name):
                decide = self._decision_stage(op)
                batch = MagicMock(wraps=self.batch)
                batch.__len__.return_value = len(self.batch)
                result = decide(batch)
                batch.select.assert_called_once_with([column])
                batch.to_pydict.assert_not_called()
                batch.to_pylist.assert_not_called()
                self.assertTrue(result.equals(self.batch.slice(0, 1), check_metadata=True))
                rejected = self.batch.slice(1)
                self.assertTrue(decide(rejected).equals(rejected.slice(0, 0), check_metadata=True))

    @TEST_TAG("ray")
    def test_non_stats_and_custom_predicates(self):
        from data_juicer.ops.base_op import Filter
        from data_juicer.ops.filter.suffix_filter import SuffixFilter
        from data_juicer.ops.op_fusion import FusedFilter

        class TextFilter(Filter):
            def process_single(self, sample, rank=None):
                return sample["text"] == "keep" and rank is None

            def process_batched(self, samples):
                return [text == "keep" for text in samples["text"]]

        for batched in (False, True):
            for op in (SuffixFilter("txt", batch_mode=batched, num_proc=1), TextFilter(batch_mode=batched, num_proc=1)):
                with self.subTest(op=type(op).__name__, batched=batched):
                    decide = self._decision_stage(op)
                    self.assertTrue(decide(self.batch).equals(self.batch.slice(0, 1), check_metadata=True))
                    self.assertTrue(decide(self.batch.slice(1)).equals(self.batch.slice(0, 0), check_metadata=True))

        fused = FusedFilter("fused", [TextFilter(batch_mode=True, num_proc=1)])
        self.assertTrue(self._decision_stage(fused)(self.batch).equals(self.batch.slice(0, 1)))
        empty = self.batch.slice(0, 0)
        self.assertIs(self._decision_stage(SuffixFilter(batch_mode=True, num_proc=1))(empty), empty)

    @TEST_TAG("ray")
    def test_skip_op_error_and_single_row_predicate(self):
        from data_juicer.ops.base_op import Filter

        class FailingFilter(Filter):
            def compute_stats_single(self, sample):
                raise ValueError("failed stats")

            def process_single(self, sample):
                raise ValueError("failed predicate")

        op = FailingFilter(skip_op_error=True, num_proc=1)
        decide = self._decision_stage(op)
        self.assertEqual(op.compute_stats(self.batch.slice(0, 1))["text"], [])
        # The single-row wrapper only skips errors on batched input. Dataset.filter
        # passed plain rows to the predicate, so predicate errors still propagate.
        with self.assertRaisesRegex(ValueError, "failed predicate"):
            decide(self.batch)

    @TEST_TAG("ray")
    def test_tracer_sees_full_rejected_sample(self):
        from data_juicer.ops.filter.specified_numeric_field_filter import (
            SpecifiedNumericFieldFilter,
        )
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.utils.constant import StatsKeys

        class RecordingTracer:
            # Plain methods have no `remote` attribute, so the tracer helpers call them in-process.
            def __init__(self):
                self.filter_calls = []

            def should_trace_op(self, op_name):
                return True

            def is_collection_complete(self, op_name):
                return False

            def collect_filter_sample(self, op_name, sample, should_keep):
                self.filter_calls.append((op_name, sample, should_keep))

        for op in (
            TextLengthFilter(min_len=2, num_proc=1),
            SpecifiedNumericFieldFilter(field_key=StatsKeys.text_len, min_value=2, num_proc=1),
        ):
            with self.subTest(op=op._name):
                tracer = RecordingTracer()
                decide = self._decision_stage(op, tracer)
                self.assertTrue(decide(self.batch).equals(self.batch.slice(0, 1)))
                self.assertEqual(tracer.filter_calls, [(op._name, self.batch.to_pylist()[1], False)])


class RayComputeStrategyTest(DataJuicerTestCaseBase):
    def _get_compute_strategy(self, op):
        from data_juicer.core.data.ray_dataset import RayDataset

        ray_data = MagicMock()
        ray_data.map_batches.return_value = ray_data
        dataset = RayDataset.__new__(RayDataset)
        dataset.data = ray_data

        dataset._run_single_op(op, {"text"})

        compute_strategies = [
            call.kwargs["compute"] for call in ray_data.map_batches.call_args_list if "compute" in call.kwargs
        ]
        self.assertEqual(len(compute_strategies), 1)
        return compute_strategies[0]

    @TEST_TAG("ray")
    def test_public_compute_strategies(self):
        from ray.data import ActorPoolStrategy, TaskPoolStrategy

        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        for op_class in [PythonLambdaMapper, TextLengthFilter]:
            with self.subTest(op=op_class.__name__, mode="task"):
                op = op_class(auto_op_parallelism=False, num_proc=2, ray_execution_mode="task")
                compute = self._get_compute_strategy(op)
                self.assertIsInstance(compute, TaskPoolStrategy)
                self.assertEqual(compute.size, 2)

            with self.subTest(op=op_class.__name__, mode="actor"):
                op = op_class(auto_op_parallelism=False, num_proc=2, ray_execution_mode="actor")
                compute = self._get_compute_strategy(op)
                self.assertIsInstance(compute, ActorPoolStrategy)
                self.assertEqual(compute.min_size, 2)
                self.assertEqual(compute.max_size, 2)

            with self.subTest(op=op_class.__name__, mode="actor", concurrency="elastic"):
                op = op_class(auto_op_parallelism=False, num_proc=(1, 3), ray_execution_mode="actor")
                compute = self._get_compute_strategy(op)
                self.assertIsInstance(compute, ActorPoolStrategy)
                self.assertEqual(compute.min_size, 1)
                self.assertEqual(compute.max_size, 3)


class RayMemoryResourceTest(DataJuicerTestCaseBase):
    def _get_op_map_batches_kwargs(self, op):
        from data_juicer.core.data.ray_dataset import RayDataset

        ray_data = MagicMock()
        ray_data.map_batches.return_value = ray_data
        dataset = RayDataset.__new__(RayDataset)
        dataset.data = ray_data

        dataset._run_single_op(op, {"text"})

        op_calls = [call.kwargs for call in ray_data.map_batches.call_args_list if "compute" in call.kwargs]
        self.assertEqual(len(op_calls), 1)
        return op_calls[0]

    @TEST_TAG("ray")
    def test_cpu_operator_float_memory_forwarded(self):
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        expected_bytes = int(12.1 * 1024**3)
        for op_class in (PythonLambdaMapper, TextLengthFilter):
            for mode in ("task", "actor"):
                with self.subTest(op=op_class.__name__, mode=mode):
                    op = op_class(auto_op_parallelism=False, num_proc=2, ray_execution_mode=mode, memory=12.1)
                    kwargs = self._get_op_map_batches_kwargs(op)
                    self.assertEqual(kwargs["memory"], expected_bytes)

    @TEST_TAG("ray")
    def test_cpu_operator_string_memory_forwarded(self):
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        expected_bytes = 2 * 1024**3
        for op_class in (PythonLambdaMapper, TextLengthFilter):
            for mode in ("task", "actor"):
                with self.subTest(op=op_class.__name__, mode=mode):
                    op = op_class(auto_op_parallelism=False, num_proc=2, ray_execution_mode=mode, memory="2GB")
                    kwargs = self._get_op_map_batches_kwargs(op)
                    self.assertEqual(kwargs["memory"], expected_bytes)

    @TEST_TAG("ray")
    def test_cpu_operator_unset_or_non_positive_memory_omitted(self):
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        for memory in (None, 0, -1):
            for op_class in (PythonLambdaMapper, TextLengthFilter):
                for mode in ("task", "actor"):
                    with self.subTest(memory=memory, op=op_class.__name__, mode=mode):
                        op = op_class(auto_op_parallelism=False, num_proc=2, ray_execution_mode=mode, memory=memory)
                        kwargs = self._get_op_map_batches_kwargs(op)
                        self.assertNotIn("memory", kwargs)

    @TEST_TAG("ray")
    def test_cuda_operator_does_not_forward_cpu_memory(self):
        from data_juicer.ops.filter.text_length_filter import TextLengthFilter
        from data_juicer.ops.mapper.python_lambda_mapper import PythonLambdaMapper

        for op_class in (PythonLambdaMapper, TextLengthFilter):
            for mode in ("actor", "task"):
                with self.subTest(op=op_class.__name__, mode=mode):
                    op = op_class(
                        auto_op_parallelism=False,
                        num_proc=1,
                        accelerator="cuda",
                        num_gpus=1,
                        ray_execution_mode=mode,
                        memory=8,
                    )
                    with patch.object(op, "use_cuda", return_value=True):
                        kwargs = self._get_op_map_batches_kwargs(op)
                    self.assertNotIn("memory", kwargs)


if __name__ == "__main__":
    unittest.main()
