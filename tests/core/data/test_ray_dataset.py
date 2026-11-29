import json
import unittest
import os
from pathlib import Path
from tempfile import TemporaryDirectory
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


class RayFilterStatsExportTest(DataJuicerTestCaseBase):
    @TEST_TAG("ray")
    def test_manifest_publishes_completed_generations_and_preserves_previous_snapshot(self):
        import pyarrow.parquet as pq
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter
        from data_juicer.utils import scored_shard_manifest

        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "benchmark.txt"
            match = "overlapping language target"
            reference.write_text(match + "\n", encoding="utf-8")
            scores = root / "scores.parquet"
            manifest = scores / "manifest.json"

            def export(revision):
                rows = [
                    {"id": revision + "-match", "text": match},
                    {"id": revision + "-clean", "text": "ordinary green leaves"},
                ]
                dataset = RayDataset(ray.data.from_items(rows), auto_op_parallelism=False)
                op = BenchmarkContaminationFilter(
                    benchmark_path=str(reference),
                    ngram_size=5,
                    threshold=0.3,
                    num_proc=1,
                    stats_export_path=str(scores),
                    stats_export_manifest=True,
                    stats_export_reuse_scored=True,
                )
                return dataset.process(op).data.take_all()

            def snapshot_rows(snapshot):
                rows = set()
                for entry in json.loads(snapshot)["shards"]:
                    path = scores / entry["path"]
                    self.assertEqual(scored_shard_manifest.shard_receipt(path), (entry["rows"], entry["sha256"]))
                    rows.update(pq.read_table(path)["id"].to_pylist())
                return rows

            export("first")
            first = manifest.read_bytes()
            published = set(scores.iterdir())
            write_parquet = ray.data.Dataset.write_parquet

            def fail_after_writing_a_part(data, path):
                write_parquet(data.limit(1), path)
                self.assertEqual(sum(1 for shard in Path(path.removeprefix("local://")).glob("*.parquet")), 1)
                raise OSError("Export stopped")

            with patch.object(ray.data.Dataset, "write_parquet", new=fail_after_writing_a_part):
                with self.assertRaisesRegex(OSError, "Export stopped"):
                    export("failed")

            self.assertEqual(manifest.read_bytes(), first)
            self.assertEqual(set(scores.iterdir()), published)

            with patch.object(scored_shard_manifest, "shard_receipt", side_effect=OSError("Receipt read failed")):
                with self.assertRaisesRegex(OSError, "Receipt read failed"):
                    export("invalid")

            self.assertEqual(manifest.read_bytes(), first)
            self.assertEqual(set(scores.iterdir()), published)
            self.assertEqual([row["id"] for row in export("retry")], ["retry-clean"])
            self.assertEqual(snapshot_rows(first), {"first-match", "first-clean"})
            self.assertEqual(snapshot_rows(manifest.read_bytes()), {"retry-match", "retry-clean"})

    @TEST_TAG("ray")
    def test_parquet_score_shards_include_rows_before_filtering(self):
        import pyarrow.parquet as pq
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter
        from data_juicer.utils.constant import Fields, StatsKeys

        with TemporaryDirectory() as directory:
            root = Path(directory)
            benchmark = root / "benchmark.txt"
            benchmark.write_text("overlapping language target\n", encoding="utf-8")
            scores = root / "scores.PARQUET"
            dataset = RayDataset(
                ray.data.from_items(
                    [{"id": "match", "text": "overlapping language target"}, {"id": "clean", "text": "green leaves"}]
                ),
                auto_op_parallelism=False,
            )
            op = BenchmarkContaminationFilter(
                benchmark_path=str(benchmark),
                ngram_size=5,
                threshold=0.3,
                num_proc=1,
                stats_export_path=str(scores),
            )
            self.assertEqual([row["id"] for row in dataset.process(op).data.take_all()], ["clean"])
            rows = pq.read_table(scores).to_pylist()
            by_id = {row["id"]: row[Fields.stats][StatsKeys.contamination_ratio] for row in rows}
            self.assertEqual(by_id, {"match": 1.0, "clean": 0.0})

    @TEST_TAG("ray")
    def test_export_and_filter_can_share_one_scoring_pass(self):
        import pyarrow.parquet as pq
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter
        from data_juicer.utils.constant import Fields

        @ray.remote(num_cpus=0)
        class ScoredRows:
            def __init__(self):
                self.count = 0

            def add(self, rows):
                self.count += rows

            def get(self):
                return self.count

        rows = [
            {"id": "match", "text": "overlapping language target", "payload": b"match"},
            {"id": "clean", "text": "ordinary green leaves", "payload": b"retained"},
        ]
        results = []
        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "benchmark.txt"
            reference.write_text(rows[0]["text"] + "\n", encoding="utf-8")
            for reuse_scored in (False, True):
                with self.subTest(reuse_scored=reuse_scored):
                    counter = ScoredRows.remote()
                    scores = root / f"scores-{reuse_scored}.parquet"
                    op = BenchmarkContaminationFilter(
                        benchmark_path=str(reference),
                        ngram_size=5,
                        threshold=0.3,
                        num_proc=1,
                        stats_export_path=str(scores),
                        stats_export_reuse_scored=reuse_scored,
                    )
                    compute_stats = op.compute_stats

                    def count_scored_rows(batch):
                        ray.get(counter.add.remote(batch.num_rows))
                        return compute_stats(batch)

                    op.compute_stats = count_scored_rows
                    dataset = RayDataset(ray.data.from_items(rows), auto_op_parallelism=False)
                    retained = dataset.process(op).data.take_all()
                    scored = {row["id"]: row for row in pq.read_table(scores).to_pylist()}
                    self.assertEqual(ray.get(counter.get.remote()), len(rows) * (1 if reuse_scored else 2))
                    self.assertEqual(set(scored), {"match", "clean"})
                    self.assertEqual(retained, [scored["clean"]])
                    self.assertEqual(retained[0]["payload"], b"retained")
                    self.assertIn(Fields.stats, retained[0])
                    results.append((scored, retained))

        self.assertEqual(results[0], results[1])

    @TEST_TAG("ray")
    def test_failed_export_leaves_input_available_for_retry(self):
        import ray

        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.ops.filter.benchmark_contamination_filter import BenchmarkContaminationFilter

        with TemporaryDirectory() as directory:
            root = Path(directory)
            reference = root / "benchmark.txt"
            reference.write_text("overlapping language target\n", encoding="utf-8")
            source = ray.data.from_items([{"text": "ordinary green leaves"}])
            dataset = RayDataset(source, auto_op_parallelism=False)
            op = BenchmarkContaminationFilter(
                benchmark_path=str(reference),
                stats_export_path=str(root / "scores.parquet"),
                stats_export_reuse_scored=True,
                num_proc=1,
            )
            with patch.object(ray.data.Dataset, "write_parquet", side_effect=OSError("Export failed")):
                with self.assertRaisesRegex(OSError, "Export failed"):
                    dataset.process(op)

            self.assertIs(dataset.data, source)
            retained = dataset.process(op).data.take_all()
            self.assertEqual([row["text"] for row in retained], ["ordinary green leaves"])


class RayDatasetFuncsTest(DataJuicerTestCaseBase):

    def setUp(self):
        """Set up test data"""
        super().setUp()

        import ray
        from data_juicer.core.data.ray_dataset import (
            get_abs_path,
            convert_to_absolute_paths,
            set_dataset_to_absolute_path,
            preprocess_dataset,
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
        self.assertTrue(result_dict["images"][0][0].startswith("/"))
        self.assertTrue(result_dict["images"][0][1].startswith("/"))
        self.assertTrue(result_dict["images"][1][0].startswith("/"))

        # Check that videos were converted to absolute paths
        self.assertTrue(result_dict["videos"][0][0].startswith("/"))
        self.assertTrue(result_dict["videos"][1][0].startswith("/"))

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
    def test_read_json_stream(self):
        """Test reading JSON stream with RayDataset"""
        from data_juicer.core.data.ray_dataset import read_json_stream
        import pyarrow.json as js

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
        from data_juicer.core.data.ray_dataset import read_json_stream
        import pyarrow.json as js

        jsonl_path = os.path.join(self.tmp_dir, "schema_evolution.jsonl")
        rows = [{"id": i, "meta": {"url": None}} for i in range(30)]
        rows.append({"id": 999, "meta": {"url": "https://example.com"}})
        with open(jsonl_path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

        read_options = js.ReadOptions(use_threads=False, block_size=256)
        dataset = read_json_stream(jsonl_path, override_num_blocks=1, read_options=read_options)
        result = dataset.take_all()
        self.assertEqual(len(result), 31)
        self.assertEqual(result[-1]["id"], 999)
        self.assertEqual(result[-1]["meta"]["url"], "https://example.com")

    @TEST_TAG("ray")
    def test_read_json_stream_schema_evolution_with_filesystem(self):
        """Regression test: schema evolution fallback works with filesystem abstraction."""
        from data_juicer.core.data.ray_dataset import read_json_stream
        import pyarrow.json as js
        import pyarrow.fs as pafs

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
        self.assertEqual(len(result), 31)
        self.assertEqual(result[-1]["id"], 999)
        self.assertEqual(result[-1]["meta"]["url"], "https://example.com")

    @TEST_TAG("ray")
    def test_read_json_stream_stable_schema_no_fallback(self):
        """Verify stable-schema files stream without buffering (no fallback)."""
        from data_juicer.core.data.ray_dataset import read_json_stream
        import pyarrow.json as js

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
        path = os.path.join(self.tmp_dir, filename)
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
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


if __name__ == "__main__":
    unittest.main()
