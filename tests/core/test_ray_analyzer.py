import os
import unittest

import pyarrow as pa

from data_juicer.config import init_configs
from data_juicer.utils.constant import DEFAULT_PREFIX, Fields
from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase

root_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "..")
test_yaml_path = os.path.join(root_path, "tests", "config", "demo_4_test.yaml")


class RayAnalyzerTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.tmp_dir = "tmp/test_ray_analyzer/"
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self):
        super().tearDown()
        if os.path.exists(self.tmp_dir):
            import shutil

            shutil.rmtree(self.tmp_dir)

    def _get_cfg(self, subdir):
        cfg = init_configs(
            ["--config", test_yaml_path],
            allow_auto=True,
        )
        cfg.executor_type = "ray"
        cfg.export_path = os.path.join(self.tmp_dir, subdir, "res.jsonl")
        cfg.work_dir = os.path.join(self.tmp_dir, subdir)
        return cfg

    @TEST_TAG("ray")
    def test_flatten_nullable_structs(self):
        from data_juicer.core.ray_analyzer import _flatten_stats_batch

        tag = DEFAULT_PREFIX + "tag"
        stats = pa.StructArray.from_arrays(
            [pa.array([999, 2], type=pa.int32()), pa.array([999, 3])],
            names=["length", tag],
            mask=pa.array([True, False]),
        )
        meta = pa.array([None, {tag: 4, "ignored": 5}])
        table = pa.table({Fields.stats: stats, Fields.meta: meta})
        flat = _flatten_stats_batch(table)
        self.assertEqual(flat.to_pydict(), {"length": [None, 2], tag: [None, 4]})
        self.assertEqual(flat.schema.field("length").type, pa.int32())
        self.assertEqual(flat.column("length").chunk(0).buffers()[1].address, stats.field(0).buffers()[1].address)

        chunks = pa.concat_tables([table.slice(0, 1), table.slice(1)])
        chunked_flat = _flatten_stats_batch(chunks)
        self.assertEqual(chunked_flat.column("length").num_chunks, 2)
        self.assertTrue(chunked_flat.equals(flat))

        all_null = _flatten_stats_batch(table.slice(0, 1))
        self.assertEqual(all_null.schema, flat.schema)
        self.assertEqual(all_null.to_pydict(), {"length": [None], tag: [None]})

    @TEST_TAG("ray")
    def test_flatten_null_meta_preserves_stats(self):
        from data_juicer.core.ray_analyzer import _flatten_stats_batch

        tag = DEFAULT_PREFIX + "tag"
        other = DEFAULT_PREFIX + "other"
        stats = pa.array([{tag: 7}, {tag: 11}])
        meta_type = pa.struct([(tag, pa.int64()), (other, pa.int64())])
        for rows, expected in [
            ([None, None], [7, 11]),
            ([None, {tag: 13}], [None, 13]),
            ([{tag: None}, {tag: None}], [None, None]),
        ]:
            with self.subTest(rows=rows):
                meta = pa.array(rows, type=meta_type)
                flat = _flatten_stats_batch(pa.table({Fields.stats: stats, Fields.meta: meta}))
                self.assertEqual(flat.to_pydict(), {tag: expected, other: [None, None]})

    @TEST_TAG("ray")
    def test_overall_null_meta_preserves_stats(self):
        import ray

        from data_juicer.core import RayAnalyzer
        from data_juicer.core.data.ray_dataset import RayDataset

        analyzer = RayAnalyzer(self._get_cfg("null_meta"))
        tag = DEFAULT_PREFIX + "tag"
        table = pa.table({
            Fields.stats: [{tag: 7}, {tag: 11}, {tag: 99}, {tag: 99}],
            Fields.meta: [None, None, {tag: 13}, {tag: 17}],
        })
        dataset = RayDataset(ray.data.from_arrow([table.slice(0, 2), table.slice(2)]))
        overall = analyzer._compute_overall(dataset)
        self.assertEqual(overall.loc["count", tag], 4)
        self.assertEqual(overall.loc["mean", tag], 12)
        self.assertEqual(overall.loc["min", tag], 7)
        self.assertEqual(overall.loc["max", tag], 17)

    @TEST_TAG("ray")
    def test_flatten_mappings_with_leading_null(self):
        from ray.air.util.object_extensions.arrow import ArrowPythonObjectArray

        from data_juicer.core.ray_analyzer import _flatten_stats_batch

        stats = pa.array([None, [("x", 1)], [("y", 2)]], type=pa.map_(pa.string(), pa.int64()))
        tag = DEFAULT_PREFIX + "tag"
        meta = ArrowPythonObjectArray.from_objects([None, {"ignored": 1}, {tag: 3}])
        flat = _flatten_stats_batch(pa.table({Fields.stats: stats, Fields.meta: meta}))
        self.assertEqual(flat.to_pydict(), {"x": [None, 1, None], "y": [None, None, 2], tag: [None, None, 3]})

    @TEST_TAG("ray")
    def test_overall_nullable_blocks(self):
        import ray

        from data_juicer.core import RayAnalyzer
        from data_juicer.core.data.ray_dataset import RayDataset

        analyzer = RayAnalyzer(self._get_cfg("nullable_blocks"))
        tag = DEFAULT_PREFIX + "tag"
        stats_type = pa.struct(
            [("length", pa.int32()), ("width", pa.list_(pa.int32())), ("empty", pa.large_list(pa.int32()))]
        )
        stats = pa.chunked_array(
            [
                pa.array([None, None], type=stats_type),
                pa.array([None, {"length": 2, "width": [1, None, 3], "empty": []}], type=stats_type),
                pa.array([{"length": 4, "width": []}, {"length": None, "width": None}], type=stats_type),
            ]
        )
        meta = pa.array([None, None, None, {tag: 6, "ignored": 1}, {tag: 8}, None])
        table = pa.table({Fields.stats: stats, Fields.meta: meta})
        dataset = RayDataset(ray.data.from_arrow([table.slice(0, 2), table.slice(2)]))
        overall = analyzer._compute_overall(dataset)
        self.assertEqual(set(overall.columns), {"length", "width", "empty", tag})
        for col, mean in [("length", 3), ("width", 2), (tag, 7)]:
            with self.subTest(col=col):
                self.assertEqual(overall.loc["count", col], 2)
                self.assertEqual(overall.loc["mean", col], mean)
                self.assertAlmostEqual(overall.loc["std", col], 2**0.5)
                self.assertEqual(overall.loc["min", col], mean - 1)
                self.assertEqual(overall.loc["max", col], mean + 1)
        self.assertEqual(overall.loc["count", "empty"], 0)
        self.assertTrue(overall["empty"].drop("count").isna().all())

    @TEST_TAG("ray")
    def test_end2end_analysis(self):
        cfg = self._get_cfg("test_end2end")
        # use only text filters for basic test
        cfg.process = [
            {"text_length_filter": {"min_len": 10, "max_len": 10000}},
            {"words_num_filter": {"lang": "en", "min_num": 1, "max_num": 10000}},
        ]

        from data_juicer.core import RayAnalyzer

        analyzer = RayAnalyzer(cfg)
        analyzer.run()

        analysis_dir = os.path.join(cfg.work_dir, "analysis")
        self.assertTrue(os.path.exists(analysis_dir))
        self.assertTrue(os.path.exists(os.path.join(analysis_dir, "overall.csv")))
        self.assertTrue(os.path.exists(os.path.join(analysis_dir, "overall.md")))

        # verify overall_result has expected columns
        self.assertIsNotNone(analyzer.overall_result)
        self.assertGreater(len(analyzer.overall_result.columns), 0)

    @TEST_TAG("ray")
    def test_analysis_without_stats(self):
        cfg = self._get_cfg("test_no_stats")
        cfg.process = []

        from data_juicer.core import RayAnalyzer

        analyzer = RayAnalyzer(cfg)
        analyzer.run()

        analysis_dir = os.path.join(cfg.work_dir, "analysis")
        self.assertFalse(os.path.exists(os.path.join(analysis_dir, "overall.csv")))

    @TEST_TAG("ray")
    def test_analysis_with_list_numeric_columns(self):
        """Test that list-valued numeric stats (e.g. image_width) are
        correctly flattened and aggregated."""
        cfg = self._get_cfg("test_list_numeric")
        cfg.dataset_path = os.path.join(root_path, "demos/data/demo-dataset-images.jsonl")
        cfg.process = [
            {"text_length_filter": {"min_len": 1, "max_len": 10000}},
            {
                "image_shape_filter": {
                    "min_width": 1,
                    "max_width": 10000,
                    "min_height": 1,
                    "max_height": 10000,
                }
            },
        ]

        from data_juicer.core import RayAnalyzer

        analyzer = RayAnalyzer(cfg)
        analyzer.run()

        overall = analyzer.overall_result
        self.assertIsNotNone(overall)
        # image_width and image_height are list-typed stats
        self.assertIn("image_width", overall.columns)
        self.assertIn("image_height", overall.columns)
        # text_len is a scalar stat
        self.assertIn("text_len", overall.columns)
        # verify count/mean/std/min/max rows exist
        for row in ["count", "mean", "std", "min", "max"]:
            self.assertIn(row, overall.index)

    @TEST_TAG("ray")
    def test_auto_mode(self):
        cfg = self._get_cfg("test_auto")
        cfg.auto = True
        cfg.auto_num = 3
        cfg.process = [
            {"text_length_filter": {"min_len": 1, "max_len": 10000}},
        ]

        from data_juicer.core import RayAnalyzer

        analyzer = RayAnalyzer(cfg)
        analyzer.run()

        analysis_dir = os.path.join(cfg.work_dir, "analysis")
        self.assertTrue(os.path.exists(analysis_dir))
        self.assertIsNotNone(analyzer.overall_result)


if __name__ == "__main__":
    unittest.main()
