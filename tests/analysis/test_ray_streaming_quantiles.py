"""Local Ray coverage of distributed Arrow summaries and the RayAnalyzer opt-in."""

import csv
import json
import struct
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pyarrow as pa

from data_juicer.analysis import RayStreamingQuantileAnalysis, StreamingQuantileAnalysis
from data_juicer.analysis import ray_streaming_quantiles as distributed
from data_juicer.analysis.ray_streaming_quantiles import (
    _build_block_state_table,
    _project_columns,
    reduce_block_state_refs,
)
from data_juicer.analysis.streaming_quantiles import tie_aware_rank_error
from data_juicer.config.config import build_base_parser
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import TEST_TAG

RANKS = (0.5, 0.95, 0.99)


def _block(table, k=800):
    return _build_block_state_table(table, k=k, backend="builtin", chunk_size=1024, fields=None, seed=42)


def _replace_payload(table, payload):
    rows = table.to_pylist()
    rows[1].update(state_bytes=payload, payload_bytes=len(payload))
    return pa.Table.from_pylist(rows, schema=table.schema)


def _change_header(table, **changes):
    payload = table["state_bytes"][1].as_py()
    end = 12 + struct.unpack_from(">I", payload, 8)[0]
    header = json.loads(payload[12:end])
    header.update(changes)
    raw = json.dumps(header).encode()
    return _replace_payload(table, payload[:8] + struct.pack(">I", len(raw)) + raw + payload[end:])


@unittest.skipUnless(find_spec("ray"), "Ray is optional")
class RayStreamingQuantilesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import ray

        cls.ray = ray
        if not ray.is_initialized():
            ray.init(num_cpus=2, include_dashboard=False, log_to_driver=False)
            cls.addClassCleanup(ray.shutdown)

    def _analyze(self, tables, **kwargs):
        dataset = self.ray.data.from_arrow(tables)
        return RayStreamingQuantileAnalysis(dataset, backend="builtin", **kwargs).analyze(RANKS)

    def _check(self, field, rows, finite, **counts):
        exact = np.sort(finite)
        self.assertEqual(field["sample_count"], rows)
        self.assertEqual(field["finite_count"], len(exact))
        for key in (
            "null_count",
            "null_list_count",
            "null_element_count",
            "empty_list_count",
            "nan_count",
            "pos_inf_count",
            "neg_inf_count",
            "non_finite_count",
        ):
            self.assertEqual(field[key], counts.get(key, 0), key)
        self.assertEqual(field["min"], exact[0])
        self.assertEqual(field["max"], exact[-1])
        self.assertAlmostEqual(field["mean"], exact.mean(), delta=1e-9)
        self.assertAlmostEqual(field["std"], exact.std(ddof=1), delta=1e-9)
        for rank in RANKS:
            self.assertLessEqual(tie_aware_rank_error(exact, rank, field["quantiles"][str(rank)]), 0.005)

    @TEST_TAG("ray")
    def test_null_leading_empty_and_sparse_blocks(self):
        early = pa.table({Fields.stats: [{"x": None, "ys": []}] * 2})
        late = pa.StructArray.from_arrays(
            [
                pa.array([1, 3, 5, np.nan, np.inf, -np.inf]),
                pa.array([[2, None, 6], None, [], [np.nan, np.inf], [-np.inf], [4]]),
                pa.array([7, 9, 11, 13, 15, 17]),
            ],
            names=["x", "ys", "late"],
        )
        blocks = [pa.table({Fields.stats: pa.nulls(2)}), early, early.slice(0, 0), pa.table({Fields.stats: late})]
        refs = [self.ray.put(_block(block)) for block in blocks]
        state, metrics = reduce_block_state_refs(refs, k=800, backend="builtin", fan_in=2)
        self.assertEqual(metrics["num_blocks"], 4)
        self.assertEqual(state.total_rows, 10)
        fields = state.summarize(RANKS)["fields"]
        dirty = dict(nan_count=1, pos_inf_count=1, neg_inf_count=1, non_finite_count=3)
        self._check(fields["x"], 10, [1, 3, 5], null_count=4, **dirty)
        self._check(
            fields["ys"],
            10,
            [2, 4, 6],
            null_count=4,
            null_list_count=1,
            null_element_count=1,
            empty_list_count=3,
            **dirty,
        )
        self._check(fields["late"], 10, [7, 9, 11, 13, 15, 17], null_count=4)
        # Ray Data can forward a zero-row input unchanged, bypassing the map function.
        mapped = self._analyze(blocks, fan_in=2)
        self.assertEqual(mapped["total_rows"], 10)
        for name, field in fields.items():
            for key in ("sample_count", "finite_count", "null_count", "quantiles"):
                self.assertEqual(mapped["fields"][name][key], field[key])
        result = self._analyze([blocks[0], blocks[-1]], fields=["stats.late"], chunk_size=2)
        self._check(result["fields"]["late"], 8, [7, 9, 11, 13, 15, 17], null_count=2)

    @TEST_TAG("ray")
    def test_empty_and_projected_datasets(self):
        for tables, rows in (([], 0), (pa.table({"text": ["a", "b"]}), 2)):
            result = self._analyze(tables)
            self.assertEqual(result["total_rows"], rows)
            self.assertEqual(result["fields"], {})
            metrics = result["distributed_metrics"]
            self.assertTrue(all(v == 0 for k, v in metrics.items() if k != "fan_in"))
        result = self._analyze(pa.table({Fields.stats: pa.nulls(4)}))
        self.assertEqual(result["total_rows"], 4)
        self.assertEqual(result["fields"], {})
        result = self._analyze([pa.table({"x": pa.array([], pa.int64())})] * 3, fan_in=2)
        self.assertEqual(result["total_rows"], 0)
        self.assertEqual(result["fields"], {})
        cols = [Fields.stats, Fields.meta, "text", "score"]
        self.assertEqual(_project_columns(cols, None), cols[:2])
        self.assertEqual(_project_columns(cols, ("stats.x",)), [Fields.stats])
        self.assertEqual(_project_columns(cols, (f"{Fields.meta}.x",)), [Fields.meta])
        self.assertEqual(_project_columns(cols, ("score",)), [Fields.stats, Fields.meta, "score"])
        self.assertEqual(_project_columns(["text", "images", "audios", "videos", "x"], None), ["x"])
        self.assertEqual(_project_columns(["text", "x", "y"], ("y",)), ["y"])

    @TEST_TAG("ray")
    def test_uneven_trees_and_block_orders(self):
        rng = np.random.default_rng(314)
        n = 17 * 2048
        x = rng.lognormal(2, 2, n)
        y = rng.exponential(4, 2 * n)
        table = pa.table({"x": x, "y": pa.ListArray.from_arrays(np.arange(0, 2 * n + 1, 2), y)})
        blocks = [_block(table.slice(i, 2048)) for i in range(0, n, 2048)]
        self.assertEqual(blocks[0], _block(table.slice(0, 2048)))
        self.assertNotEqual(*[distributed._block_seed(table.slice(i, 2048), 42) for i in (0, 2048)])
        refs = [self.ray.put(block) for block in blocks]
        orders = [refs, refs[::-1], [refs[i] for i in rng.permutation(17)]]
        for fan_in, levels, tasks in [(2, 5, 27), (4, 3, 11), (8, 2, 5)]:
            for order in orders:
                with self.subTest(fan_in=fan_in, first=refs.index(order[0])):
                    state, metrics = reduce_block_state_refs(order, k=800, backend="builtin", fan_in=fan_in)
                    self.assertEqual(metrics["max_task_fan_in"], fan_in)
                    self.assertEqual(metrics["tree_levels"], levels)
                    self.assertEqual(metrics["num_merge_tasks"], tasks)
                    self.assertEqual(state.total_rows, n)
                    fields = state.summarize(RANKS)["fields"]
                    self._check(fields["x"], n, x)
                    self._check(fields["y"], n, y)

    @TEST_TAG("ray")
    def test_driver_collects_only_metadata_sizes_and_final_payloads(self):
        block = _block(pa.table({"x": [1, 2], "y": [3, 4]}))
        ref = self.ray.put(block)
        for count in (1, 2, 11):
            fetched = []

            def collect(refs):
                result = self.ray.get(refs)
                fetched.append(result)
                return result

            with patch.object(distributed, "_get", side_effect=collect):
                state, metrics = reduce_block_state_refs([ref] * count, k=800, backend="builtin", fan_in=2)
            metas, final, *sizes = fetched
            self.assertTrue(all(set(meta) == {"group_rows", "map_output_bytes", "field_sizes"} for meta in metas))
            self.assertTrue(all(isinstance(v, int) for meta in metas for v in meta["field_sizes"].values()))
            if count <= 2:
                self.assertEqual(metrics["tree_levels"], 1)
                self.assertEqual(sizes, [])
                final = final.values()
                intermediate = 0
            else:
                self.assertTrue(all(isinstance(v, int) for v in sizes[0]))
                # Three outputs at level one, then a pair plus a carried singleton, per field.
                self.assertEqual(len(sizes[0]), 8)
                intermediate = sum(sizes[0]) + sum(sum(m["field_sizes"].values()) for m in metas)
            self.assertEqual(len(final), 2)
            self.assertTrue(all(isinstance(payload, bytes) for payload in final))
            self.assertEqual(state.total_rows, count * 2)
            mapped = count * sum(block["payload_bytes"].to_pylist())
            received = sum(map(len, final))
            self.assertEqual(metrics["map_output_bytes"], mapped)
            self.assertEqual(metrics["driver_received_bytes"], received)
            self.assertEqual(metrics["tree_intermediate_bytes"], intermediate)
            self.assertEqual(metrics["total_serialized_transfer_bytes"], mapped + intermediate + received)

    @TEST_TAG("ray")
    def test_reject_invalid_parameters_before_execution(self):
        for name, bad_values in {
            "k": (True, 1, 8.0),
            "fan_in": (1, 0, -2, True, 2.5),
            "chunk_size": (False, 0, 1.5),
            "fields": ("x", [None], [""], {"x"}),
            "seed": (True, -1, 2.5),
            "backend": ("invalid",),
        }.items():
            for value in bad_values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    RayStreamingQuantileAnalysis(None, **{name: value})
                if name == "fan_in":
                    with self.assertRaises(ValueError):
                        reduce_block_state_refs([], k=800, backend="builtin", fan_in=value)
        for ranks in ([True], [np.nan], [np.inf], [-1], [1.1], "0.5", 0.5):
            with self.subTest(ranks=ranks), self.assertRaises(ValueError):
                RayStreamingQuantileAnalysis(None, seed=None).analyze(ranks)
        parser = build_base_parser()
        self.assertEqual(parser.get_defaults().streaming_quantile_fan_in, 8)
        self.assertEqual(parser.parse_args(["--auto", "--streaming_quantile_fan_in", "4"]).streaming_quantile_fan_in, 4)

    @TEST_TAG("ray")
    def test_reject_incompatible_and_corrupt_states(self):
        data = pa.table({Fields.stats: [{"x": 2}, {"x": 1}]})
        good = _block(data)
        raw = good["state_bytes"][1].as_py()
        ref = self.ray.put(good)
        for reason, bad in {
            "k": _block(data, k=100),
            "backend": _change_header(good, backend="datasketches"),
            "version": _change_header(good, version=99),
            "field_name": _change_header(good, field_name="other"),
            "source_section": _change_header(good, source_section="meta"),
            "value_kind": _block(pa.table({Fields.stats: [{"x": [1, 2]}]})),
            "truncated": _replace_payload(good, raw[:-1]),
            "corrupt": _replace_payload(good, b"bad"),
            "schema": good.drop(["field_name"]),
            "metadata": good.slice(1),
            "size": good.set_column(4, "payload_bytes", pa.array([0, 42])),
            "understated rows": good.set_column(2, "block_rows", pa.array([1, 1])),
            "overstated rows": good.set_column(2, "block_rows", pa.array([5, 5])),
        }.items():
            with self.subTest(reason=reason), self.assertRaises(ValueError):
                reduce_block_state_refs([ref, self.ray.put(bad)], k=800, backend="builtin", fan_in=2)
        # Force the mismatch to arise only when two per-field partials meet.
        bad = self.ray.put(_change_header(good, source_section="meta"))
        with self.assertRaisesRegex(ValueError, "source_section"):
            reduce_block_state_refs([ref] * 4 + [bad], k=800, backend="builtin", fan_in=2)

    @TEST_TAG("ray")
    def test_skewed_partitions_do_not_average_percentiles(self):
        # An intermediate gap at rank 5/7 makes the naive estimate fail at all three ranks.
        parts = [np.linspace(0, 10, 20000), np.linspace(1000, 1010, 20000), np.linspace(100000, 200000, 16000)]
        exact = np.concatenate(parts)
        for rank in RANKS:
            naive = np.mean([np.quantile(part, rank) for part in parts])
            self.assertGreater(tie_aware_rank_error(exact, rank, naive), 0.15)
        result = self._analyze([pa.table({"x": part}) for part in parts], fan_in=2)
        self.assertEqual(result["distributed_metrics"]["num_blocks"], 3)
        self._check(result["fields"]["x"], len(exact), exact)

    @TEST_TAG("ray")
    def test_standalone_parity_and_export(self):
        arrays = [
            pa.array([[1, None], None, [99, 100], [2, 3]], type=dtype)
            for dtype in (pa.list_(pa.int64()), pa.large_list(pa.int64()), pa.list_(pa.int64(), 2))
        ]
        stats = pa.StructArray.from_arrays(arrays, names=["a", "b", "c"], mask=pa.array([False, False, True, False]))
        table = pa.table(
            {
                Fields.stats: stats,
                Fields.meta: [{"score": i} for i in range(4)],
                "id": [5, 6, 7, 8],
                "text": ["ignored"] * 4,
                "other": [9] * 4,
            }
        )
        self._compare_exports(
            table,
            ["stats.a", f"{Fields.stats}.b", "c", "meta.score", "id"],
            {"a": [1, 2, 3], "b": [1, 2, 3], "c": [1, 2, 3], "score": range(4), "id": range(5, 9)},
        )

    @TEST_TAG("ray")
    @unittest.skipUnless(hasattr(pa, "json_"), "Arrow JSON extension unavailable")
    def test_json_stats(self):
        stats = pa.array(['{"x": 1, "skip": 9}', None, '{"x": 5}', '{"x": 3}'], type=pa.json_())
        self._compare_exports(pa.table({Fields.stats: stats}), ["stats.x"], {"x": [1, 3, 5]})

    def _compare_exports(self, table, fields, expected):
        tables = [table.slice(0, 2), table.slice(2)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp) / name for name in ("local", "ray")]
            opts = dict(fields=fields, chunk_size=1, backend="builtin")
            local = StreamingQuantileAnalysis(tables, paths[0], **opts).analyze(RANKS)
            result = RayStreamingQuantileAnalysis(self.ray.data.from_arrow(tables), paths[1], **opts).analyze(RANKS)
            self.assertEqual(result.keys() - {"distributed_metrics"}, local.keys())
            self.assertEqual(result["fields"].keys(), expected.keys())
            for name, finite in expected.items():
                actual, reference = result["fields"][name], local["fields"][name]
                self.assertEqual(actual.keys(), reference.keys())
                for key in reference:
                    if key not in ("serialized_bytes", "seed", "quantiles", "mean", "std", "m2"):
                        self.assertEqual(actual[key], reference[key], key)
                for key in ("mean", "std", "m2"):
                    self.assertAlmostEqual(actual[key], reference[key], delta=1e-9)
                for q in RANKS:
                    self.assertLessEqual(tie_aware_rank_error(np.sort(finite), q, actual["quantiles"][str(q)]), 0.005)
            headers = []
            for folder, summary in zip(paths, [local, result]):
                self.assertEqual(json.loads((folder / "streaming_quantiles_summary.json").read_text()), summary)
                with (folder / "streaming_quantiles_summary.csv").open() as stream:
                    headers.append(next(csv.reader(stream)))
            self.assertEqual(headers[0], headers[1])
            self.assertEqual(headers[1][-3:], ["p50", "p95", "p99"])

    def _analyzer(self, tmp, summary_only=False):
        from data_juicer.core import RayAnalyzer
        from data_juicer.core.data.ray_dataset import RayDataset

        cfg = build_base_parser().get_defaults()
        self.assertFalse(cfg.summary_only)
        cfg.executor_type = "ray"
        cfg.work_dir = tmp
        cfg.export_path = str(Path(tmp) / "out.parquet")
        cfg.process = [{"text_length_filter": {"min_len": 1, "max_len": 10000}}]
        if summary_only:
            cfg.summary_only = True
            cfg.streaming_quantile_backend = "builtin"
            cfg.streaming_quantile_k = 100
            cfg.streaming_quantile_chunk_size = 2
            cfg.streaming_quantile_seed = 7
            cfg.streaming_quantile_fields = [f"stats.{StatsKeys.text_len}"]
            cfg.streaming_quantile_fan_in = 2
        ds = RayDataset(self.ray.data.from_arrow(pa.table({"text": ["a", "abc", "abcde", "abcdefg"]})), cfg=cfg)
        return RayAnalyzer(cfg), ds

    @TEST_TAG("ray")
    def test_ray_analyzer_summary_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyzer, dataset = self._analyzer(tmp, summary_only=True)
            with patch.object(analyzer, "_compute_overall", side_effect=AssertionError("legacy path reached")):
                self.assertIsNotNone(analyzer.run(dataset))
                result = analyzer.streaming_quantile_result
                self.assertIs(result, analyzer.overall_result)
                self.assertEqual((result["k"], result["chunk_size"], result["seed"]), (100, 2, 7))
                self.assertEqual(result["distributed_metrics"]["fan_in"], 2)
                self._check(result["fields"][StatsKeys.text_len], 4, [1, 3, 5, 7])
                folder = Path(analyzer.analysis_path)
                self.assertEqual(json.loads((folder / "streaming_quantiles_summary.json").read_text()), result)
                self.assertTrue((folder / "streaming_quantiles_summary.csv").exists())
                self.assertFalse((folder / "overall.csv").exists())
                analyzer.analysis_path = str(Path(tmp) / "skip")
                analyzer.cfg.percentiles = [0.75]
                self.assertIsNone(analyzer.run(dataset, skip_export=True, skip_return=True))
                self.assertEqual(analyzer.overall_result["percentiles"], [0.75])
                self.assertFalse(Path(analyzer.analysis_path).exists())

    @TEST_TAG("ray")
    def test_ray_analyzer_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            analyzer, dataset = self._analyzer(tmp)
            analyzer.run(dataset)
            self.assertIsNone(analyzer.streaming_quantile_result)
            self.assertIsInstance(analyzer.overall_result, pd.DataFrame)
            self.assertEqual(analyzer.overall_result.loc["mean", StatsKeys.text_len], 4)
            folder = Path(analyzer.analysis_path)
            for filename in ("overall.csv", "overall.md"):
                self.assertTrue((folder / filename).is_file())
            self.assertFalse((folder / "streaming_quantiles_summary.json").exists())


if __name__ == "__main__":
    unittest.main()
