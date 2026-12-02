import importlib.util
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.contamination_provenance import contamination_provenance_key


def load_postprocess_tool(name):
    script = Path(__file__).resolve().parents[2] / "tools" / "postprocess" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ContaminationReviewTest(unittest.TestCase):
    def setUp(self):
        self.review = load_postprocess_tool("contamination_review")
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "review.parquet"

    def write_shard(self, name, items, row_group_size=2, provenance=None, **writer_options):
        path = self.root / name
        signature = {contamination_provenance_key(StatsKeys.contamination_ratio): provenance} if provenance else {}
        table = pa.Table.from_pylist(
            [
                {
                    "id": row_id,
                    "text": f"document {row_id}",
                    Fields.stats: {
                        StatsKeys.contamination_ratio: ratio,
                        StatsKeys.contamination_ngram_count: count,
                        **signature,
                    },
                }
                for row_id, ratio, count in items
            ]
        )
        pq.write_table(table, path, row_group_size=row_group_size, **writer_options)
        return path

    def write_json_shard(self, name, rows):
        path = self.root / name
        values = [row[Fields.stats] for row in rows]
        data = [value if isinstance(value, str) else json.dumps(value, ensure_ascii=False) for value in values]
        payload = pa.Table.from_pylist(
            [{key: value for key, value in row.items() if key != Fields.stats} for row in rows]
        )
        column = pa.ExtensionArray.from_storage(pa.json_(), pa.array(data, type=pa.string()))
        pq.write_table(payload.append_column(Fields.stats, column), path, row_group_size=2)
        return path

    def test_json_manifest_review_reuses_ranking_and_preserves_selected_payload(self):
        ratio_key, count_key, breakdown_key = "audit.ratio", "audit.count", "audit.breakdown"
        provenance = contamination_provenance_key(ratio_key)

        def row(row_id, ratio, count, suite_ratio, language, source):
            return {
                "id": row_id,
                "language": language,
                "source": source,
                Fields.stats: {
                    ratio_key: ratio,
                    count_key: count,
                    provenance: "a" * 64,
                    "audit": {"ratio": 0.2},
                    breakdown_key: {"suites": {"held.out": {"ratio": suite_ratio, "ngram_count": 20}}},
                    "prior_operator": {"note": "保留", "domains": ["web", "math"]},
                },
            }

        first = self.write_json_shard(
            "json-first.parquet",
            [
                row("boundary", 0.3, 999, 0.3, "blue", "first"),
                row("global", 0.94, 200, 0.2, "main", "first"),
                row("duplicate", 0.95, 9, 0.05, "main", "first"),
                row("blue", 0.6, 6, 0.4, "blue", "first"),
            ],
        )
        second = self.write_json_shard(
            "json-second.parquet",
            [
                row("duplicate", 0.96, 8, 0.1, "main", "second"),
                row("global-tie", 0.94, 200, 0.2, "main", "second"),
                row("suite", 0.73, 11, 0.72, "main", "second"),
                row("blue", 0.63, 8, 0.12, "blue", "second"),
            ],
        )
        manifest = self.root / "run.json"
        self.review.write_shard_manifest([first, second], manifest)
        options = {
            "budget": 4,
            "threshold": 0.3,
            "ratio_key": ratio_key,
            "count_key": count_key,
            "batch_size": 1,
            "suite_breakdown_key": breakdown_key,
            "suite_reservations": {"held.out": 1},
            "group_key": "language",
            "group_reservations": {"blue": 1},
            "unique_id_key": "id",
            "require_score_provenance": True,
            "payload_columns": ["id", "source"],
        }
        self.assertEqual(self.review.build_review_queue(None, self.output, shard_manifest=manifest, **options), 4)
        result = pq.read_table(self.output)
        src_first, src_second = (pq.read_table(path)[Fields.stats].to_pylist() for path in (first, second))
        self.assertEqual(result.column_names, ["id", "source", Fields.stats])
        self.assertEqual(result["id"].to_pylist(), ["duplicate", "global", "suite", "blue"])
        self.assertEqual(result["source"].to_pylist(), ["second", "first", "second", "second"])
        self.assertEqual(result[Fields.stats].type, pa.json_())
        self.assertEqual(result[Fields.stats].to_pylist(), [src_second[0], src_first[1], src_second[2], src_second[3]])

    def test_json_ranking_uses_persisted_numbers_at_the_threshold(self):
        key = StatsKeys.contamination_ratio
        higher = math.nextafter(0.3, 1.0)
        shard = self.write_json_shard(
            "threshold.parquet",
            [{"id": index, Fields.stats: {key: ratio}} for index, ratio in enumerate([0.3, higher, math.nan])],
        )
        self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3, batch_size=1)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [1, 2])
        self.assertEqual(result[Fields.stats].to_pylist(), pq.read_table(shard)[Fields.stats].to_pylist()[1:])

    def test_json_ranking_matches_dataset_reader_for_global_and_reserved_scores(self):
        from datasets import Json

        ratio, count = StatsKeys.contamination_ratio, StatsKeys.contamination_ngram_count
        signature = contamination_provenance_key(ratio)
        threshold = 0.3
        above = math.nextafter(threshold, 1.0)
        below = math.nextafter(threshold, 0.0)
        scores = [
            (0.99, 0.0, 9),
            (0.95, 0.0, 8),
            (0.52, threshold, 7),
            (0.41, above, 1),
            (threshold, 0.0, 7),
            (above, 0.0, 1),
            (below, 0.0, 9),
        ]
        rows = [
            {
                "id": i,
                Fields.stats: {
                    ratio: value,
                    count: hits,
                    signature: "a" * 64,
                    "contamination_breakdown": {"suites": {"math": {"ratio": suite, "ngram_count": hits}}},
                    "previous_operator": {"text": "保留"},
                },
            }
            for i, (value, suite, hits) in enumerate(scores)
        ]
        shard = self.write_json_shard("scored.parquet", rows)
        raw = pq.read_table(shard)[Fields.stats].to_pylist()
        reader = Json()
        decoded = [reader.decode_example(value) for value in raw]
        ranked = sorted(
            (i for i, stats in enumerate(decoded) if not stats[ratio] <= threshold),
            key=lambda i: (decoded[i][ratio], decoded[i][count], -i),
            reverse=True,
        )
        suite = [stats["contamination_breakdown"]["suites"]["math"] for stats in decoded]
        reserved = max(
            (i for i in ranked if suite[i]["ratio"] > threshold),
            key=lambda i: (suite[i]["ratio"], suite[i]["ngram_count"], -i),
        )
        for budget, reservations, expected in [
            (319, {}, ranked),
            (2, {"math": 1}, [i for i in ranked if i in (ranked[0], reserved)]),
        ]:
            with self.subTest(budget=budget):
                self.review.build_review_queue(
                    [shard],
                    self.output,
                    budget=budget,
                    threshold=threshold,
                    batch_size=1,
                    suite_reservations=reservations,
                    require_score_provenance=True,
                    json_score_decoder="datasets",
                )
                result = pq.read_table(self.output)
                self.assertEqual(result["id"].to_pylist(), expected)
                self.assertEqual(result[Fields.stats].type, pa.json_())
                self.assertEqual(result[Fields.stats].to_pylist(), [raw[i] for i in expected])

    def test_dataset_json_ranking_rejects_inexact_integer_and_unsigned_rows_atomically(self):
        ratio = StatsKeys.contamination_ratio
        signed = {ratio: 0.9, contamination_provenance_key(ratio): "a" * 64}
        for invalid, message in [
            ({**signed, ratio: 2**53 + 1}, "cannot be ranked exactly"),
            ({**signed, ratio: None}, "expected a numeric contamination field"),
            ({ratio: 0.0}, "missing score provenance"),
        ]:
            with self.subTest(stats=invalid):
                shard = self.write_json_shard(
                    "bad.parquet", [{"id": 0, Fields.stats: signed}, {"id": 1, Fields.stats: invalid}]
                )
                self.output.write_bytes(b"previous queue")
                with self.assertRaisesRegex(ValueError, message):
                    self.review.build_review_queue(
                        [shard],
                        self.output,
                        budget=1,
                        threshold=0.3,
                        batch_size=1,
                        require_score_provenance=True,
                        json_score_decoder="datasets",
                    )
                self.assertEqual(self.output.read_bytes(), b"previous queue")

    def test_json_review_rejects_invalid_and_partially_signed_scores_atomically(self):
        key = StatsKeys.contamination_ratio
        provenance = contamination_provenance_key(key)
        signed = {key: 0.9, provenance: "a" * 64}
        unsigned = {key: 0.1}
        cases = [
            ([signed, {key: 0.1, provenance: "b" * 64}], False, "score provenance differs"),
            ([signed, unsigned], False, "missing score provenance"),
            ([unsigned, signed], False, "missing score provenance"),
            ([unsigned], True, "missing score provenance"),
            ([signed, {key: 0.1, provenance: None}], False, "expected a string score provenance"),
            ([signed, {key: 0.1, provenance: "short"}], False, "score provenance differs"),
            ([{key: 0.1, provenance: "short"}], False, "invalid score provenance"),
            ([signed, {key: False}], False, "expected a numeric contamination field"),
            ([signed, {key: 0.1, StatsKeys.contamination_ngram_count: "10"}], False, "expected an integer"),
            ([signed, "{bad JSON"], False, "invalid JSON contamination scores"),
        ]
        for index, (scores, required, message) in enumerate(cases):
            with self.subTest(scores=scores):
                shards = [
                    self.write_json_shard(f"invalid-{index}-{row}.parquet", [{"id": row, Fields.stats: value}])
                    for row, value in enumerate(scores)
                ]
                self.output.write_bytes(b"previous queue")
                with self.assertRaisesRegex(ValueError, message):
                    self.review.build_review_queue(
                        shards, self.output, budget=1, threshold=0.3, batch_size=1, require_score_provenance=required
                    )
                self.assertEqual(self.output.read_bytes(), b"previous queue")

    def test_payload_union_keeps_one_score_storage_type(self):
        scores = {StatsKeys.contamination_ratio: 0.9, StatsKeys.contamination_ngram_count: 9}
        first = self.write_json_shard("json-a.parquet", [{"id": 1, "topic": "math", Fields.stats: scores}])
        second = self.write_json_shard("json-b.parquet", [{"id": 2, "language": "en", Fields.stats: scores}])
        typed = self.write_shard("typed.parquet", [(3, 1.0, 15)])
        options = dict(budget=4, threshold=0.3, union_payload_columns=True)
        self.review.build_review_queue([first, second], self.output, **options)
        result = pq.read_table(self.output)
        self.assertEqual(result[Fields.stats].type, pa.json_())
        self.assertEqual(result["topic"].to_pylist(), ["math", None])
        self.assertEqual(result["language"].to_pylist(), [None, "en"])
        previous = self.output.read_bytes()
        for shards in ([first, typed], [typed, first]):
            with self.assertRaisesRegex(ValueError, "same score storage type"):
                self.review.build_review_queue(shards, self.output, **options)
            self.assertEqual(self.output.read_bytes(), previous)

    def test_rank_across_shards_and_keep_full_precision(self):
        shard_a = self.write_shard(
            "a.parquet",
            [(0, 0.3, 999), (1, 1.0, 10), (2, 0.9, 1000), (3, math.nextafter(0.9, 1), 1), (4, math.nan, 1000)],
        )
        shard_b = self.write_shard("b.parquet", [(5, 1.0, 10), (6, 1.0, 11), (7, 0.8, None), (8, 0.1, 0)])
        for budget, expected in [(6, [6, 1, 5, 3, 2, 7]), (10, [6, 1, 5, 3, 2, 7, 4])]:
            with self.subTest(budget=budget):
                count = self.review.build_review_queue(
                    [shard_a, shard_b], self.output, budget=budget, threshold=0.3, batch_size=1
                )
                self.assertEqual(count, len(expected))
                rows = pq.read_table(self.output).to_pylist()
                self.assertEqual([row["id"] for row in rows], expected)
                self.assertEqual([row["text"] for row in rows], [f"document {row_id}" for row_id in expected])
                self.assertEqual(rows[3][Fields.stats][StatsKeys.contamination_ratio], math.nextafter(0.9, 1))

    def test_writes_empty_parquet_with_the_input_schema(self):
        shard = self.write_shard("a.parquet", [(1, 0.0, 0), (2, 0.3, 20)])
        size = self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertEqual(size, 0)
        self.assertEqual(pq.read_table(self.output).schema, pq.read_schema(shard))

    def test_projects_score_leaves_and_preserves_other_selected_stats(self):
        shard = self.root / "wide.parquet"
        row = {
            "id": 7,
            Fields.stats: {
                StatsKeys.contamination_ratio: 0.7,
                StatsKeys.contamination_ngram_count: 17,
                "quality_metrics": [0.125, 0.25, 0.5],
            },
        }
        pq.write_table(pa.Table.from_pylist([row]), shard)
        original = pq.ParquetFile.iter_batches

        def inspect_projection(source, *args, **kwargs):
            for batch in original(source, *args, **kwargs):
                if kwargs.get("columns"):
                    fields = batch.column(Fields.stats).type
                    self.assertEqual(
                        [field.name for field in fields],
                        [StatsKeys.contamination_ratio, StatsKeys.contamination_ngram_count],
                    )
                yield batch

        with patch.object(pq.ParquetFile, "iter_batches", new=inspect_projection):
            self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3)
        self.assertEqual(pq.read_table(self.output).to_pylist(), [row])

    def test_literal_dotted_score_key_is_distinct_from_nested_score(self):
        shard = self.root / "dotted.parquet"
        rows = [
            {"id": 0, Fields.stats: {"audit.ratio": 0.1, "audit": {"ratio": 0.9}}},
            {"id": 1, Fields.stats: {"audit.ratio": 0.9, "audit": {"ratio": 0.1}}},
        ]
        pq.write_table(pa.Table.from_pylist(rows), shard)
        self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3, ratio_key="audit.ratio")
        self.assertEqual(pq.read_table(self.output).to_pylist(), rows[1:])

    def test_review_ranks_compact_scores_without_rounding_the_threshold_or_changing_the_payload(self):
        ratio, count = StatsKeys.contamination_ratio, StatsKeys.contamination_ngram_count
        values = []
        for score, local in [(1.0, 0.0), (0.875, 0.0), (0.75, 0.0), (0.5, 0.5), (0.25, 0.25)]:
            suites = {"math": {"ratio": local, "ngram_count": 1}}
            values.append({ratio: score, count: 1, "contamination_breakdown": {"suites": suites}})
        shard = self.root / "compact.parquet"
        for dtype in (pa.float16(), pa.float32()):
            suite = pa.struct([("ratio", dtype), ("ngram_count", pa.int32())])
            breakdown = pa.struct([("suites", pa.struct([("math", suite)]))])
            stats = pa.struct([(ratio, dtype), (count, pa.int32()), ("contamination_breakdown", breakdown)])
            table = pa.table({"id": range(len(values)), Fields.stats: pa.array(values, type=stats)})
            pq.write_table(table, shard, row_group_size=3)
            for threshold, expected in ((math.nextafter(0.5, 0.0), [0, 1, 3]), (0.5, [0, 1, 2])):
                with self.subTest(dtype=dtype, threshold=threshold):
                    self.review.build_review_queue(
                        [shard], self.output, budget=3, threshold=threshold, suite_reservations={"math": 1}
                    )
                    self.assertTrue(pq.read_table(self.output).equals(table.take(expected)))

    def test_review_payload_projection_only_reads_requested_columns(self):
        provenance = "a" * 64
        shard = self.write_shard("input.parquet", [(1, 0.7, 7), (2, 0.8, 8)], provenance=provenance)
        table = (
            pq.read_table(shard)
            .append_column("embedding", pa.array([[0.125], [0.25]]))
            .replace_schema_metadata({b"shared": b"keep", b"pandas": b"full layout"})
        )
        pq.write_table(table, shard)
        options = dict(budget=2, threshold=0.3, require_score_provenance=True, unique_id_key="id")
        self.review.build_review_queue([shard], self.output, **options)
        expected = pq.read_table(self.output).select(["text", Fields.stats])
        original = pq.ParquetFile.iter_batches
        read_columns = []

        def inspect_projection(source, *args, **kwargs):
            read_columns.append(kwargs["columns"])
            yield from original(source, *args, **kwargs)

        with patch.object(pq.ParquetFile, "iter_batches", new=inspect_projection):
            self.review.build_review_queue([shard], self.output, payload_columns=["text"], **options)
        self.assertEqual(read_columns[-1], ["text", Fields.stats])
        self.assertTrue(all(columns is not None and "embedding" not in columns for columns in read_columns))
        result = pq.read_table(self.output)
        self.assertEqual(result.schema.metadata, {b"shared": b"keep"})
        self.assertTrue(result.equals(expected))

        previous = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "unknown review payload columns: typo"):
            self.review.build_review_queue([shard], self.output, payload_columns=["typo"], **options)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_review_payload_projection_preserves_literal_dotted_names(self):
        shard = self.write_shard("input.parquet", [(1, 0.7, 7), (2, 0.8, 8)])
        table = pq.read_table(shard)
        table = table.append_column("source", pa.array([{"name": "nested-a"}, {"name": "nested-b"}]))
        table = table.append_column("source.name", pa.array(["literal-a", "literal-b"]))
        pq.write_table(table, shard)
        self.review.build_review_queue([shard], self.output, budget=2, threshold=0.3, payload_columns=["source.name"])
        queue = pq.read_table(self.output)
        self.assertEqual(queue.schema.names, [Fields.stats, "source.name"])
        self.assertEqual(queue["source.name"].to_pylist(), ["literal-b", "literal-a"])

    def test_batch_shortlist_preserves_ties_at_the_budget_cutoff(self):
        high_count = 2**53 + 1
        shard_a = self.write_shard(
            "a.parquet",
            [
                (0, math.nan, high_count + 3),
                (1, 1.0, high_count - 1),
                (2, 1.0, high_count),
                (3, 1.0, high_count),
                (4, 1.0, high_count),
                (5, 1.0, None),
            ],
            row_group_size=6,
        )
        shard_b = self.write_shard("b.parquet", [(6, 1.0, high_count + 1), (7, 1.0, high_count)])
        self.review.build_review_queue([shard_a, shard_b], self.output, budget=3, threshold=0.3, batch_size=6)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [6, 2, 3])

    def test_filled_cutoff_prunes_later_ties_and_keeps_unsigned_count_improvements(self):
        high = 2**63
        stats = pa.struct(
            [
                (StatsKeys.contamination_ratio, pa.float32()),
                (StatsKeys.contamination_ngram_count, pa.uint64()),
            ]
        )
        schema = pa.schema([("id", pa.string()), ("payload", pa.string()), (Fields.stats, stats)])

        def write(name, rows):
            path = self.root / name
            table = pa.Table.from_pylist(
                [
                    {
                        "id": identity,
                        "payload": payload,
                        Fields.stats: {
                            StatsKeys.contamination_ratio: ratio,
                            StatsKeys.contamination_ngram_count: count,
                        },
                    }
                    for identity, payload, ratio, count in rows
                ],
                schema=schema,
            )
            pq.write_table(table, path)
            return path

        before = write("before.parquet", [("top", "old", 1.0, high + 20), ("early", "tie", 0.9, high + 1)])
        after = write(
            "after.parquet",
            [
                ("tied", "later-tie", 0.9, high + 1),
                ("winner", "higher-count", 0.9, high + 2),
                ("top", "new", 1.0, high + 21),
            ],
        )
        original = self.review._shortlist_batch
        pruned = []

        def track_cutoff(rejected, scores, counts, budget, identities=None, *, cutoff=None):
            rows, ranks, hits = original(rejected, scores, counts, budget, identities, cutoff=cutoff)
            if cutoff is not None:
                pruned.append((len(rejected), rows.to_pylist()))
            return rows, ranks, hits

        for unique_id_key, expected in ((None, ["new", "old"]), ("id", ["new", "higher-count"])):
            with (
                self.subTest(unique_id_key=unique_id_key),
                patch.object(self.review, "_shortlist_batch", new=track_cutoff),
            ):
                self.review.build_review_queue(
                    [before, after], self.output, budget=2, threshold=0.3, unique_id_key=unique_id_key
                )
                self.assertEqual(pq.read_table(self.output)["payload"].to_pylist(), expected)
        self.assertEqual([num_rows for num_rows, _ in pruned], [3, 3])
        self.assertTrue(all(set(rows) == {1, 2} for _, rows in pruned))

    def test_cutoff_preserves_nan_ties_at_negative_infinity(self):
        rows, scores, counts = self.review._shortlist_batch(
            pa.array([0, 1, 2, 3]),
            pa.array([math.nan, -math.inf, math.nan, 0.9]),
            pa.array([3, 3, 4, 0], type=pa.uint64()),
            budget=4,
            cutoff=(-math.inf, 3),
        )
        self.assertEqual(rows.to_pylist(), [2, 3])
        self.assertTrue(math.isnan(scores[0].as_py()))
        self.assertEqual(counts.to_pylist(), [4, 0])

    def test_bounded_id_shortlist_backfills_past_duplicates(self):
        # The first three physical rows all share an ID. At equal score and
        # count, retain its earliest row while backfilling two distinct IDs.
        shard = self.write_shard(
            "sparse-retries.parquet",
            [(0, 1.0, 8), (0, 1.0, 9), (0, 1.0, 9), (1, 1.0, 8), (2, 0.9, 12), (3, 0.9, 12)]
            + [(i, 0.5, 5) for i in range(4, 50)],
            row_group_size=52,
        )
        table = pq.read_table(shard)
        pq.write_table(table.append_column("position", pa.array(range(len(table)))), shard)
        select = self.review.pc.select_k_unstable
        with patch.object(self.review.pc, "select_k_unstable", wraps=select) as partial_sort:
            self.review.build_review_queue([shard], self.output, budget=3, threshold=0.3, unique_id_key="id")

        self.assertEqual(partial_sort.call_args.kwargs["k"], 5)
        queue = pq.read_table(self.output)
        self.assertEqual(queue["id"].to_pylist(), [0, 1, 2])
        self.assertEqual(queue["position"].to_pylist(), [1, 3, 4])

    def test_rejects_duplicate_inputs_and_output_alias(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10)])
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.review.build_review_queue([shard, shard], self.output, budget=319, threshold=0.3)
        with self.assertRaisesRegex(ValueError, "distinct"):
            self.review.build_review_queue([shard], shard, budget=319, threshold=0.3)

    def test_incomplete_scores_leave_the_existing_queue_intact(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10), (2, None, 5)])
        self.output.write_bytes(b"existing output")
        with self.assertRaisesRegex(ValueError, "missing contamination ratio"):
            self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertEqual(self.output.read_bytes(), b"existing output")

    def test_validates_provenance_across_encodings_and_below_threshold(self):
        first = self.write_shard(
            "a.parquet", [(1, 0.8, 15)], provenance="a" * 64, use_dictionary=False, compression="NONE"
        )
        equivalent = self.write_shard("b.parquet", [(2, 0.7, 10)], provenance="a" * 64)
        other_reference = self.write_shard("c.parquet", [(3, 0.1, 0)], provenance="b" * 64)
        rows = self.review.build_review_queue(
            [first, equivalent], self.output, budget=319, threshold=0.3, require_score_provenance=True
        )
        self.assertEqual(rows, 2)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [1, 2])
        valid_queue = self.output.read_bytes()
        with self.assertRaisesRegex(ValueError, "score provenance differs"):
            self.review.build_review_queue([first, other_reference], self.output, budget=319, threshold=0.3)
        self.assertEqual(self.output.read_bytes(), valid_queue)

    def test_explicit_provenance_requirement_rejects_legacy_shards(self):
        shard = self.write_shard("a.parquet", [(1, 0.8, 15)])
        with self.assertRaisesRegex(ValueError, "missing score provenance field"):
            self.review.build_review_queue(
                [shard], self.output, budget=319, threshold=0.3, require_score_provenance=True
            )
        self.assertFalse(self.output.exists())

    def test_reserved_suites_share_rows_and_release_unused_slots(self):
        provenance = contamination_provenance_key(StatsKeys.contamination_ratio)
        fixtures = [
            (0, 1.0, 1.0, 100),
            (1, 0.2, 1.0, 92),
            (2, 0.1, 0.98, 98),
            (3, 0.2, 0.97, 97),
            (4, 0.7, 0.1, 7),
            (5, 0.2, 0.1, 2),
        ]
        rows = [
            {
                "id": row_id,
                "text": str(row_id),
                Fields.stats: {
                    StatsKeys.contamination_ratio: max(math_score, language_score),
                    StatsKeys.contamination_ngram_count: count,
                    provenance: "a" * 64,
                    "custom.breakdown": {
                        "suites": {
                            "math.dev": {"ratio": math_score, "ngram_count": count},
                            "language": {"ratio": language_score, "ngram_count": count},
                        }
                    },
                },
            }
            for row_id, math_score, language_score, count in fixtures
        ]
        paths = [self.root / "first.parquet", self.root / "second.parquet"]
        for i, path in enumerate(paths):
            pq.write_table(pa.Table.from_pylist(rows[i::2]), path, row_group_size=2)
        options = dict(budget=4, threshold=0.3, require_score_provenance=True, suite_breakdown_key="custom.breakdown")
        self.review.build_review_queue(paths, self.output, **options)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [0, 1, 2, 3])

        for reservations in ({"math.dev": 2, "language": 2}, {"math.dev": 3}):
            with self.subTest(reservations=reservations):
                self.review.build_review_queue(paths, self.output, **options, suite_reservations=reservations)
                self.assertEqual(pq.read_table(self.output).to_pylist(), [rows[i] for i in (0, 1, 2, 4)])

        repeated = [self.root / f"duplicate-{i}.parquet" for i in range(len(paths))]
        for original, replica in zip(paths, repeated, strict=True):
            replica.write_bytes(original.read_bytes())
        self.review.build_review_queue(
            paths + repeated,
            self.output,
            **options,
            suite_reservations={"math.dev": 2, "language": 2},
            unique_id_key="id",
        )
        self.assertEqual(pq.read_table(self.output).to_pylist(), [rows[i] for i in (0, 1, 2, 4)])

        prior = self.output.read_bytes()
        for reservations, error in (({"math.dev": 5}, "review budget"), ({"unknown": 1}, "unknown scored suite")):
            with self.subTest(reservations=reservations), self.assertRaisesRegex(ValueError, error):
                self.review.build_review_queue(paths, self.output, **options, suite_reservations=reservations)
        self.assertEqual(self.output.read_bytes(), prior)

    def test_explains_winning_occurrences_across_retried_shards(self):
        def row(identity, ratio, suite_ratio, domain):
            return {
                "id": identity,
                "domain": domain,
                Fields.stats: {
                    StatsKeys.contamination_ratio: ratio,
                    StatsKeys.contamination_ngram_count: 10,
                    "contamination_breakdown": {"suites": {"math": {"ratio": suite_ratio, "ngram_count": 10}}},
                },
            }

        first, retry = self.root / "first.parquet", self.root / "retry.parquet"
        records = [
            row("Y", 0.98, 0.1, "other"),
            row("Z", 0.94, 0.1, "other"),
            row("low", 0.1, 0.1, "other"),
            row("X", 0.91, 0.9, "other"),
        ]
        pq.write_table(pa.Table.from_pylist(records), first, row_group_size=2)
        pq.write_table(pa.Table.from_pylist([records[2], row("X", 0.99, 0.1, "math")]), retry)
        options = dict(
            budget=3,
            threshold=0.3,
            batch_size=1,
            suite_reservations={"math": 1},
            group_key="domain",
            group_reservations={"math": 1},
            payload_columns=["id"],
        )
        suite = {"kind": "suite", "name": "math", "shard": 0, "row_group": 1, "row": 1}
        group = {"kind": "group", "name": "math", "shard": 1, "row_group": 0, "row": 1}
        global_y = {"kind": "global", "name": None, "shard": 0, "row_group": 0, "row": 0}
        global_z = {**global_y, "row": 1}
        for id_key, ids, reasons in (
            ("id", ["X", "Y", "Z"], [[suite, group], [global_y], [global_z]]),
            (None, ["X", "Y", "X"], [[group], [global_y], [suite]]),
        ):
            with self.subTest(id_key=id_key):
                self.review.build_review_queue([first, retry], self.output, unique_id_key=id_key, **options)
                plain = pq.read_table(self.output)
                self.review.build_review_queue(
                    [first, retry], self.output, unique_id_key=id_key, explain_selection=True, **options
                )
                explained = pq.read_table(self.output)
                self.assertEqual(explained["id"].to_pylist(), ids)
                self.assertEqual(explained["selection_reasons"].to_pylist(), reasons)
                self.assertTrue(explained.drop_columns(["selection_reasons"]).equals(plain, check_metadata=True))

    def test_explanation_schema_for_empty_queue_and_payload_collision(self):
        path = self.write_shard("scores.parquet", [(1, 0.5, 3)])
        options = dict(budget=1, threshold=1, explain_selection=True)
        self.assertEqual(self.review.build_review_queue([path], self.output, **options), 0)
        empty = pq.read_table(self.output)
        self.assertEqual(empty["selection_reasons"].type, self.review._REASONS_TYPE)
        previous = self.output.read_bytes()
        pq.write_table(pq.read_table(path).append_column("selection_reasons", pa.array(["source tag"])), path)
        with self.assertRaisesRegex(ValueError, "already contains 'selection_reasons'"):
            self.review.build_review_queue([path], self.output, payload_columns=["id"], **options)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_unique_review_ranks_distinct_ids_before_batch_cutoff(self):
        first = self.write_shard(
            "first.parquet",
            [(1, 0.99, 99)] * 7 + [(2, 0.88, 8), (3, 0.8, 12)],
            row_group_size=10,
            provenance="a" * 64,
        )
        second = self.write_shard(
            "second.parquet",
            [(2, 0.98, 32), (1, 1.0, 500), (4, 0.95, 12)],
            row_group_size=10,
            provenance="a" * 64,
        )
        # A later occurrence may have a better rank for the same review identity.
        for batch_size in (1, 3, 32):
            self.review.build_review_queue(
                [first, second],
                self.output,
                budget=2,
                threshold=0.3,
                batch_size=batch_size,
                require_score_provenance=True,
                unique_id_key="id",
            )
            queue = pq.read_table(self.output)
            self.assertEqual(queue["id"].to_pylist(), [1, 2])
            self.assertEqual(
                [row[StatsKeys.contamination_ngram_count] for row in queue[Fields.stats].to_pylist()], [500, 32]
            )

    def test_unique_review_rejects_missing_identity_without_replacing_queue(self):
        path = self.write_shard("scored.parquet", [(1, 0.8, 8), (None, 0.1, 0)], provenance="a" * 64)
        self.output.write_bytes(b"previous review")
        with self.assertRaisesRegex(ValueError, "missing record ID"):
            self.review.build_review_queue([path], self.output, budget=2, threshold=0.3, unique_id_key="id")
        self.assertEqual(self.output.read_bytes(), b"previous review")

    def test_unique_shortlist_bounds_stale_priorities(self):
        shortlist = self.review._UniqueShortlist(2)
        for step in range(100):
            item = self.review.Candidate(1.0, step, 0, 0, step, "retry")
            shortlist.add(item.priority(), item)
        item = self.review.Candidate(0.8, 80, 0, 0, 100, "second")
        shortlist.add(item.priority(), item)
        self.assertEqual(set(shortlist.entries), {"retry", "second"})
        self.assertLessEqual(len(shortlist.heap), 4)

    def test_payload_union_preserves_selected_rows_and_drops_stale_layout_metadata(self):
        first = self.write_shard("first.parquet", [(1, 0.8, 8)], provenance="a" * 64)
        second = self.write_shard("second.parquet", [(2, 0.9, 9)], provenance="a" * 64)
        metadata = {b"shared": b"keep", b"huggingface": b"unexpanded layout"}
        left = (
            pq.read_table(first)
            .append_column("source", pa.array(["reference"]))
            .append_column("audit", pa.nulls(1))
            .replace_schema_metadata(metadata)
        )
        # A column with the same dotted name as a projected score path must be unambiguous.
        dotted = f"{Fields.stats}.{StatsKeys.contamination_ratio}"
        right = (
            pq.read_table(second)
            .select([Fields.stats, "id", "text"])
            .append_column("audit", pa.array([["tested"]]))
            .append_column(dotted, pa.array([123]))
            .replace_schema_metadata(metadata)
        )
        pq.write_table(left, first)
        pq.write_table(right, second)

        opts = dict(budget=2, threshold=0.3, require_score_provenance=True)
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.review.build_review_queue([first, second], self.output, **opts)
        self.assertFalse(self.output.exists())

        self.review.build_review_queue([first, second], self.output, union_payload_columns=True, **opts)
        queue = pq.read_table(self.output)
        self.assertEqual(queue.schema.names, list(left.schema.names) + [dotted])
        self.assertEqual(queue.schema.metadata, {b"shared": b"keep"})
        self.assertEqual(queue["id"].to_pylist(), [2, 1])
        self.assertEqual(queue["source"].to_pylist(), [None, "reference"])
        self.assertTrue(queue.schema.field("audit").type.equals(right.schema.field("audit").type))
        self.assertEqual(queue["audit"].to_pylist(), [["tested"], None])
        self.assertEqual(queue[dotted].to_pylist(), [123, None])
        self.assertEqual(
            queue[Fields.stats].to_pylist(), right[Fields.stats].to_pylist() + left[Fields.stats].to_pylist()
        )

    def test_manifest_union_aligns_reordered_suite_scores_by_name(self):
        ratio = StatsKeys.contamination_ratio
        count = StatsKeys.contamination_ngram_count
        provenance = contamination_provenance_key(ratio)
        suite = pa.struct([pa.field("ratio", pa.float64()), pa.field("ngram_count", pa.int64())])
        breakdown = pa.struct([pa.field("suites", pa.struct([pa.field("math", suite)]))])
        detail = pa.struct(
            [pa.field("note", pa.string(), metadata={b"source": b"audit"}), pa.field("value", pa.int64())]
        )
        fields = [
            pa.field(ratio, pa.float64()),
            pa.field(count, pa.int64()),
            pa.field(provenance, pa.string()),
            pa.field("contamination_breakdown", breakdown),
            pa.field("detail", detail),
        ]
        reordered_breakdown = pa.struct(
            [pa.field("suites", pa.struct([pa.field("math", pa.struct(list(reversed(list(suite)))))]))]
        )
        reordered = [
            pa.field("detail", pa.struct(list(reversed(list(detail))))),
            pa.field("contamination_breakdown", reordered_breakdown),
            *reversed(fields[:3]),
        ]

        def row(row_id, overlap, math, extra):
            return {
                "id": row_id,
                Fields.stats: {
                    ratio: overlap,
                    count: 10,
                    provenance: "a" * 64,
                    "contamination_breakdown": {"suites": {"math": {"ratio": math, "ngram_count": 8}}},
                    "detail": extra,
                },
            }

        def table(rows, columns):
            schema = pa.schema([pa.field("id", pa.string()), pa.field(Fields.stats, pa.struct(columns))])
            return pa.Table.from_pylist(rows, schema=schema)

        first = self.root / "canonical.parquet"
        second = self.root / "reordered.parquet"
        highest = row("highest", 0.99, 0.1, None)
        reserved = row("reserved", 0.75, 0.7, {"note": None, "value": None})
        pq.write_table(table([highest, row("displaced", 0.9, 0.2, None)], fields), first)
        pq.write_table(table([row("highest", 0.98, 0.1, None), reserved], reordered), second)
        manifest = self.root / "manifest.json"
        self.review.write_shard_manifest([first, second], manifest)
        options = dict(
            budget=2,
            threshold=0.3,
            suite_reservations={"math": 1},
            unique_id_key="id",
            require_score_provenance=True,
            batch_size=1,
            payload_columns=["id"],
        )
        with self.assertRaisesRegex(ValueError, "schema differs"):
            self.review.build_review_queue(None, self.output, shard_manifest=manifest, **options)
        self.review.build_review_queue(
            None, self.output, shard_manifest=manifest, union_payload_columns=True, **options
        )
        result = pq.read_table(self.output)
        expected = table([highest, reserved], fields)
        self.assertTrue(result.equals(expected, check_metadata=True))
        self.assertEqual(result[Fields.stats].to_pylist(), expected[Fields.stats].to_pylist())

        previous = self.output.read_bytes()
        incompatible_fields = [
            reordered[:-1],
            [*reordered[:-1], pa.field(ratio, pa.float32())],
            [
                reordered[0],
                pa.field("contamination_breakdown", pa.struct([pa.field("suites", pa.struct([("science", suite)]))])),
                *reordered[2:],
            ],
            [
                pa.field("detail", pa.struct([pa.field("value", pa.int64()), pa.field("note", pa.string())])),
                *reordered[1:],
            ],
        ]
        for columns in incompatible_fields:
            with self.subTest(columns=columns):
                pq.write_table(table([reserved], columns), second)
                with self.assertRaisesRegex(ValueError, "different score columns"):
                    self.review.build_review_queue([first, second], self.output, union_payload_columns=True, **options)
                self.assertEqual(self.output.read_bytes(), previous)

    def test_payload_union_rejects_conflicting_types_and_score_versions_atomically(self):
        first = self.write_shard("first.parquet", [(1, 0.8, 8)], provenance="a" * 64)
        second = self.write_shard("second.parquet", [(2, 0.1, 1)], provenance="b" * 64)
        pq.write_table(pq.read_table(first).append_column("label", pa.array(["review"])), first)
        self.output.write_bytes(b"existing queue")
        options = dict(budget=319, threshold=0.3, require_score_provenance=True, union_payload_columns=True)

        incompatible = self.root / "typed-conflict.parquet"
        pq.write_table(pq.read_table(second).append_column("label", pa.array([123])), incompatible)
        with self.assertRaisesRegex(ValueError, "incompatible payload column"):
            self.review.build_review_queue([first, incompatible], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")
        with self.assertRaisesRegex(ValueError, "score provenance differs"):
            self.review.build_review_queue([first, second], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")

        no_scores = self.root / "no-scores.parquet"
        pq.write_table(pq.read_table(second, columns=["id", "text"]), no_scores)
        with self.assertRaisesRegex(ValueError, "different score columns"):
            self.review.build_review_queue([first, no_scores], self.output, **options)
        self.assertEqual(self.output.read_bytes(), b"existing queue")

    def test_cli_combines_suite_reservation_payload_union_and_retry_deduplication(self):
        root = Path(__file__).resolve().parents[2]
        provenance = contamination_provenance_key(StatsKeys.contamination_ratio)

        def write(name, records, payload_key, signature="a" * 64):
            table = pa.Table.from_pylist(
                [
                    {
                        "id": identity,
                        "text": identity,
                        payload_key: name,
                        Fields.stats: {
                            StatsKeys.contamination_ratio: ratio,
                            StatsKeys.contamination_ngram_count: int(100 * ratio),
                            provenance: signature,
                            "contamination_breakdown": {
                                "suites": {"math": {"ratio": math_ratio, "ngram_count": int(100 * math_ratio)}}
                            },
                        },
                    }
                    for identity, ratio, math_ratio in records
                ]
            )
            path = self.root / name
            pq.write_table(table, path, row_group_size=2)
            return path

        left = write(
            "left.parquet",
            [("retry", 0.99, 0.96), ("global", 0.98, 0.2), ("ordinary", 0.85, 0.2)],
            "source_note",
        )
        right = write("right.parquet", [("retry", 0.99, 0.96), ("math", 0.75, 0.75)], "audit_note")
        stale = write("stale.parquet", [("below-threshold", 0.2, 0.2)], "audit_note", signature="b" * 64)
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--budget",
            "3",
            "--threshold",
            "0.3",
            "--output",
            str(self.output),
            "--require-score-provenance",
            "--union-payload-columns",
            "--unique-id-key",
            "id",
            "--reserve-suite",
            "math",
            "2",
            "--batch-size",
            "2",
        ]
        shards = ["--shards", str(left), str(right)]
        completed = subprocess.run(command + shards, cwd=root, capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        queue = pq.read_table(self.output)
        self.assertEqual(queue["id"].to_pylist(), ["retry", "global", "math"])
        self.assertEqual(queue["source_note"].to_pylist(), ["left.parquet", "left.parquet", None])
        self.assertEqual(queue["audit_note"].to_pylist(), [None, None, "right.parquet"])

        selected = command + ["--payload-column", "id", "--payload-column", "audit_note"]
        projected = subprocess.run(selected + shards, cwd=root, capture_output=True, text=True)
        self.assertEqual(projected.returncode, 0, projected.stderr)
        self.assertTrue(pq.read_table(self.output).equals(queue.select(["id", Fields.stats, "audit_note"])))

        previous = self.output.read_bytes()
        rejected = subprocess.run(selected + shards + [str(stale)], cwd=root, capture_output=True, text=True)
        self.assertEqual(rejected.returncode, 2, rejected.stderr)
        self.assertIn("score provenance differs", rejected.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_manifest_pins_ties_and_moves_with_shards(self):
        shard_a = self.write_shard("a.parquet", [(1, 0.9, 8)])
        shard_b = self.write_shard("b.parquet", [(2, 0.9, 8)])
        manifest = self.root / "run.json"
        command = [sys.executable, "-m", "tools.postprocess.contamination_review"]
        completed = subprocess.run(
            command + ["--write-shard-manifest", str(manifest), "--shards", str(shard_b), str(shard_a)],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        records = json.loads(manifest.read_text(encoding="utf-8"))["shards"]
        self.assertEqual([(record["path"], record["rows"]) for record in records], [("b.parquet", 1), ("a.parquet", 1)])
        moved = self.root / "copied"
        moved.mkdir()
        for path in (shard_a, shard_b, manifest):
            shutil.move(path, moved / path.name)
        completed = subprocess.run(
            command
            + [
                "--shard-manifest",
                str(moved / manifest.name),
                "--budget",
                "1",
                "--threshold",
                "0.3",
                "--output",
                str(self.output),
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])

    def run_evidence(self, reference, *options):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.postprocess.contamination_reference_evidence",
                "--reference",
                str(reference),
                "--output",
                str(self.output),
                "--ngram-size",
                "2",
                *map(str, options),
            ],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            text=True,
        )

    def test_batched_reference_screen_matches_exact_windows_across_boundaries(self):
        fixture = """
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path
from unittest.mock import patch

import numpy as np

from tools.postprocess import contamination_reference_evidence as evidence

ref = Path(sys.argv[1])
records = ["012345abc", "DEF678901", None, "  ＡＢ  cde\\u3000f😀gh",
           "aaaaaaaaaaaa", "aaaaaaaaaaaa", "x" * 80 + "LONGTIE", "short longtie"]
raw = "".join(" \\n" if text is None else json.dumps({"text": text}) + "\\n" for text in records).encode()
ref.write_bytes(raw)
texts = ["abcDEF", "ab cde f😀gh", "aaaaaaaa", "LONGTIE", "nonezz"]
for text in (*texts, "\\x1c\\x85 A\\u2028Ｂ\\u3000c "):
    assert evidence._normalize_text(text, True, True) == re.sub(r"\\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()

original = evidence.reference_evidence(texts, ref, 6, "text")
assert original[0][0]["reference_line"] is None
assert original[0][2]["reference_line"] == 5
assert original[0][3]["reference_line"] == 7
assert original[3] == hashlib.sha256(raw).hexdigest()
with patch.object(evidence, "_REFERENCE_BATCH_CHARS", 24):
    with patch.object(evidence, "_screen_reference_batch", wraps=evidence._screen_reference_batch) as screen:
        assert evidence.reference_evidence(texts, ref, 6, "text") == original
        assert screen.call_count > 1
    with patch.object(evidence, "_ngram_bitmap", return_value=np.ones(evidence._NGRAM_BITMAP_SIZE, dtype=np.bool_)):
        assert evidence.reference_evidence(texts, ref, 6, "text") == original
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root / "reference.jsonl")],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_long_reference_matches_across_tiles_once_per_document(self):
        # tests/run.py can discover tests/tools as the top-level tools package.
        with patch.dict(sys.modules, {"tools.postprocess.contamination_review": self.review}):
            evidence = load_postprocess_tool("contamination_reference_evidence")

        reference = self.root / "reference.jsonl"
        docs = ["x" * 21 + "bcde😀FGHI" + "z" * 27 + "bcde😀FGHI", "later 😀FGHI and SECOND"]
        reference.write_text("".join(json.dumps({"text": doc}) + "\n" for doc in docs), encoding="utf-8")
        texts = ["de😀FGHI", "later 😀FGHI", "SECOND bcde😀", "unmatched", ""]
        tile = 24
        grams = evidence._grams

        def check_length(text, size):
            self.assertLessEqual(len(text), tile, "oversized reference materialized as a set")
            return grams(text, size)

        for size in (2, 6):
            with self.subTest(size=size):
                queries = [grams(text.lower(), size) for text in texts]
                refs = [grams(doc.lower(), size) for doc in docs]
                with (
                    patch.object(evidence, "_REFERENCE_BATCH_CHARS", tile),
                    patch.object(evidence, "_grams", side_effect=check_length),
                ):
                    results, pooled, sizes, _ = evidence.reference_evidence(texts, reference, size, "text")
                for i, query in enumerate(queries):
                    hits = [len(query & ref) for ref in refs]
                    best = max(hits)
                    self.assertEqual(results[i]["reference_line"], hits.index(best) + 1 if best else None)
                    self.assertEqual(results[i]["matching_ngram_count"], best)
                    self.assertEqual(results[i]["overlap_ratio"], best / len(query) if query else 0)
                    self.assertEqual(pooled[i], len(query & (refs[0] | refs[1])))
                    self.assertEqual(sizes[i], len(query))

    def test_reference_evidence_reuses_normalized_query_and_preserves_row_positions(self):
        fixture = """
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

from tools.postprocess import contamination_reference_evidence as evidence

reference = Path(sys.argv[1])
raw = "".join(json.dumps({"text": text}) + "\\n" for text in ("abcdef", "bcdefg", "bcdefg", "zzzzzzzz")).encode()
reference.write_bytes(raw)
texts = ["  ＡＢＣＤＥＦＧ", "zzzzzz", "abcdefg", "x", " ABCDEFG\\u3000"]
with patch.object(evidence, "_REFERENCE_BATCH_CHARS", 32):
    with patch.object(evidence, "_grams", wraps=evidence._grams) as grams:
        matches, pooled, sizes, digest = evidence.reference_evidence(iter(texts), reference, 6, "text")
        assert [call.args[0] for call in grams.call_args_list] == ["abcdefg", "zzzzzz", "x"]
assert [item["reference_line"] for item in matches] == [1, 4, 1, None, 1]
assert [item["matching_ngram_count"] for item in matches] == [1, 1, 1, 0, 1]
assert [item["overlap_ratio"] for item in matches] == [.5, 1., .5, 0., .5]
assert pooled == [2, 1, 2, 0, 2]
assert sizes == [2, 1, 2, 0, 2]
assert digest == hashlib.sha256(raw).hexdigest()
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root / "reference.jsonl")],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_reference_evidence_tracks_single_document_matches(self):
        reference = self.root / "reference.jsonl"
        reference.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in ("abc", "cdef", "  ＷＸＹＺ  ", "wxyz")),
            encoding="utf-8",
        )
        candidates = self.write_shard("scored.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        table = pq.read_table(candidates).set_column(1, "text", pa.array(["abcdef", "wxyz"]))
        pq.write_table(table, candidates)
        completed = self.run_evidence(reference, "--candidates", candidates)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        rows = pq.read_table(self.output).to_pylist()
        self.assertEqual([row["id"] for row in rows], [1, 2])
        self.assertEqual(
            rows[0]["reference_evidence"], {"reference_line": 2, "matching_ngram_count": 3, "overlap_ratio": 0.6}
        )
        self.assertEqual(
            rows[1]["reference_evidence"], {"reference_line": 3, "matching_ngram_count": 3, "overlap_ratio": 1.0}
        )
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1, "--certify-tail")
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled boundary can outrank", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

        boundary = self.write_shard("boundary.parquet", [(3, 1.0, 1)])
        boundary_row = pq.read_table(boundary).set_column(1, "text", pa.array(["ab"]))
        pq.write_table(pa.concat_tables([table, boundary_row]), candidates)
        completed = self.run_evidence(reference, "--candidates", candidates, "--budget", 1, "--certify-tail")
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()
        reference.write_text(json.dumps({"text": "unrelated"}) + "\n", encoding="utf-8")
        completed = self.run_evidence(reference, "--candidates", candidates)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled overlap differs", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

    def test_reference_evidence_preserves_historical_json_scores(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"abc"}\n{"text":"cdef"}\n{"text":"wxyz"}\n', encoding="utf-8")
        texts = ["abcdef", "wxyz", "ab"]
        scores = [
            json.dumps(
                {
                    "r": 1.0,
                    "n": count,
                    contamination_provenance_key("r"): "a" * 64,
                    "prior_op": metadata,
                }
            )
            for count, metadata in zip((5, 3, 1), (42, {"label": "keep"}, ["tag"]), strict=True)
        ]
        shard = self.root / "historical.parquet"
        pq.write_table(
            pa.table({"text": texts, "id": [1, 2, 3], Fields.stats: pa.array(scores, type=pa.json_())}),
            shard,
            row_group_size=1,
        )
        manifest = self.root / "scores.json"
        self.review.write_shard_manifest([shard], manifest)
        common = ("--budget", 1, "--ratio-key", "r", "--count-key", "n")
        for source in (
            ("--candidates", shard, "--certify-tail"),
            ("--shard-manifest", manifest, "--candidate-window", 2, "--threshold", 0.3, "--require-score-provenance"),
        ):
            with self.subTest(source=source[0]):
                completed = self.run_evidence(reference, *source, *common)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                result = pq.read_table(self.output)
                self.assertEqual(result["id"].to_pylist(), [2])
                self.assertEqual(result[Fields.stats].type, pa.json_())
                self.assertEqual(result[Fields.stats].to_pylist(), [scores[1]])
                self.assertEqual(result["reference_evidence"][0].as_py()["reference_line"], 3)

    def test_manifest_evidence_rerank_certifies_before_replacing_output(self):
        reference = self.root / "reference.jsonl"
        reference.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in ("abc", "cdef", "wxyz")),
            encoding="utf-8",
        )
        first = self.write_shard("first.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        second = self.write_shard("second.parquet", [(3, 1.0, 2), (4, 1.0, 1)])
        for path, texts in ((first, ["abcdef", "wxyz"]), (second, ["cde", "ab"])):
            pq.write_table(pq.read_table(path).set_column(1, "text", pa.array(texts)), path)
        manifests = [self.root / name for name in ("first.json", "second.json")]
        for path, manifest in zip((first, second), manifests, strict=True):
            self.review.write_shard_manifest([path], manifest)
        options = [
            "--shard-manifest",
            *manifests,
            "--budget",
            1,
            "--threshold",
            0.3,
            "--unique-id-key",
            "id",
            "--payload-column",
            "id",
            "--payload-column",
            "text",
        ]
        pq.write_table(pa.table({"id": [0]}), self.output)
        previous = self.output.read_bytes()

        completed = self.run_evidence(reference, *options, "--candidate-window", 1)
        self.assertEqual(completed.returncode, 2, completed.stderr)
        self.assertIn("pooled boundary can outrank", completed.stderr)
        self.assertEqual(self.output.read_bytes(), previous)

        completed = self.run_evidence(reference, *options, "--candidate-window", 3)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [2])
        metadata = json.loads(result.schema.metadata[b"reference_evidence"])
        self.assertEqual(metadata["certified_candidate_window"], 2)
        self.assertTrue(metadata["certified_against_tail"])

        # The caller can also supply an upper limit beyond the eligible row count.
        completed = self.run_evidence(reference, *options, "--candidate-window", 6)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [2])
        self.assertFalse(json.loads(result.schema.metadata[b"reference_evidence"])["certified_against_tail"])

    def test_manifest_evidence_aligns_compatible_shards(self):
        reference = self.root / "reference.jsonl"
        reference.write_text('{"text":"abc"}\n{"text":"cdef"}\n{"text":"wxyz"}\n', encoding="utf-8")
        first = self.write_shard("strict.parquet", [(1, 1.0, 5)], provenance="a" * 64)
        second = self.write_shard("tolerant.parquet", [(2, 1.0, 3)], provenance="a" * 64)
        left = pq.read_table(first).set_column(1, "text", pa.array(["abcdef"]))
        right = pq.read_table(second).set_column(1, "text", pa.array(["wxyz"]))
        stats = right[Fields.stats].combine_chunks()
        fields = list(reversed(list(stats.type)))
        reordered = pa.StructArray.from_arrays([stats.field(field.name) for field in fields], fields=fields)
        pq.write_table(left, first)
        pq.write_table(
            right.set_column(2, Fields.stats, reordered).append_column("source", pa.array(["archive"])), second
        )
        manifest = self.root / "scores.json"
        self.review.write_shard_manifest([first, second], manifest)
        completed = self.run_evidence(
            reference,
            "--shard-manifest",
            manifest,
            "--threshold",
            0.3,
            "--budget",
            1,
            "--candidate-window",
            2,
            "--require-score-provenance",
            "--union-payload-columns",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        result = pq.read_table(self.output)
        self.assertEqual(result["id"].to_pylist(), [2])
        self.assertEqual(result["source"].to_pylist(), ["archive"])
        self.assertTrue(result[Fields.stats].equals(right[Fields.stats]))
        self.assertEqual(result["reference_evidence"][0].as_py()["reference_line"], 3)

    def test_manifest_certifies_before_loading_final_payload_fields(self):
        first = self.write_shard("first.parquet", [(1, 1.0, 5), (2, 1.0, 3)])
        second = self.write_shard("second.parquet", [(3, 1.0, 2), (4, 1.0, 1)])
        for path, texts in ((first, ["abcdef", "wxyz"]), (second, ["cde", "ab"])):
            table = pq.read_table(path).set_column(1, "text", pa.array(texts))
            table = table.append_column("media", pa.array([text.encode() for text in texts]))
            table = table.append_column("tag", pa.array(texts).dictionary_encode())
            pq.write_table(table.replace_schema_metadata({b"origin": b"source"}), path, row_group_size=1)
        manifest = self.root / "scores.json"
        self.review.write_shard_manifest([first, second], manifest)
        fixture = """
import sys
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from data_juicer.utils.constant import Fields
from tools.postprocess import contamination_reference_evidence as evidence
from tools.postprocess import contamination_review as review

root = Path(sys.argv[1])
reference = root / "reference.jsonl"
reference.write_text('{"text":"abc"}\\n{"text":"cdef"}\\n{"text":"wxyz"}\\n', encoding="utf-8")
manifest = root / "scores.json"
eager = root / "eager.parquet"
review.build_review_queue(None, eager, budget=4, threshold=.3, unique_id_key="id", shard_manifest=manifest)
expected = evidence._annotate_table(pq.read_table(eager), reference, budget=1, ngram_size=2, certify_tail=True)
pq.write_table(expected, eager)
output = root / "output.parquet"
kwargs = dict(budget=1, threshold=.3, unique_id_key="id", ngram_size=2)
original = review._load_candidates
with patch.object(review, "_load_candidates", wraps=original) as read:
    evidence.rerank_review_manifests(manifest, reference, output, candidate_window=3, **kwargs)
    assert [(call.args[1].names, len(call.args[2])) for call in read.call_args_list] == [
        (["id", "text", Fields.stats, "tag"], 4), (["media"], 1),
    ]
actual = pq.read_table(output)
assert actual.equals(pq.read_table(eager), check_metadata=True)
assert actual["id"].to_pylist() == [2] and actual["media"].to_pylist() == [b"wxyz"]
previous = output.read_bytes()
with patch.object(review, "_load_candidates", wraps=original) as read:
    try:
        evidence.rerank_review_manifests(manifest, reference, output, candidate_window=1, **kwargs)
    except ValueError as exc:
        assert "pooled boundary can outrank" in str(exc)
    else:
        raise AssertionError("uncertified queue was published")
    assert [call.args[1].names for call in read.call_args_list] == [["id", "text", Fields.stats, "tag"]]
assert output.read_bytes() == previous

def change_after_payload(*args):
    table = original(*args)
    if "media" in args[1].names:
        with (root / "first.parquet").open("ab") as stream:
            stream.write(b"changed")
    return table

with patch.object(review, "_load_candidates", side_effect=change_after_payload):
    try:
        evidence.rerank_review_manifests(manifest, reference, output, candidate_window=3, **kwargs)
    except ValueError as exc:
        assert "scored shard changed during selection" in str(exc)
    else:
        raise AssertionError("changed shard was published")
assert output.read_bytes() == previous
"""
        completed = subprocess.run(
            [sys.executable, "-c", fixture, str(self.root.resolve())],
            cwd=Path(__file__).resolve().parents[2],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)

    def test_group_cutoffs_follow_decoded_labels_and_keep_uint64_ties_in_input_order(self):
        largest = 2**64 - 1
        paths = []
        stats_type = pa.struct(
            [(StatsKeys.contamination_ratio, pa.float64()), (StatsKeys.contamination_ngram_count, pa.uint64())]
        )
        for i, (dictionary, codes, identities, ratios, counts) in enumerate(
            [
                (
                    ["b", "", "a"],
                    [2, 0, None, 1],
                    ["retry", "old", "null", "empty"],
                    [0.75, math.nan, 1.0, 1.0],
                    [largest - 1, largest - 1, largest, largest],
                ),
                (
                    ["", "a", "b"],
                    [1, 1, 2, 2],
                    ["retry", "later-a", "best-b", "later-b"],
                    [0.75, 0.75, math.nan, math.nan],
                    [largest] * 4,
                ),
            ]
        ):
            groups = pa.DictionaryArray.from_arrays(pa.array(codes, type=pa.int8()), pa.array(dictionary))
            stats = pa.StructArray.from_arrays(
                [pa.array(ratios), pa.array(counts, type=pa.uint64())], fields=list(stats_type)
            )
            table = pa.table({"id": identities, "group": groups, Fields.stats: stats})
            path = self.root / f"part-{i}.parquet"
            pq.write_table(table, path, row_group_size=2)
            paths.append(path)
        self.review.build_review_queue(
            paths,
            self.output,
            budget=2,
            threshold=0.5,
            group_key="group",
            group_reservations={"b": 1, "a": 1},
            unique_id_key="id",
            explain_selection=True,
        )
        ranked = pq.read_table(self.output)
        self.assertEqual(ranked["id"].to_pylist(), ["retry", "best-b"])
        self.assertEqual(
            ranked["selection_reasons"].to_pylist(),
            [
                [{"kind": "group", "name": name, "shard": 1, "row_group": index, "row": 0}]
                for index, name in enumerate(["a", "b"])
            ],
        )

    def test_review_reserves_groups_and_fills_unavailable_seats_globally(self):
        first = self.write_shard("first.parquet", [(1, 0.99, 9), (2, 0.98, 8), (3, 0.8, 5)])
        second = self.write_shard("second.parquet", [(4, 0.97, 7), (3, 0.75, 4), (5, 0.77, 6)])
        for path, groups in ((first, ["en", "en", "zh"]), (second, ["en", "zh", "zh"])):
            table = pq.read_table(path).append_column("data.language", pa.array(groups).dictionary_encode())
            pq.write_table(table, path)

        self.review.build_review_queue(
            [first, second],
            self.output,
            budget=3,
            threshold=0.3,
            unique_id_key="id",
            group_key="data.language",
            group_reservations={"zh": 2, "missing": 1},
            payload_columns=["id"],
        )
        queue = pq.read_table(self.output)
        self.assertEqual(queue["id"].to_pylist(), [1, 3, 5])
        self.assertEqual(queue.column_names, ["id", Fields.stats])
        previous = self.output.read_bytes()

        with self.assertRaisesRegex(ValueError, "combined suite and group"):
            self.review.build_review_queue(
                [first, second],
                self.output,
                budget=3,
                threshold=0.3,
                group_key="data.language",
                suite_reservations={"zh": 2},
                group_reservations={"zh": 2},
            )
        self.assertEqual(self.output.read_bytes(), previous)

    def test_review_combines_completed_job_manifests_in_order(self):
        first = self.write_shard("first.parquet", [(1, 0.9, 8)])
        second = self.write_shard("second.parquet", [(2, 0.9, 8)])
        first_manifest = self.root / "first.json"
        second_manifest = self.root / "second.json"
        self.review.write_shard_manifest([first], first_manifest)
        self.review.write_shard_manifest([second], second_manifest)
        command = [
            sys.executable,
            "-m",
            "tools.postprocess.contamination_review",
            "--shard-manifest",
            str(second_manifest),
            str(first_manifest),
            "--budget",
            "1",
            "--threshold",
            "0.3",
            "--output",
            str(self.output),
        ]
        completed = subprocess.run(command, cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(pq.read_table(self.output)["id"].to_pylist(), [2])
        previous = self.output.read_bytes()

        with self.assertRaisesRegex(ValueError, "provide each scored shard path exactly once"):
            self.review.build_review_queue(
                None, self.output, shard_manifest=[first_manifest, first_manifest], budget=1, threshold=0.3
            )
        self.assertEqual(self.output.read_bytes(), previous)

    def test_manifest_rejects_missing_replaced_or_miscounted_shards(self):
        shard_a = self.write_shard("a.parquet", [(1, 0.9, 8)])
        shard_b = self.write_shard("b.parquet", [(2, 0.9, 8)])
        manifest = self.root / "run.json"
        self.review.write_shard_manifest([shard_a, shard_b], manifest)
        self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        previous = self.output.read_bytes()
        shard_bytes = shard_b.read_bytes()
        shard_b.unlink()
        with self.assertRaises(FileNotFoundError):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        self.write_shard("b.parquet", [(3, 0.9, 8)])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        shard_b.write_bytes(shard_bytes)
        document = json.loads(manifest.read_text(encoding="utf-8"))
        document["shards"][1]["rows"] = 2
        manifest.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "row count"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)
        self.assertEqual(self.output.read_bytes(), previous)

        document["shards"][1] = document["shards"][0]
        manifest.write_text(json.dumps(document), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "exactly once"):
            self.review.build_review_queue(None, self.output, budget=2, threshold=0.3, shard_manifest=manifest)

    def test_rejects_replaced_input_before_publishing(self):
        shard = self.write_shard("a.parquet", [(1, 0.7, 10)])
        load = self.review._load_candidates

        def replace_shard(*args):
            queue = load(*args)
            self.write_shard("a.parquet", [(2, 1.0, 20), (3, 0.8, 15)])
            return queue

        with patch.object(self.review, "_load_candidates", side_effect=replace_shard):
            with self.assertRaisesRegex(ValueError, "changed during selection"):
                self.review.build_review_queue([shard], self.output, budget=319, threshold=0.3)
        self.assertFalse(self.output.exists())
