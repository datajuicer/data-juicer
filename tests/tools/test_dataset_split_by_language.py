import json
import shutil
import sys
import tempfile
import unittest
from datetime import date, datetime, time, timedelta
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.config.config import get_default_cfg
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.ops.filter.language_id_score_filter import LanguageIDScoreFilter
from data_juicer.ops.filter.text_length_filter import TextLengthFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TOOL_DIR = Path(__file__).resolve().parents[2] / "tools/preprocess"

SAMPLES = [
    {"text": "The quick brown fox jumps over the lazy dog near the river bank.", "id": 1},
    {"text": "今天天气很好，我们一起去公园散步吧。", "id": 2},
    {"text": "Le chat est sur la table et il dort toute la journée.", "id": 3},
]


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def read_outputs(target_dir):
    rows = []
    for path in sorted(Path(target_dir).glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return sorted(rows, key=lambda r: r["id"])


class DatasetSplitByLanguageTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.src = Path(tmp.name, "src")
        self.target = Path(tmp.name, "target")
        self.src.mkdir()

    @staticmethod
    def split(*args, **kwargs):
        # Spawned workers need the module path when they unpickle the batch encoder.
        with patch.object(sys, "path", [str(TOOL_DIR), *sys.path]):
            import dataset_split_by_language

            return dataset_split_by_language.main(*args, **kwargs)

    def test_subsets_keep_input_columns(self):
        write_jsonl(self.src / "part.jsonl", SAMPLES)

        self.split(str(self.src), str(self.target))

        self.assertEqual({p.name for p in self.target.iterdir()}, {"en.jsonl", "zh.jsonl", "fr.jsonl"})
        self.assertEqual(read_outputs(self.target), SAMPLES)

    def test_parquet_decimal_and_nested_values(self):
        rows = [
            {**SAMPLES[0], "amount": None, "items": [], "note": "中文", "small": 3.2e-12},
            {
                **SAMPLES[0],
                "amount": Decimal("9007199254740993.01"),
                "items": [{"price": Decimal("0.123456789012345678901234567890")}, {"price": None}],
                "note": '中文 "9007199254740993.01" \n',
                "small": 3.2e-12,
            },
        ]
        pq.write_table(pa.Table.from_pylist(rows), self.src / "data.parquet")

        self.split(str(self.src), str(self.target))

        raw = (self.target / "en.jsonl").read_text(encoding="utf-8")
        self.assertIn("中文", raw)
        expected = [{**row, "small": Decimal("3.2e-12")} for row in rows]
        self.assertEqual([json.loads(line, parse_float=Decimal) for line in raw.splitlines()], expected)

    def test_parquet_struct_stats_preserve_precision(self):
        stats = {"price": Decimal("9007199254740993.01"), "small": 3.2e-12, "lang": "en", "lang_score": 0.75}
        rows = [{**SAMPLES[0], Fields.stats: stats}, {**SAMPLES[0], Fields.stats: None}]
        pq.write_table(pa.Table.from_pylist(rows), self.src / "data.parquet")

        self.split(str(self.src), str(self.target))

        raw = (self.target / "en.jsonl").read_text(encoding="utf-8")
        first, second = [json.loads(line, parse_float=Decimal)[Fields.stats] for line in raw.splitlines()]
        self.assertEqual(first["price"], stats["price"])
        self.assertEqual(first["small"], Decimal("3.2e-12"))
        self.assertEqual(first[StatsKeys.lang_score], Decimal("0.75"))
        self.assertEqual(second[StatsKeys.lang], "en")

    def test_parquet_missing_stats_do_not_inherit_other_rows_keys(self):
        stats = {"text_len": 76, "lang": "fr", "lang_score": 1, "quality": 0.625}
        rows = [{**SAMPLES[0], Fields.stats: stats}, {**SAMPLES[1], Fields.stats: None}]
        pq.write_table(pa.Table.from_pylist(rows), self.src / "stats.parquet")

        self.split(str(self.src), str(self.target))

        first, second = read_outputs(self.target)
        self.assertEqual(first[Fields.stats], stats)
        self.assertEqual(set(second[Fields.stats]), {StatsKeys.lang, StatsKeys.lang_score})
        self.assertIsInstance(second[Fields.stats][StatsKeys.lang_score], float)
        cfg = get_default_cfg()
        cfg.dataset_path = str(self.target / "zh.jsonl")
        dataset = DatasetBuilder(cfg).load_dataset(num_proc=1)
        self.assertEqual(len(TextLengthFilter(min_len=5, num_proc=1).run(dataset)), 1)

    def test_parquet_shards_do_not_coerce_numbers_to_the_first_schema(self):
        amounts = [0.5, Decimal("9007199254740993.01"), Decimal("1.243")]
        for i, amount in enumerate(amounts):
            stats = None if i == 0 else {"usd": amount}
            row = {**SAMPLES[0], "id": i, "usd": amount, Fields.stats: stats}
            pq.write_table(pa.Table.from_pylist([row]), self.src / f"{i}.parquet")

        self.split(str(self.src), str(self.target))

        raw = (self.target / "en.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line, parse_float=Decimal) for line in raw.splitlines()]
        self.assertEqual([r["id"] for r in rows], [0, 1, 2])
        self.assertEqual([r["usd"] for r in rows], amounts)
        self.assertNotIn("usd", rows[0][Fields.stats])
        self.assertEqual([r[Fields.stats]["usd"] for r in rows[1:]], amounts[1:])

    def test_nested_parquet_shards_keep_media_root_and_timestamp_units(self):
        folder = self.src / "shards"
        folder.mkdir()
        audio = self.src / "clip.wav"
        audio.touch()
        instant = datetime(2024, 1, 2, 3, 4, 5, 123000)
        for i, unit in enumerate(("ms", "us")):
            table = pa.table(
                {
                    "text": [SAMPLES[0]["text"]],
                    "id": [i],
                    "audios": [[audio.name]],
                    "created": pa.array([instant], type=pa.timestamp(unit)),
                }
            )
            pq.write_table(table, folder / f"{i}.parquet")

        self.split(str(self.src), str(self.target))

        rows = read_outputs(self.target)
        self.assertEqual([r["audios"] for r in rows], [[str(audio)]] * 2)
        self.assertEqual([r["created"] for r in rows], [instant.isoformat()] * 2)

    def test_parquet_binary_temporal_and_nonfinite_values(self):
        table = pa.table(
            {
                "text": [SAMPLES[0]["text"]] * 3,
                "binary": ["中文".encode(), None, b"plain"],
                "date": [date(2024, 1, 2), None, None],
                "time": [time(17, 42, 5, 123456), None, None],
                "timestamp": [datetime(2024, 1, 2, 3, 4, 5, 123456), None, None],
                "duration": [timedelta(seconds=12, microseconds=345678), None, None],
                "nested": [{"times": [datetime(2024, 1, 2, 3, 4, 5, 123456)]}, None, None],
                "number": [float("nan"), float("inf"), float("-inf")],
            }
        )
        pq.write_table(table, self.src / "data.parquet")

        self.split(str(self.src), str(self.target))

        raw = (self.target / "en.jsonl").read_text(encoding="utf-8")
        rows = [json.loads(line) for line in raw.splitlines()]
        self.assertEqual([row["number"] for row in rows], [None, None, None])
        self.assertEqual([row["binary"] for row in rows], ["中文", None, "plain"])
        self.assertEqual(rows[0]["date"], "2024-01-02")
        self.assertEqual(rows[0]["time"], "17:42:05.123456")
        self.assertEqual(rows[0]["duration"], 12345)
        self.assertEqual(rows[0]["timestamp"], "2024-01-02T03:04:05.123456")
        self.assertEqual(rows[0]["nested"]["times"], [rows[0]["timestamp"]])

    def test_parquet_invalid_utf8_does_not_replace_existing_subset(self):
        table = pa.table({"text": [SAMPLES[0]["text"]] * 2, "data": [b"first", b"\xff"]})
        pq.write_table(table, self.src / "data.parquet")
        self.target.mkdir()
        existing = self.target / "en.jsonl"
        write_jsonl(existing, SAMPLES[:1])

        with self.assertRaises(UnicodeDecodeError):
            self.split(str(self.src), str(self.target))

        self.assertEqual(list(self.target.iterdir()), [existing])
        self.assertEqual(read_outputs(self.target), SAMPLES[:1])

    def test_custom_text_key(self):
        rows = [{"content": r["text"], "id": r["id"]} for r in SAMPLES]
        write_jsonl(self.src / "part.jsonl", rows)

        self.split(str(self.src), str(self.target), text_key="content")

        self.assertEqual(read_outputs(self.target), rows)

    def test_suffixes_select_input_files(self):
        write_jsonl(self.src / "part.jsonl", SAMPLES)
        # without suffixes, the loader picks the format with the most files
        for i in (4, 5):
            Path(self.src, f"extra_{i}.csv").write_text(f"text,id\nAnother English sentence number {i}.,{i}\n")

        self.split(str(self.src), str(self.target), suffixes=".jsonl")

        self.assertEqual(read_outputs(self.target), SAMPLES)

    def test_same_family_json_and_jsonl_suffixes(self):
        write_jsonl(self.src / "part.jsonl", SAMPLES[:2])
        Path(self.src / "extra.json").write_text(json.dumps([SAMPLES[2]], ensure_ascii=False), encoding="utf-8")
        Path(self.src / "ignored.csv").write_text("text,id\nIgnored csv English sentence.,99\n", encoding="utf-8")

        for suffix_arg in ("[.jsonl,.json]", '[".jsonl", ".json"]', [".jsonl", ".json"]):
            out = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, out, True)
            self.split(str(self.src), str(out), suffixes=suffix_arg)
            self.assertEqual(read_outputs(out), SAMPLES)

        same_family_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, same_family_dir, True)
        write_jsonl(same_family_dir / "part.jsonl", SAMPLES[:2])
        (same_family_dir / "extra.json").write_text(json.dumps([SAMPLES[2]], ensure_ascii=False), encoding="utf-8")
        default_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, default_out, True)
        self.split(str(same_family_dir), str(default_out))
        self.assertEqual(read_outputs(default_out), SAMPLES)

    def test_rejects_cross_format_mixing(self):
        write_jsonl(self.src / "a.jsonl", [SAMPLES[0]])
        Path(self.src / "b1.csv").write_text("text,id\nAnother English sentence one.,2\n", encoding="utf-8")
        Path(self.src / "b2.csv").write_text("text,id\nAnother English sentence two.,3\n", encoding="utf-8")

        for suffix_arg in ("[jsonl,csv]", '[".jsonl", ".csv"]', "[.jsonl,.csv]", None):
            out = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, out, True)
            with self.assertRaises(ValueError):
                self.split(str(self.src), str(out), suffixes=suffix_arg)
            self.assertEqual(list(out.iterdir()), [])

        parquet_dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, parquet_dir, True)
        write_jsonl(parquet_dir / "a.jsonl", [SAMPLES[0]])
        pd.DataFrame([SAMPLES[1]]).to_parquet(parquet_dir / "b.parquet")
        parquet_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, parquet_out, True)
        with self.assertRaises(ValueError):
            self.split(str(parquet_dir), str(parquet_out))
        self.assertEqual(list(parquet_out.iterdir()), [])

    def test_existing_heterogeneous_stats_remain_json_objects(self):
        rows = [
            {
                "text": "The quick brown fox jumps over the lazy dog near the river.",
                "id": 1,
                Fields.stats: {"text_len": 60},
            },
            {
                "text": "The cat sat on the mat in the warm sunny room.",
                "id": 2,
                Fields.stats: {"words_num": 11},
            },
            {
                "text": "今天天气非常好，我们一起去公园里散步聊天吧。",
                "id": 3,
                Fields.stats: {"char_num": 21},
            },
        ]
        write_jsonl(self.src / "part.jsonl", rows)

        self.split(str(self.src), str(self.target))

        self.assertEqual({p.name for p in self.target.iterdir()}, {"en.jsonl", "zh.jsonl"})
        en_rows = [json.loads(line) for line in (self.target / "en.jsonl").read_text(encoding="utf-8").splitlines()]
        zh_rows = [json.loads(line) for line in (self.target / "zh.jsonl").read_text(encoding="utf-8").splitlines()]
        by_id = {r["id"]: r for r in en_rows + zh_rows}

        for row in (by_id[1], by_id[2], by_id[3]):
            self.assertIsInstance(row[Fields.stats], dict)
            self.assertEqual(row[Fields.stats][StatsKeys.lang], "en" if row["id"] < 3 else "zh")
            self.assertIsInstance(row[Fields.stats][StatsKeys.lang_score], float)

        self.assertEqual(by_id[1][Fields.stats]["text_len"], 60)
        self.assertNotIn("words_num", by_id[1][Fields.stats])
        self.assertEqual(by_id[2][Fields.stats]["words_num"], 11)
        self.assertNotIn("text_len", by_id[2][Fields.stats])
        self.assertEqual(by_id[3][Fields.stats]["char_num"], 21)

    def test_missing_and_null_stats_rows_and_shards(self):
        (self.src / "shards.metadata").write_text("not training data", encoding="utf-8")
        rows = [
            {
                "text": "The quick brown fox jumps over the lazy dog near the river.",
                "id": 1,
                Fields.stats: {"text_len": 60},
            },
            {
                "text": "The cat sat on the mat in the warm sunny room.",
                "id": 2,
            },
            {
                "text": "今天天气非常好，我们一起去公园里散步聊天吧。",
                "id": 3,
                Fields.stats: None,
            },
            {
                "text": "Le chat est sur la table et il dort toute la journée.",
                "id": 4,
                Fields.stats: json.dumps({"words_num": 11}),
            },
        ]
        write_jsonl(self.src / "single.jsonl", rows)
        self.split(str(self.src), str(self.target))

        out_rows = {r["id"]: r for r in read_outputs(self.target)}
        self.assertEqual(set(out_rows.keys()), {1, 2, 3, 4})
        self.assertEqual(out_rows[1][Fields.stats]["text_len"], 60)
        self.assertNotIn("text_len", out_rows[2][Fields.stats])
        self.assertNotIn("text_len", out_rows[3][Fields.stats])
        self.assertEqual(out_rows[4][Fields.stats]["words_num"], 11)
        for row in out_rows.values():
            self.assertIsInstance(row[Fields.stats], dict)
            self.assertIn(StatsKeys.lang, row[Fields.stats])
            self.assertIn(StatsKeys.lang_score, row[Fields.stats])

        # Multi-shard: one shard has __dj__stats__, the other omits it (both naming orders)
        for names in (("s1.jsonl", "s2.jsonl"), ("a1.jsonl", "b2.jsonl")):
            shard_src = Path(tempfile.mkdtemp())
            shard_out = Path(tempfile.mkdtemp())
            self.addCleanup(shutil.rmtree, shard_src, True)
            self.addCleanup(shutil.rmtree, shard_out, True)
            write_jsonl(shard_src / names[0], [rows[0]])
            write_jsonl(shard_src / names[1], [rows[1], rows[2]])
            self.split(str(shard_src), str(shard_out), num_proc=2)
            merged = {r["id"]: r for r in read_outputs(shard_out)}
            self.assertEqual(set(merged.keys()), {1, 2, 3})
            self.assertEqual(merged[1][Fields.stats]["text_len"], 60)
            self.assertNotIn("text_len", merged[2][Fields.stats])
            self.assertIsInstance(merged[3][Fields.stats], dict)

    def test_empty_inputs_and_invalid_stats(self):
        # All text: null
        write_jsonl(self.src / "null_text.jsonl", [{"text": None, "id": 1}, {"text": None, "id": 2}])
        self.split(str(self.src), str(self.target))
        self.assertEqual(list(self.target.iterdir()), [])

        # Empty 0-byte jsonl
        empty_src = Path(tempfile.mkdtemp())
        empty_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, empty_src, True)
        self.addCleanup(shutil.rmtree, empty_out, True)
        (empty_src / "empty.jsonl").write_text("", encoding="utf-8")
        self.split(str(empty_src), str(empty_out))
        self.assertEqual(list(empty_out.iterdir()), [])

        # Empty json array alongside non-empty jsonl
        mixed_src = Path(tempfile.mkdtemp())
        mixed_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, mixed_src, True)
        self.addCleanup(shutil.rmtree, mixed_out, True)
        (mixed_src / "empty.json").write_text("[]", encoding="utf-8")
        write_jsonl(mixed_src / "valid.jsonl", SAMPLES[:2])
        self.split(str(mixed_src), str(mixed_out))
        self.assertEqual(read_outputs(mixed_out), SAMPLES[:2])

        # Malformed non-dict __dj__stats__ fails explicitly
        bad_src = Path(tempfile.mkdtemp())
        bad_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, bad_src, True)
        self.addCleanup(shutil.rmtree, bad_out, True)
        write_jsonl(bad_src / "bad.jsonl", [{"text": SAMPLES[0]["text"], "id": 1, Fields.stats: "not-json"}])
        with self.assertRaises(ValueError):
            self.split(str(bad_src), str(bad_out))

    def test_single_format_csv_and_existing_lang_stats_preserved(self):
        csv_src = Path(tempfile.mkdtemp())
        csv_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, csv_src, True)
        self.addCleanup(shutil.rmtree, csv_out, True)
        Path(csv_src / "part.csv").write_text(
            'content,id\n"The quick brown fox jumps over the lazy dog near the river.",1\n'
            '"今天天气非常好，我们一起去公园里散步聊天吧。",2\n',
            encoding="utf-8",
        )
        self.split(str(csv_src), str(csv_out), text_key="content")
        self.assertEqual({p.name for p in csv_out.iterdir()}, {"en.jsonl", "zh.jsonl"})
        rows = read_outputs(csv_out)
        self.assertEqual(
            rows,
            [
                {"content": "The quick brown fox jumps over the lazy dog near the river.", "id": 1},
                {"content": "今天天气非常好，我们一起去公园里散步聊天吧。", "id": 2},
            ],
        )

        # Single-format CSV with stringified / empty __dj__stats__ cells
        csv_stats_src = Path(tempfile.mkdtemp())
        csv_stats_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, csv_stats_src, True)
        self.addCleanup(shutil.rmtree, csv_stats_out, True)
        Path(csv_stats_src / "part.csv").write_text(
            "text,id,__dj__stats__\n"
            '"The quick brown fox jumps over the lazy dog near the river.",1,"{""text_len"": 60}"\n'
            '"今天天气非常好，我们一起去公园里散步聊天吧。",2,\n',
            encoding="utf-8",
        )
        self.split(str(csv_stats_src), str(csv_stats_out))
        csv_by_id = {r["id"]: r for r in read_outputs(csv_stats_out)}
        self.assertEqual(csv_by_id[1][Fields.stats]["text_len"], 60)
        self.assertEqual(csv_by_id[1][Fields.stats][StatsKeys.lang], "en")
        self.assertNotIn("text_len", csv_by_id[2][Fields.stats])
        self.assertEqual(csv_by_id[2][Fields.stats][StatsKeys.lang], "zh")

        # Existing lang and lang_score in __dj__stats__ are preserved
        stats_src = Path(tempfile.mkdtemp())
        stats_out = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, stats_src, True)
        self.addCleanup(shutil.rmtree, stats_out, True)
        write_jsonl(
            stats_src / "pre.jsonl",
            [
                {
                    "text": SAMPLES[0]["text"],
                    "id": 1,
                    Fields.stats: {StatsKeys.lang: "en", StatsKeys.lang_score: 0.99, "text_len": 65},
                },
                {
                    "text": SAMPLES[1]["text"],
                    "id": 2,
                    Fields.stats: {"words_num": 5},
                },
            ],
        )
        self.split(str(stats_src), str(stats_out))
        by_id = {r["id"]: r for r in read_outputs(stats_out)}
        self.assertEqual(by_id[1][Fields.stats][StatsKeys.lang_score], 0.99)
        self.assertEqual(by_id[1][Fields.stats]["text_len"], 65)
        self.assertEqual(by_id[2][Fields.stats]["words_num"], 5)
        self.assertEqual(by_id[2][Fields.stats][StatsKeys.lang], "zh")

    def test_downstream_data_juicer_readback(self):
        rows = [
            {
                "text": "The quick brown fox jumps over the lazy dog near the river.",
                "id": 1,
                Fields.stats: {"text_len": 60},
            },
            {
                "text": "The cat sat on the mat in the warm sunny room.",
                "id": 2,
                Fields.stats: {"words_num": 11},
            },
            {
                "text": "Another plain English sentence without initial stats.",
                "id": 3,
            },
        ]
        write_jsonl(self.src / "part.jsonl", rows)
        self.split(str(self.src), str(self.target))

        en_path = self.target / "en.jsonl"
        cfg = get_default_cfg()
        cfg.dataset_path = str(en_path)
        ds = DatasetBuilder(cfg).load_dataset(num_proc=1)
        len_op = TextLengthFilter(min_len=5, num_proc=1)
        lang_op = LanguageIDScoreFilter(lang="en", min_score=0.5, num_proc=1)
        ds = len_op.run(ds)
        ds = ds.map(len_op.compute_stats, num_proc=1)
        ds = ds.filter(len_op.process, num_proc=1)
        ds = lang_op.run(ds)
        ds = ds.map(lang_op.compute_stats, num_proc=1)
        ds = ds.filter(lang_op.process, num_proc=1)
        self.assertEqual(sorted(r["id"] for r in ds), [1, 2, 3])


if __name__ == "__main__":
    unittest.main()
