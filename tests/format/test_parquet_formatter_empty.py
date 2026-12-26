import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import datasets as hf
import pyarrow as pa
import pyarrow.parquet as pq
from jsonargparse import Namespace

from data_juicer.core.data import NestedDataset
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.core.exporter import Exporter
from data_juicer.format.parquet_formatter import ParquetFormatter
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ParquetFormatterEmptyTest(DataJuicerTestCaseBase):
    """Regression tests for empty Parquet loading, mixed shards, row order, struct fields, and corruption."""

    def test_empty_parquet_both_row_group_kinds_and_struct_schema(self):
        features = hf.Features(
            {
                "text": hf.Value("string"),
                "score": hf.Value("int64"),
                "label": hf.ClassLabel(names=["neg", "pos"]),
                "tags": hf.List(hf.Value("string")),
                "meta": {"src": hf.Value("string"), "ver": hf.Value("float64")},
                "null_col": hf.Value("null"),
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            f_0rg = p / "zero_rg.parquet"
            Exporter(str(f_0rg), export_stats=False).export(
                NestedDataset.from_dict({k: [] for k in features}, features=features)
            )
            self.assertEqual(pq.ParquetFile(f_0rg).metadata.num_row_groups, 0)
            self.assertEqual(ParquetFormatter(str(f_0rg)).load_dataset(num_proc=1).features, features)
            cfg = Namespace(
                dataset={"configs": [{"type": "local", "path": str(f_0rg)}]}, text_keys=["text"], process=[], np=1
            )
            built = DatasetBuilder(cfg, executor_type="default").load_dataset()
            self.assertEqual((len(built), built.features), (0, features))

            d_empty = p / "all_empty"
            d_empty.mkdir()
            s_a = pa.schema([("text", pa.string()), ("meta", pa.struct([("a", pa.string()), ("b", pa.int64())]))])
            s_b = pa.schema([("text", pa.large_string()), ("meta", pa.struct([("b", pa.int64()), ("a", pa.string())]))])
            with pq.ParquetWriter(d_empty / "01_two_erg.parquet", s_a) as writer:
                writer.write_table(s_a.empty_table())
                writer.write_table(s_a.empty_table())
            self.assertEqual(pq.ParquetFile(d_empty / "01_two_erg.parquet").metadata.num_row_groups, 2)
            f_meta = hf.Features(
                {"text": hf.Value("string"), "meta": {"a": hf.Value("string"), "b": hf.Value("int64")}}
            )
            Exporter.to_parquet(
                NestedDataset.from_dict({"text": [], "meta": []}, features=f_meta),
                str(d_empty / "00_zero_rg.parquet"),
            )
            pq.write_table(s_b.empty_table(), d_empty / "02_one_erg.parquet")
            expected = hf.Features(
                {"text": hf.Value("large_string"), "meta": {"a": hf.Value("string"), "b": hf.Value("int64")}}
            )
            for num_proc in (1, 2):
                ds_dir = ParquetFormatter(str(d_empty)).load_dataset(num_proc=num_proc)
                self.assertEqual((len(ds_dir), ds_dir.features), (0, expected))

            Exporter(str(p / "zero_col_0rg.parquet"), export_stats=False).export(NestedDataset.from_dict({}))
            pq.write_table(pa.table({}), p / "zero_col_1erg.parquet")
            for name in ("zero_col_0rg.parquet", "zero_col_1erg.parquet"):
                ds0 = ParquetFormatter(str(p / name), text_keys=[]).load_dataset(num_proc=1)
                self.assertEqual((len(ds0), ds0.features), (0, hf.Features({})))

    def test_filtered_export_roundtrip_preserves_row_order_and_struct(self):
        ds = NestedDataset.from_dict(
            {
                "text": ["d", "a", "c", "b"],
                "score": [4, 1, 3, 2],
                "meta": [{"src": "s4", "k": 4}, {"src": "s1", "k": 1}, {"src": "s3", "k": 3}, {"src": "s2", "k": 2}],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            empty_filtered = ds.filter(lambda r: False)
            single = p / "empty_single.parquet"
            Exporter(str(single), export_stats=False).export(empty_filtered)
            self.assertEqual(ParquetFormatter(str(single)).load_dataset(num_proc=1).features, ds.features)

            Exporter(str(p / "kept" / "res.parquet"), export_shard_size=1, num_proc=1, export_stats=False).export(
                ds.filter(lambda r: r["score"] >= 2)
            )
            for num_proc in (1, 2):
                reloaded = ParquetFormatter(str(p / "kept")).load_dataset(num_proc=num_proc)
                self.assertEqual(
                    [(r["score"], r["meta"]) for r in reloaded],
                    [(4, {"src": "s4", "k": 4}), (3, {"src": "s3", "k": 3}), (2, {"src": "s2", "k": 2})],
                )

    def test_mixed_directory_row_order_options_and_decrypt(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            d = p / "mixed"
            d.mkdir()
            f_0rg = d / "00_empty_0rg.parquet"
            Exporter.to_parquet(
                NestedDataset.from_dict(
                    {"text": [], "id": []}, features=hf.Features({"text": hf.Value("string"), "id": hf.Value("int64")})
                ),
                str(f_0rg),
            )
            pq.write_table(pa.table({"text": ["t2"], "id": [20]}), d / "01_data_b.parquet")
            pq.write_table(
                pa.table({"text": pa.array([], type=pa.string()), "id": pa.array([], type=pa.int64())}),
                d / "02_empty_1erg.parquet",
            )
            pq.write_table(pa.table({"text": ["t1"], "id": [10]}), d / "03_data_a.parquet")
            (d / "README.txt").write_text("ignore me", encoding="utf-8")
            for num_proc in (1, 2):
                self.assertEqual(ParquetFormatter(str(d)).load_dataset(num_proc=num_proc)["id"], [20, 10])
            self.assertEqual(ParquetFormatter(str(d), columns=["id"]).load_dataset(num_proc=1)["id"], [20, 10])
            with self.assertRaises(ValueError):
                ParquetFormatter(str(f_0rg), columns=["missing"]).load_dataset(num_proc=1)

            self.assertEqual(
                ParquetFormatter(str(f_0rg), add_suffix=True).load_dataset(num_proc=1).features[Fields.suffix],
                hf.Value("string"),
            )

            enc_path, dec_tmp = p / "enc.parquet", p / "dec_tmp"
            enc_path.write_bytes(b"CIPHER")
            dec_tmp.mkdir()
            with (
                patch("data_juicer.utils.encryption_utils.load_fernet_key", return_value=MagicMock()),
                patch("data_juicer.utils.encryption_utils.get_secure_tmpdir", return_value=str(dec_tmp)),
                patch("data_juicer.utils.encryption_utils.decrypt_file_to_bytes", return_value=f_0rg.read_bytes()),
            ):
                cfg = Namespace(decrypt_after_reading=True, encryption_key_path=None)
                self.assertEqual(
                    len(ParquetFormatter(str(enc_path), text_keys=[]).load_dataset(num_proc=1, global_cfg=cfg)), 0
                )
            self.assertEqual(list(dec_tmp.iterdir()), [])

    def test_rejects_corrupted_zero_byte_and_incompatible_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            valid = p / "src.parquet"
            pq.write_table(pa.table({"text": ["hello world " * 20]}), valid)
            raw = bytearray(valid.read_bytes())
            raw[10:30] = b"\xff" * 20
            for name, data in (
                ("zero.parquet", b""),
                ("garbage.parquet", b"NOT PARQUET"),
                ("trunc.parquet", valid.read_bytes()[:20]),
                ("corrupt_page.parquet", bytes(raw)),
            ):
                fp = p / name
                fp.write_bytes(data)
                with self.subTest(bad=name), self.assertRaises(Exception):
                    ParquetFormatter(str(fp)).load_dataset(num_proc=1)
            for name in ("zero.parquet", "corrupt_page.parquet"):
                dm = p / f"mix_{name}"
                dm.mkdir()
                pq.write_table(pa.table({"text": pa.array([], type=pa.string())}), dm / "00_empty.parquet")
                (dm / "01_bad.parquet").write_bytes((p / name).read_bytes())
                with self.assertRaises(Exception):
                    ParquetFormatter(str(dm)).load_dataset(num_proc=1)

            di = p / "incompat"
            di.mkdir()
            pq.write_table(pa.table({"m": pa.array([], type=pa.struct([("k", pa.int64())]))}), di / "a.parquet")
            pq.write_table(pa.table({"m": pa.array([], type=pa.struct([("k", pa.string())]))}), di / "b.parquet")
            with self.assertRaises(ValueError):
                ParquetFormatter(str(di), text_keys=[]).load_dataset(num_proc=1)

    def test_nonempty_directory_fast_path_no_rescan_and_deterministic_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            for idx, src in ((2, "c"), (0, "a"), (1, "b")):
                pq.write_table(
                    pa.table({"text": [src], "meta": [{"src": src, "n": idx}]}), d / f"part-{idx:02d}.parquet"
                )
            with patch(
                "data_juicer.format.parquet_formatter.pq.ParquetFile", wraps=pq.ParquetFile, create=True
            ) as spy_pf:
                ds = ParquetFormatter(str(d)).load_dataset(num_proc=1)
            self.assertEqual(
                (spy_pf.call_count, ds["text"], [m["n"] for m in ds["meta"]]), (0, ["a", "b", "c"], [0, 1, 2])
            )


if __name__ == "__main__":
    unittest.main()
