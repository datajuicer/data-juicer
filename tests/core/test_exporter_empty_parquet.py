import json
import pathlib
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import datasets as hf
import pyarrow.parquet as pq

from data_juicer.core.data import NestedDataset
from data_juicer.core.exporter import Exporter
from data_juicer.format.parquet_formatter import ParquetFormatter
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ExporterEmptyParquetTest(DataJuicerTestCaseBase):
    """Preserve the schema of an empty filtered or materialized Parquet shard."""

    def test_sharded_empty_parquet_preserves_schema_stats_and_artifacts(self):
        features = hf.Features(
            {"text": hf.Value("string"), "score": hf.Value("int64"), Fields.stats: {"len": hf.Value("int64")}}
        )
        ds = NestedDataset.from_dict({"text": ["a"], "score": [1], Fields.stats: [{"len": 1}]}, features=features)
        empty_filtered = ds.filter(lambda r: False)
        empty_backing = NestedDataset.from_dict({k: [] for k in features}, features=features)

        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            d1, d2 = p / "drop_stats", p / "keep_stats"
            exp1 = Exporter(str(d1 / "res.parquet"), export_shard_size=1 << 20, num_proc=1, export_stats=True)
            with patch.object(exp1, "_encrypt_local_file") as mock_enc:
                exp1._fernet, exp1.encrypt_before_export = MagicMock(), True
                exp1.export(empty_filtered)
            shard1 = d1 / "res-00-of-01.parquet"
            self.assertEqual(pq.ParquetFile(shard1).metadata.num_rows, 0)
            enc_paths = [c.args[0] for c in mock_enc.call_args_list]
            self.assertIn(str(shard1), enc_paths)
            self.assertIn(str(d1 / "res_stats.jsonl"), enc_paths)
            self.assertIn({"kind": "output", "path": str(shard1)}, exp1.artifacts)
            self.assertEqual(
                ParquetFormatter(str(d1)).load_dataset(num_proc=1).features,
                hf.Features({"text": hf.Value("string"), "score": hf.Value("int64")}),
            )

            exp2 = Exporter(
                str(d2 / "res.parquet"),
                export_shard_size=1 << 20,
                num_proc=1,
                export_stats=False,
                keep_stats_in_res_ds=True,
            )
            exp2.export(empty_backing)
            reloaded2 = ParquetFormatter(str(d2)).load_dataset(num_proc=1)
            self.assertEqual((len(reloaded2), reloaded2.features), (0, features))


if __name__ == "__main__":
    unittest.main()
