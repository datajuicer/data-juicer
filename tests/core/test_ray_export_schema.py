import tempfile
from pathlib import Path

import pyarrow.parquet as pq

from data_juicer.core.ray_exporter import RayExporter
from data_juicer.utils import unittest_utils
from data_juicer.utils.constant import Fields, HashKeys


class RayExportSchemaTest(unittest_utils.DataJuicerTestCaseBase):
    @unittest_utils.TEST_TAG("ray")
    def test_retained_export_uses_processed_schema_for_field_cleanup(self):
        import ray

        row = {
            "text": "retained",
            "label": "generated",
            Fields.stats: {"score": 1},
            Fields.meta: {"source": "filter"},
            HashKeys.hash: "digest",
        }
        dataset = ray.data.from_items([row])
        # The Ray worker containers share the checkout with the driver. A
        # node-local temporary directory can hide successful writes from it.
        with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent) as directory:
            for keep_stats, keep_hashes in ((False, False), (False, True), (True, False), (True, True)):
                with self.subTest(keep_stats=keep_stats, keep_hashes=keep_hashes):
                    path = (Path(directory) / f"retained-{keep_stats}-{keep_hashes}.parquet").as_posix()
                    exporter = RayExporter(path, keep_stats_in_res_ds=keep_stats, keep_hashes_in_res_ds=keep_hashes)
                    exporter.export(dataset, columns=["text"])

                    expected = {"text": "retained", "label": "generated"}
                    if keep_stats:
                        expected.update({Fields.stats: row[Fields.stats], Fields.meta: row[Fields.meta]})
                    if keep_hashes:
                        expected[HashKeys.hash] = row[HashKeys.hash]
                    self.assertEqual(pq.read_table(path).to_pylist(), [expected])
