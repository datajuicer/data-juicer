import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

from data_juicer.utils import scored_shard_manifest
from data_juicer.utils.constant import Fields


class ScoredShardManifestTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.output = self.root / "manifests" / "scores.json"

    def write_scored_shard(self, name, rows):
        path = self.root / name
        pq.write_table(
            pa.Table.from_pylist([{"id": index, Fields.stats: {"hits": index}} for index in range(rows)]), path
        )
        return path

    def test_manifest_preserves_input_order_and_commits_file_receipts(self):
        first = self.write_scored_shard("z-first.parquet", 2)
        second = self.write_scored_shard("a-second.parquet", 3)

        self.assertEqual(scored_shard_manifest.write_shard_manifest([first, second], self.output), 2)
        expected = [
            {"path": f"../{path.name}", "rows": rows, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
            for path, rows in ((first, 2), (second, 3))
        ]
        self.assertEqual(json.loads(self.output.read_text(encoding="utf-8")), {"version": 1, "shards": expected})

    def test_rejects_duplicate_and_non_scored_inputs(self):
        scored = self.write_scored_shard("scores.parquet", 1)
        unscored = self.root / "unscored.parquet"
        pq.write_table(pa.table({"id": [0], Fields.stats: ["wrong type"]}), unscored)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            scored_shard_manifest.write_shard_manifest([scored, scored], self.output)
        with self.assertRaisesRegex(ValueError, "struct in scored shard"):
            scored_shard_manifest.write_shard_manifest([scored, unscored], self.output)
        self.assertFalse(self.output.exists())

    def test_changed_shard_leaves_existing_manifest_intact(self):
        scored = self.write_scored_shard("scores.parquet", 1)
        scored_shard_manifest.write_shard_manifest([scored], self.output)
        previous = self.output.read_bytes()
        receipt = scored_shard_manifest.shard_receipt

        def read_then_change(path):
            result = receipt(path)
            self.write_scored_shard(path.name, 5)
            return result

        with patch.object(scored_shard_manifest, "shard_receipt", side_effect=read_then_change):
            with self.assertRaisesRegex(ValueError, "changed while writing manifest"):
                scored_shard_manifest.write_shard_manifest([scored], self.output)
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_failed_replacement_discards_unpublished_shards(self):
        first = self.write_scored_shard("first.parquet", 1)
        second = self.write_scored_shard("second.parquet", 2)
        scored_shard_manifest.write_shard_manifest([first], self.output)
        previous = self.output.read_bytes()

        with patch.object(scored_shard_manifest.os, "replace", side_effect=PermissionError("Manifest is locked")):
            with self.assertRaisesRegex(PermissionError, "Manifest is locked"):
                scored_shard_manifest.write_shard_manifest([second], self.output, discard_unpublished=second.unlink)

        self.assertTrue(first.is_file())
        self.assertFalse(second.exists())
        self.assertEqual(self.output.read_bytes(), previous)
        self.assertEqual(list(self.output.parent.iterdir()), [self.output])

    def test_interrupt_after_replacement_preserves_published_shards(self):
        scored = self.write_scored_shard("scores.parquet", 1)
        replace = scored_shard_manifest.os.replace
        discard = Mock(side_effect=scored.unlink)

        def replace_then_interrupt(source, destination):
            replace(source, destination)
            raise KeyboardInterrupt

        with patch.object(scored_shard_manifest.os, "replace", side_effect=replace_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                scored_shard_manifest.write_shard_manifest([scored], self.output, discard_unpublished=discard)

        discard.assert_not_called()
        record = json.loads(self.output.read_bytes())["shards"][0]
        self.assertEqual(
            scored_shard_manifest.shard_receipt(self.output.parent / record["path"]), (record["rows"], record["sha256"])
        )
