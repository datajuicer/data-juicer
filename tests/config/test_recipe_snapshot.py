import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from data_juicer.config.recipe_snapshot import mapping_backups, record_mapping_recipe


class RecipeSnapshotTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        self.cfg = SimpleNamespace(
            work_dir=work,
            metadata_dir=work / "metadata",
            checkpoint_dir=work / "checkpoints",
            job_summary_file=work / "job_summary.json",
            executor_type="ray_partitioned",
            job_id="job1",
            _resume_requested=False,
        )

    def test_snapshot_takes_precedence_over_legacy_backups(self):
        document = {"job_id": "job1", "dataset_path": "语料.jsonl", "np": 2}
        snapshot, matched = record_mapping_recipe(document, self.cfg, [])
        self.assertFalse(matched)
        self.assertEqual(snapshot, self.cfg.metadata_dir / "recipe.json")
        self.assertEqual(json.loads(snapshot.read_text(encoding="utf-8")), document)
        (self.cfg.work_dir / "job_dj_config_old.json").write_text('{"np": 8}')
        backups = mapping_backups(self.cfg)
        self.assertEqual(backups, [snapshot])
        self.cfg._resume_requested = True
        resumed = {"np": 2, "dataset_path": "语料.jsonl", "resume": "job1"}
        self.assertEqual(record_mapping_recipe(resumed, self.cfg, backups), (snapshot, True))

    def test_boolean_does_not_match_integer_or_replace_snapshot(self):
        snapshot, _ = record_mapping_recipe({"value": 1}, self.cfg, [])
        original = snapshot.read_bytes()
        with self.assertRaisesRegex(ValueError, "differs"):
            record_mapping_recipe({"value": True}, self.cfg, [snapshot])
        self.cfg.executor_type = "default"
        self.assertEqual(record_mapping_recipe({"value": True}, self.cfg, [snapshot]), (snapshot, False))
        self.assertEqual(snapshot.read_bytes(), original)

    def test_partitioned_job_artifacts_prevent_adopting_a_new_recipe(self):
        self.cfg.checkpoint_dir.mkdir()
        for artifact in (
            self.cfg.job_summary_file,
            self.cfg.work_dir / "events_1.jsonl",
            self.cfg.checkpoint_dir / "1",
        ):
            with self.subTest(artifact=artifact):
                artifact.touch()
                with self.assertRaisesRegex(ValueError, "Cannot establish"):
                    record_mapping_recipe({"np": 1}, self.cfg, [])
                self.assertEqual(mapping_backups(self.cfg), [])
                artifact.unlink()

    def test_failed_serialization_leaves_no_partial_snapshot(self):
        with self.assertRaises(TypeError):
            record_mapping_recipe({"invalid": object()}, self.cfg, [])
        self.assertEqual(list(self.cfg.metadata_dir.iterdir()), [])
        snapshot, matched = record_mapping_recipe({"np": 1}, self.cfg, [])
        self.assertFalse(matched)
        self.assertEqual(mapping_backups(self.cfg), [snapshot])
