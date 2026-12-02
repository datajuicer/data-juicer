from datetime import date, datetime, timezone

import json
import os
import shutil
import tempfile
import unittest
import jsonlines as jl
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pyarrow.parquet as pq
from datasets import Dataset
from cryptography.fernet import Fernet

from data_juicer.core import Exporter
from data_juicer.core import exporter as exporter_module
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.file_utils import add_suffix_to_filename

class ExporterTest(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()
        self.work_dir = 'tmp/test_exporter/'
        os.makedirs(self.work_dir, exist_ok=True)

        self.test_data = Dataset.from_list([
            {
                'text': 'text 1',
                Fields.stats: {
                    'a': 1,
                    'b': 2
                },
                Fields.meta: {
                    'c': 'tag1'
                },
                HashKeys.hash: 'hash1'
            },
            {
                'text': 'text 2',
                Fields.stats: {
                    'a': 3,
                    'b': 4
                },
                Fields.meta: {
                    'c': 'tag2'
                },
                HashKeys.hash: 'hash2'
            },
            {
                'text': 'text 3',
                Fields.stats: {
                    'a': 5,
                    'b': 6
                },
                Fields.meta: {
                    'c': 'tag3'
                },
                HashKeys.hash: 'hash3'
            },
        ])

    def tearDown(self):
        super().tearDown()
        if os.path.exists(self.work_dir):
            os.system(f'rm -rf {self.work_dir}')

    def test_normal_function(self):
        export_path = os.path.join(self.work_dir, 'normal', 'test.jsonl')
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=0,
            export_in_parallel=True,
            num_proc=1,
            export_ds=True,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            export_stats=True,
        )
        exporter.export(self.test_data)

        # check exported files
        self.assertTrue(os.path.exists(export_path))
        self.assertTrue(os.path.exists(add_suffix_to_filename(export_path, '_stats')))

    def test_stats_file_when_path_does_not_end_with_suffix(self):
        # export_type given for a path without that extension, and an
        # upper-case extension: the stats must not land on the export path
        for name, export_type in [('result', 'jsonl'), ('result.JSONL', None)]:
            with self.subTest(name=name):
                export_dir = os.path.join(self.work_dir, 'stats_path', name.replace('.', '_'))
                export_path = os.path.join(export_dir, name)
                exporter = Exporter(
                    export_path=export_path,
                    export_type=export_type,
                    num_proc=1,
                    keep_stats_in_res_ds=False,
                    export_stats=True,
                )
                exporter.export(self.test_data)

                stats_path = os.path.join(export_dir, 'result_stats.jsonl')
                self.assertTrue(os.path.exists(stats_path))
                with jl.open(stats_path) as reader:
                    self.assertEqual([row[Fields.stats]['a'] for row in reader], [1, 3, 5])
                with jl.open(export_path) as reader:
                    self.assertEqual([row['text'] for row in reader], ['text 1', 'text 2', 'text 3'])

    def test_different_shard_size(self):
        export_path = os.path.join(self.work_dir, 'shard_size', 'test.json')
        # bytes
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=0,
        )
        self.assertIn('Bytes', exporter.max_shard_size_str)

        # KiB
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=2 * 2 ** 10,
        )
        self.assertIn('KiB', exporter.max_shard_size_str)

        # MiB
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=2 * 2 ** 20,
        )
        self.assertIn('MiB', exporter.max_shard_size_str)

        # GiB
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=2 * 2 ** 30,
        )
        self.assertIn('GiB', exporter.max_shard_size_str)

        # TiB
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=2 * 2 ** 40,
        )
        self.assertIn('TiB', exporter.max_shard_size_str)

        # more --> TiB
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=2 * 2 ** 50,
        )
        self.assertIn('TiB', exporter.max_shard_size_str)

    def test_supported_suffix(self):
        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'json', 'test.json'),
        )
        self.assertEqual('json', exporter.suffix)
        exporter.export(self.test_data)
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'json', 'test.json')))
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'json', 'test_stats.jsonl')))

        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'jsonl', 'test.jsonl'),
        )
        self.assertEqual('jsonl', exporter.suffix)
        exporter.export(self.test_data)
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'jsonl', 'test.jsonl')))
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'jsonl', 'test_stats.jsonl')))

        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'parquet', 'test.parquet'),
        )
        self.assertEqual('parquet', exporter.suffix)
        exporter.export(self.test_data)
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'parquet', 'test.parquet')))
        self.assertTrue(os.path.exists(os.path.join(self.work_dir, 'parquet', 'test_stats.jsonl')))

        with self.assertRaises(NotImplementedError):
            Exporter(
                export_path=os.path.join(self.work_dir, 'txt', 'test.txt'),
            )

    def test_export_shards_keep_dotted_file_name(self):
        # two exports whose names differ only after the first dot
        export_dir = os.path.join(self.work_dir, 'shards_dotted')
        datasets = {
            'result.v1.jsonl': self.test_data,
            'result.v2.jsonl': self.test_data.select([0]),
        }
        for name, data in datasets.items():
            Exporter(
                export_path=os.path.join(export_dir, name),
                export_shard_size=1024,
                num_proc=1,
                export_stats=False,
            ).export(data)

        for name, data in datasets.items():
            shard_path = add_suffix_to_filename(os.path.join(export_dir, name), '-00-of-01')
            self.assertTrue(os.path.exists(shard_path))
            with jl.open(shard_path) as reader:
                self.assertEqual(len(list(reader)), len(data))

    def test_export_multiple_shards(self):
        export_path = os.path.join(self.work_dir, 'shards', 'test.jsonl')
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=1024,
            export_in_parallel=True,
            num_proc=1,
            export_ds=True,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            export_stats=True,
        )
        exporter.export(self.test_data)

        # check exported files
        self.assertTrue(os.path.exists(add_suffix_to_filename(export_path, '-00-of-01')))
        self.assertTrue(os.path.exists(add_suffix_to_filename(export_path, '_stats')))

    def test_export_multiple_shards_raises_shard_write_error(self):
        # bytes values are not JSON serializable, so writing any shard fails
        data = Dataset.from_list([{'text': f'text {i}', 'raw': b'\x00\x01'} for i in range(20)])
        export_path = os.path.join(self.work_dir, 'shards_error', 'test.jsonl')

        single = Exporter(export_path=export_path, export_shard_size=0, num_proc=1, export_stats=False)
        with self.assertRaises(TypeError):
            single.export(data)

        sharded = Exporter(export_path=export_path, export_shard_size=128, num_proc=1, export_stats=False)
        with self.assertRaises(TypeError):
            sharded.export(data)

    def test_export_compute_stats(self):
        export_path = os.path.join(self.work_dir, 'stats', 'res.jsonl')
        exporter = Exporter(
            export_path=export_path,
        )
        exporter.export_compute_stats(self.test_data, export_path)

        self.assertTrue(os.path.exists(export_path))
        self.assertFalse(os.path.exists(add_suffix_to_filename(export_path, '_stats')))


class ExporterEncryptTest(DataJuicerTestCaseBase):
    """Tests for the encrypt_before_export feature of Exporter."""

    def setUp(self):
        super().setUp()
        self.work_dir = 'tmp/test_exporter_encrypt/'
        os.makedirs(self.work_dir, exist_ok=True)
        self.key = Fernet.generate_key()
        self.fernet = Fernet(self.key)
        self.test_data = Dataset.from_list([
            {'text': 'hello', Fields.stats: {'score': 1}},
            {'text': 'world', Fields.stats: {'score': 2}},
        ])

    def tearDown(self):
        super().tearDown()
        if os.path.exists(self.work_dir):
            os.system(f'rm -rf {self.work_dir}')

    def _write_key_file(self):
        key_file = os.path.join(self.work_dir, 'test.key')
        with open(key_file, 'wb') as f:
            f.write(self.key)
        return key_file

    # ------------------------------------------------------------------
    # __init__ parameter handling
    # ------------------------------------------------------------------

    def test_encrypt_flag_disabled_by_default(self):
        os.makedirs(os.path.join(self.work_dir, 'default'), exist_ok=True)
        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'default', 'out.jsonl'),
        )
        self.assertFalse(exporter.encrypt_before_export)
        self.assertIsNone(exporter._fernet)

    def test_encrypt_flag_enabled_with_key_file(self):
        key_file = self._write_key_file()
        os.makedirs(os.path.join(self.work_dir, 'enabled'), exist_ok=True)
        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'enabled', 'out.jsonl'),
            encrypt_before_export=True,
            encryption_key_path=key_file,
        )
        self.assertTrue(exporter.encrypt_before_export)
        self.assertIsNotNone(exporter._fernet)

    def test_s3_path_disables_encryption_with_warning(self):
        """S3 export_path should disable local-file encryption with a warning."""
        from loguru import logger

        key_file = self._write_key_file()
        warning_messages = []
        handler_id = logger.add(
            lambda msg: warning_messages.append(str(msg)),
            level='WARNING',
            format='{message}',
        )
        try:
            exporter = Exporter(
                export_path='s3://bucket/prefix/out.jsonl',
                encrypt_before_export=True,
                encryption_key_path=key_file,
            )
        finally:
            logger.remove(handler_id)

        self.assertFalse(exporter.encrypt_before_export)
        self.assertTrue(
            len(warning_messages) > 0,
            'Expected a loguru WARNING about S3 path skipping encryption',
        )

    @patch("fsspec.implementations.arrow.ArrowFSWrapper")
    @patch("data_juicer.utils.hdfs_utils.create_pyarrow_hdfs_filesystem")
    def test_hdfs_path_disables_encryption_with_warning(self, mock_create_hdfs_fs, mock_arrow_wrapper):
        """HDFS export_path should disable local-file encryption with a warning."""
        from loguru import logger

        key_file = self._write_key_file()
        warning_messages = []
        handler_id = logger.add(
            lambda msg: warning_messages.append(str(msg)),
            level='WARNING',
            format='{message}',
        )
        try:
            exporter = Exporter(
                export_path='hdfs://namenode:8020/user/data/out.jsonl',
                encrypt_before_export=True,
                encryption_key_path=key_file,
            )
        finally:
            logger.remove(handler_id)

        self.assertFalse(exporter.encrypt_before_export)
        self.assertTrue(
            len(warning_messages) > 0,
            'Expected a loguru WARNING about HDFS path skipping encryption',
        )


    # ------------------------------------------------------------------
    # _encrypt_local_file helper
    # ------------------------------------------------------------------

    def test_encrypt_local_file_encrypts_in_place(self):
        key_file = self._write_key_file()
        os.makedirs(os.path.join(self.work_dir, 'inplace'), exist_ok=True)
        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'inplace', 'out.jsonl'),
            encrypt_before_export=True,
            encryption_key_path=key_file,
        )
        plain_path = os.path.join(self.work_dir, 'plain.txt')
        plaintext = b'plaintext content'
        with open(plain_path, 'wb') as f:
            f.write(plaintext)

        exporter._encrypt_local_file(plain_path)

        with open(plain_path, 'rb') as f:
            content = f.read()
        # File must have been overwritten with ciphertext
        self.assertNotEqual(content, plaintext)
        self.assertEqual(self.fernet.decrypt(content), plaintext)

    def test_encrypt_local_file_noop_when_disabled(self):
        os.makedirs(os.path.join(self.work_dir, 'noop'), exist_ok=True)
        exporter = Exporter(
            export_path=os.path.join(self.work_dir, 'noop', 'out.jsonl'),
            encrypt_before_export=False,
        )
        plain_path = os.path.join(self.work_dir, 'plain.txt')
        plaintext = b'untouched'
        with open(plain_path, 'wb') as f:
            f.write(plaintext)

        exporter._encrypt_local_file(plain_path)

        with open(plain_path, 'rb') as f:
            self.assertEqual(f.read(), plaintext)

    # ------------------------------------------------------------------
    # Full export round-trip
    # ------------------------------------------------------------------

    def test_export_single_file_is_encrypted(self):
        key_file = self._write_key_file()
        export_path = os.path.join(self.work_dir, 'enc', 'out.jsonl')
        os.makedirs(os.path.dirname(export_path), exist_ok=True)
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=0,
            export_in_parallel=False,
            num_proc=1,
            export_ds=True,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            export_stats=False,
            encrypt_before_export=True,
            encryption_key_path=key_file,
        )
        exporter.export(self.test_data)

        self.assertTrue(os.path.exists(export_path))
        with open(export_path, 'rb') as f:
            raw = f.read()
        # Must not be plaintext JSON
        self.assertFalse(raw.lstrip().startswith(b'{'))
        # Must be decryptable
        decrypted = self.fernet.decrypt(raw)
        self.assertIn(b'hello', decrypted)

    def test_export_stats_file_is_encrypted(self):
        key_file = self._write_key_file()
        export_path = os.path.join(self.work_dir, 'enc_stats', 'out.jsonl')
        os.makedirs(os.path.dirname(export_path), exist_ok=True)
        exporter = Exporter(
            export_path=export_path,
            export_shard_size=0,
            export_in_parallel=False,
            num_proc=1,
            export_ds=True,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            export_stats=True,
            encrypt_before_export=True,
            encryption_key_path=key_file,
        )
        exporter.export(self.test_data)

        # stats file naming rule: replace ".jsonl" with "_stats.jsonl"
        stats_path = export_path.replace('.jsonl', '_stats.jsonl')
        self.assertTrue(os.path.exists(stats_path))
        with open(stats_path, 'rb') as f:
            raw = f.read()
        # Stats file must be encrypted
        self.assertFalse(raw.lstrip().startswith(b'{'))
        self.fernet.decrypt(raw)  # must not raise


class CoreExporterFileTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp(prefix="dj_exporter_file_")
        self.Exporter = exporter_module.Exporter
        self.Fields = exporter_module.Fields
        self.HashKeys = exporter_module.HashKeys
        self.dataset = Dataset.from_list([
            {
                "text": "text 1",
                self.Fields.stats: {"score": 1},
                self.Fields.meta: {"source": "a"},
                self.HashKeys.hash: "h1",
            },
            {
                "text": "text 2",
                self.Fields.stats: {"score": 2},
                self.Fields.meta: {"source": "b"},
                self.HashKeys.hash: "h2",
            },
            {
                "text": "text 3",
                self.Fields.stats: {"score": 3},
                self.Fields.meta: {"source": "c"},
                self.HashKeys.hash: "h3",
            },
        ])

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        super().tearDown()

    def test_filter_stats_use_their_own_format(self):
        root = Path(self.tmp_dir)
        retained = root / "retained.jsonl"
        exporter = self.Exporter(export_path=str(retained), export_stats=False)
        parquet = root / "scored.PARQUET"
        exporter.export_compute_stats(self.dataset, parquet)
        table = pq.read_table(parquet)
        self.assertEqual(table[self.Fields.stats].to_pylist(), [{"score": 1}, {"score": 2}, {"score": 3}])

        exporter.export(self.dataset)
        records = [json.loads(line) for line in retained.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(records, [{"text": "text 1"}, {"text": "text 2"}, {"text": "text 3"}])

        parquet_exporter = self.Exporter(export_path=str(root / "retained.parquet"), export_stats=False)
        stats_json = root / "scores.jsonl"
        parquet_exporter.export_compute_stats(self.dataset, stats_json)
        rows = [json.loads(line) for line in stats_json.read_text(encoding="utf-8").splitlines()]
        self.assertEqual([row[self.Fields.stats]["score"] for row in rows], [1, 2, 3])
        default = root / "extensionless"
        parquet_exporter.export_compute_stats(self.dataset, default)
        self.assertTrue(pq.read_table(default).equals(table))

    def test_filter_stats_publish_only_after_successful_parquet_write(self):
        root = Path(self.tmp_dir) / "nested"
        scores = root / "scores.parquet"
        retained = root / "retained.parquet"
        exporter = self.Exporter(export_path=str(retained), export_stats=False)
        exporter.export_compute_stats(self.dataset, scores)
        original = scores.read_bytes()
        write_parquet = self.Exporter.to_parquet

        def fail_after_partial_write(dataset, path, **options):
            write_parquet(dataset.select([0]), path, **options)
            self.assertEqual(scores.read_bytes(), original)
            raise OSError("injected Parquet write failure")

        with patch.object(self.Exporter, "to_parquet", side_effect=fail_after_partial_write):
            with self.assertRaisesRegex(OSError, "injected Parquet write failure"):
                exporter.export_compute_stats(self.dataset.select([1, 2]), scores)

        self.assertEqual(scores.read_bytes(), original)
        self.assertEqual(list(root.iterdir()), [scores])
        self.assertFalse(exporter.keep_stats_in_res_ds)
        exporter.export_compute_stats(self.dataset.select([1, 2]), scores)
        published = pq.read_table(scores)
        self.assertEqual(published[self.Fields.stats].to_pylist(), [{"score": 2}, {"score": 3}])
        exporter.export(self.dataset)
        self.assertNotIn(self.Fields.stats, pq.read_schema(retained).names)

    def test_filter_stats_keep_previous_export_if_encryption_fails(self):
        root = Path(self.tmp_dir)
        key = Fernet.generate_key()
        key_file = root / "export.key"
        key_file.write_bytes(key)
        scores = root / "scores.jsonl"
        saved_exporter = self.Exporter(
            export_path=str(scores), encrypt_before_export=True, encryption_key_path=str(key_file)
        )
        saved_exporter.export_compute_stats(self.dataset, scores)
        original = scores.read_bytes()

        with patch.object(saved_exporter, "_encrypt_local_file", side_effect=OSError("injected encryption failure")):
            with self.assertRaisesRegex(OSError, "injected encryption failure"):
                saved_exporter.export_compute_stats(self.dataset.select([1]), scores)

        self.assertEqual(scores.read_bytes(), original)
        self.assertEqual(set(root.iterdir()), {key_file, scores})
        self.assertEqual(len(Fernet(key).decrypt(original).splitlines()), 3)

    def test_meta_stats_json_strings_are_restored_before_export(self):
        ds = Dataset.from_dict({
            self.Fields.meta: ['{"source": "zh"}', '{"source": "en"}'],
            self.Fields.stats: ['{"score": 1}', '{"score": 2}'],
        })

        fixed = self.Exporter._ensure_meta_stats_dicts_for_export(ds)

        self.assertEqual(fixed[0][self.Fields.meta], {"source": "zh"})
        self.assertEqual(fixed[0][self.Fields.stats], {"score": 1})
        self.assertEqual(fixed[1][self.Fields.meta], {"source": "en"})
        self.assertEqual(fixed[1][self.Fields.stats], {"score": 2})

    def test_invalid_meta_stats_json_strings_are_left_unchanged(self):
        ds = Dataset.from_dict({
            self.Fields.meta: ["not-json"],
            self.Fields.stats: ["also-not-json"],
        })

        fixed = self.Exporter._ensure_meta_stats_dicts_for_export(ds)

        self.assertEqual(fixed[0][self.Fields.meta], "not-json")
        self.assertEqual(fixed[0][self.Fields.stats], "also-not-json")

    def test_structured_meta_stats_do_not_need_a_map(self):
        ds = Dataset.from_dict({
            self.Fields.meta: [{"source": "训练", "tag": '{"keep":"string"}'}, None],
            self.Fields.stats: [{"score": 1}, {"score": 2}],
        }).select([1, 0, 1])
        self.assertIs(self.Exporter._ensure_meta_stats_dicts_for_export(ds), ds)

    def test_only_string_column_is_restored_with_structured_stats(self):
        ds = Dataset.from_dict({
            self.Fields.meta: ['{"source":"训练"}', '{"source":"web"}'],
            self.Fields.stats: [{"score": 1}, {"score": 2}],
        })
        fixed = self.Exporter._ensure_meta_stats_dicts_for_export(ds)
        self.assertEqual(fixed.to_list(), [
            {self.Fields.meta: {"source": "训练"}, self.Fields.stats: {"score": 1}},
            {self.Fields.meta: {"source": "web"}, self.Fields.stats: {"score": 2}},
        ])

    def test_meta_stats_restore_is_noop_without_columns(self):
        ds = Dataset.from_list([{"text": "plain"}])

        self.assertIs(self.Exporter._ensure_meta_stats_dicts_for_export(ds), ds)

    def test_row_to_json_serializable_handles_scalars_lists_and_arrow_values(self):
        class ArrowLike:
            def as_py(self):
                return {"nested": np.int64(3)}

        class ListLike:
            def tolist(self):
                return [1, 2]

        row = {
            "scalar": np.int64(7),
            "array": ListLike(),
            "nested": [ArrowLike()],
            "date": date(2024, 1, 2),
            "datetime": datetime(2024, 1, 2, 3, 4, 5),
            "datetime_tz": datetime(2024, 1, 2, 3, 4, 5, tzinfo=timezone.utc),
        }

        self.assertEqual(
            self.Exporter._row_to_json_serializable(row),
            {
                "scalar": 7,
                "array": [1, 2],
                "nested": [{"nested": 3}],
                "date": "2024-01-02",
                "datetime": "2024-01-02T03:04:05",
                "datetime_tz": "2024-01-02T03:04:05+00:00",
            },
        )

    def test_json_jsonl_parquet_exports_and_filtered_shards(self):
        jsonl_path = os.path.join(self.tmp_dir, "out.jsonl")
        json_path = os.path.join(self.tmp_dir, "out.json")
        parquet_path = os.path.join(self.tmp_dir, "out.parquet")
        shard_path = os.path.join(self.tmp_dir, "shards", "out.jsonl")

        self.Exporter.to_jsonl(self.dataset, jsonl_path)
        self.Exporter.to_json(self.dataset, json_path, num_proc=1)
        self.Exporter.to_parquet(self.dataset, parquet_path)

        with open(jsonl_path, encoding="utf-8") as f:
            rows = [json.loads(line) for line in f]
        self.assertEqual(rows[0]["text"], "text 1")
        self.assertTrue(os.path.exists(json_path))
        self.assertTrue(os.path.exists(parquet_path))

        filtered = self.dataset.filter(lambda row: row["text"] != "text 2")
        exporter = self.Exporter(
            export_path=shard_path,
            export_shard_size=1,
            export_in_parallel=False,
            num_proc=1,
            export_ds=True,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
            export_stats=False,
        )
        exporter.export(filtered)

        shard_files = os.listdir(os.path.dirname(shard_path))
        self.assertTrue(any(name.endswith(".jsonl") for name in shard_files))


class ExporterNoSuffixTest(DataJuicerTestCaseBase):
    """Regression test: export_path without extension should give clear error."""

    def test_no_suffix_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            Exporter(export_path='s3://bucket/data/result', num_proc=1)
        self.assertIn('no file extension', str(ctx.exception))

    def test_no_suffix_local_path_raises_valueerror(self):
        with self.assertRaises(ValueError) as ctx:
            Exporter(export_path='/tmp/output/dataset', num_proc=1)
        self.assertIn('no file extension', str(ctx.exception))

    def test_valid_suffix_still_works(self):
        exp = Exporter(export_path='/tmp/output/data.jsonl', num_proc=1)
        self.assertEqual(exp.suffix, 'jsonl')

    def test_explicit_export_type_bypasses_suffix(self):
        exp = Exporter(
            export_path='s3://bucket/data/result',
            export_type='jsonl',
            num_proc=1,
        )
        self.assertEqual(exp.suffix, 'jsonl')


if __name__ == '__main__':
    unittest.main()
