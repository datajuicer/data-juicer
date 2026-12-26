from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal

import json
import os
import pickle
import shutil
import tempfile
import unittest
import jsonlines as jl
from unittest.mock import patch

import fsspec
import numpy as np
import pyarrow as pa
from datasets import Dataset, Image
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

    def test_indexed_shards_preserve_repeated_rows_and_names(self):
        base = Dataset.from_list([{'id': i, 'text': '语料' * (i + 1)} for i in range(12)])
        data = base.select([9, 1, 7, 3, 9, 8, 5, 0, 4, 6, 4, 10])
        budget = 72
        expected_count = min(int(data.data.nbytes / budget) + 1, len(data))
        self.assertGreater(expected_count, 2)
        digits = len(str(expected_count)) + 1
        expected = [
            data.shard(num_shards=expected_count, index=index, contiguous=True).to_list()
            for index in range(expected_count)
        ]
        for workers in (1, 2):
            with self.subTest(workers=workers):
                export_dir = os.path.join(self.work_dir, f'indexed-{workers}')
                exporter = Exporter(
                    export_path=os.path.join(export_dir, 'result.v1.jsonl'),
                    export_shard_size=budget,
                    num_proc=workers,
                    export_stats=False,
                )
                exporter.export(data)
                filenames = sorted(os.listdir(export_dir))
                self.assertEqual(
                    filenames,
                    [f'result.v1-{index:0{digits}d}-of-{expected_count:0{digits}d}.jsonl'
                     for index in range(expected_count)],
                )
                for name, rows in zip(filenames, expected, strict=True):
                    with jl.open(os.path.join(export_dir, name)) as reader:
                        self.assertEqual(list(reader), rows)

    def test_spawn_snapshot_preserves_dataset_selection_and_format(self):
        data = Dataset.from_dict({'id': [1, 2, 3], 'text': ['α', 'β', 'γ']}).select([2, 1, 2])
        data = data.with_format('numpy')
        with patch.object(exporter_module, 'get_start_method', return_value='spawn'):
            with exporter_module._dataset_for_export_pool(data) as shared:
                path = shared.data.path
                self.assertTrue(os.path.isfile(path))
                restored = pickle.loads(pickle.dumps(shared))
                self.assertEqual(restored.format, data.format)
                self.assertEqual(restored.to_list(), data.to_list())
                del restored
        self.assertFalse(os.path.exists(path))

    def test_spawn_snapshot_falls_back_when_temporary_storage_is_unavailable(self):
        with patch.object(exporter_module, 'get_start_method', return_value='spawn'):
            with patch.object(exporter_module, 'TemporaryDirectory', side_effect=PermissionError):
                with exporter_module._dataset_for_export_pool(self.test_data) as shared:
                    self.assertIs(shared, self.test_data)

    def test_export_multiple_shards_raises_shard_write_error(self):
        # bytes values are not JSON serializable, so writing any shard fails
        data = Dataset.from_list([{'text': f'text {i}', 'raw': b'\x00\x01'} for i in range(20)])
        export_path = os.path.join(self.work_dir, 'shards_error', 'test.jsonl')

        single = Exporter(export_path=export_path, export_shard_size=0, num_proc=1, export_stats=False)
        with self.assertRaises(TypeError):
            single.export(data)

        for workers in (1, 2):
            with self.subTest(workers=workers):
                sharded = Exporter(export_path=export_path, export_shard_size=128, num_proc=workers, export_stats=False)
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

    def _read_json_export(self, path):
        with fsspec.open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    def test_json_export_supports_more_rows_than_one_batch(self):
        rows = [{"text": f"文本 {i}"} for i in range(2001)]
        selected = Dataset.from_list(rows).select(range(2000, -1, -1))
        path = os.path.join(self.tmp_dir, "large.json")

        self.Exporter(path, export_stats=False).export(selected)

        self.assertEqual(self._read_json_export(path), rows[::-1])

    def test_json_exports_preserve_numbers_and_timestamps(self):
        rows = [
            {
                "id": 2**53 + 1,
                "score": 1.23456789012345e-11,
                "token_ids": [2**53 + 1, None],
                "created": datetime(2024, 1, 2, 3, 4, 5, 678901),
            },
            {"id": None, "score": 0.12345678901234567, "token_ids": None, "created": None},
        ]
        expected = [dict(rows[0], created="2024-01-02T03:04:05.678901"), rows[1]]
        dataset = Dataset.from_list(rows)
        remote = f"memory://{os.path.basename(self.tmp_dir)}"
        exports = [
            (os.path.join(self.tmp_dir, "values.json"), {}),
            (f"{remote}/values.json", {"storage_options": {}}),
        ]
        for path, kwargs in exports:
            with self.subTest(path=path):
                self.Exporter.to_json(dataset, path, **kwargs)
                exported = self._read_json_export(path)
                self.assertEqual(exported, expected)
                self.assertIsInstance(exported[0]["id"], int)

    def test_json_export_keeps_stored_value_representations(self):
        dataset = Dataset(pa.table({
            "score": pa.array([float("nan"), float("inf")]),
            "price": pa.array([Decimal("1.25"), None], pa.decimal128(10, 2)),
            "payload": pa.array([b"abc", None], pa.binary()),
            "start": pa.array([time(1, 2, 3, 4), None], pa.time64("us")),
            "length": pa.array([timedelta(seconds=90), None], pa.duration("us")),
            "image": pa.array(["/missing/a.jpg", None]),
        })).cast_column("image", Image())
        path = os.path.join(self.tmp_dir, "types.json")

        self.Exporter.to_json(dataset, path)

        self.assertEqual(self._read_json_export(path), [
            {
                "score": None,
                "price": 1.25,
                "payload": "abc",
                "start": "01:02:03.000004",
                "length": 90,
                "image": {"bytes": None, "path": "/missing/a.jpg"},
            },
            dict.fromkeys(dataset.column_names),
        ])

    def test_json_export_preserves_decimal_numbers_across_batches(self):
        price = Decimal("9007199254740993.01")
        precise = Decimal("-0.0000000000000000001234567890123456789")
        dataset = Dataset(pa.table({
            "price": pa.array([None] * 1000 + [price], pa.decimal128(18, 2)),
            "meta": pa.array([None] * 1000 + [{"scores": [precise, None]}],
                             pa.struct([("scores", pa.list_(pa.decimal256(70, 37)))])),
            "label": [str(price)] * 1001,
        }))
        path = os.path.join(self.tmp_dir, "decimals.json")
        self.Exporter.to_json(dataset, path)
        with open(path, encoding="utf-8") as stream:
            rows = json.load(stream, parse_float=Decimal)
        self.assertEqual(len(rows), 1001)
        self.assertIsNone(rows[0]["price"])
        self.assertEqual(rows[-1], {
            "price": price, "meta": {"scores": [precise, None]}, "label": str(price)
        })

    def test_empty_json_export(self):
        path = os.path.join(self.tmp_dir, "empty.json")
        self.Exporter.to_json(self.dataset.select([]), path)
        self.assertEqual(self._read_json_export(path), [])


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
