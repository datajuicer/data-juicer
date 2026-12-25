import copy
import os
import os.path as osp
import shutil
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from data_juicer.utils.unittest_utils import TEST_TAG, DataJuicerTestCaseBase
from data_juicer.core.ray_exporter import RayExporter
from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.mm_utils import load_images_byte


class TestRayExporter(DataJuicerTestCaseBase):

    def setUp(self):
        """Set up test data"""
        super().setUp()

        import ray
        from data_juicer.core.data.ray_dataset import RayDataset

        cur_dir = osp.dirname(osp.abspath(__file__))
        self.tmp_dir = f'{cur_dir}/tmp/{self.__class__.__name__}/{self._testMethodName}'
        os.makedirs(self.tmp_dir, exist_ok=True)

        self.data = [
            {'text': 'hello', Fields.stats: {'score': 1}, HashKeys.hash: 'a1'},
            {'text': 'world', Fields.stats: {'score': 2}, HashKeys.hash: 'b2'},
            {'text': 'test', Fields.stats: {'score': 3}, HashKeys.hash: 'c3'}
        ]
        self.dataset = RayDataset(ray.data.from_items(self.data))

    def tearDown(self):
        """Clean up temporary outputs"""

        self.dataset = None
        if osp.exists(self.tmp_dir):
            shutil.rmtree(self.tmp_dir)

        super().tearDown()

    def _pop_raw_data_keys(self, keys):
        res = copy.deepcopy(self.data)
        for d_i in res:
            for k in keys:
                d_i.pop(k, None)

        return res

    @TEST_TAG('ray')
    def test_json_not_keep_stats_and_hashes(self):
        import ray

        out_path = osp.join(self.tmp_dir, 'outdata.json')
        ray_exporter = RayExporter(
            out_path,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False)
        ray_exporter.export(self.dataset.data)

        ds = ray.data.read_json(out_path)
        data_list = ds.take_all()

        self.assertListOfDictEqual(data_list, self._pop_raw_data_keys([Fields.stats, HashKeys.hash]))

    @TEST_TAG('ray')
    def test_jsonl_keep_stats_and_hashes(self):
        import ray

        out_path = osp.join(self.tmp_dir, 'outdata.jsonl')
        ray_exporter = RayExporter(
            out_path,
            keep_stats_in_res_ds=True,
            keep_hashes_in_res_ds=True)
        ray_exporter.export(self.dataset.data)

        ds = ray.data.read_json(out_path)
        data_list = ds.take_all()

        self.assertListOfDictEqual(data_list, self.data)

    @TEST_TAG('ray')
    def test_parquet_keep_stats(self):
        import ray

        out_path = osp.join(self.tmp_dir, 'outdata.parquet')
        ray_exporter = RayExporter(
            out_path,
            keep_stats_in_res_ds=True,
            keep_hashes_in_res_ds=False)
        ray_exporter.export(self.dataset.data)

        ds = ray.data.read_parquet(out_path)
        data_list = ds.take_all()

        self.assertListEqual(data_list, self._pop_raw_data_keys([HashKeys.hash]))

    @TEST_TAG('ray')
    def test_lance_keep_hashes(self):
        import ray

        out_path = osp.join(self.tmp_dir, 'outdata.lance')
        ray_exporter = RayExporter(
            out_path,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=True)
        ray_exporter.export(self.dataset.data)

        ds = ray.data.read_lance(out_path)
        data_list = ds.take_all()

        self.assertListOfDictEqual(data_list, self._pop_raw_data_keys([Fields.stats]))

    @TEST_TAG('ray')
    def test_webdataset_multi_images(self):
        import io
        from PIL import Image
        import ray
        from data_juicer.core.data.ray_dataset import RayDataset

        data_dir = osp.abspath(osp.join(osp.dirname(osp.realpath(__file__)), '..', 'ops', 'data'))
        img1_path = osp.join(data_dir, 'img1.png')
        img2_path = osp.join(data_dir, 'img2.jpg')
        img3_path = osp.join(data_dir, 'img3.jpg')

        data = [
            {
                'json': {
                    'text': 'hello',
                    'images': [img1_path, img2_path]
                    },
                'jpgs': load_images_byte([img1_path, img2_path])},
            {
                'json': {
                    'text': 'world',
                    'images': [img2_path, img3_path]
                    },
                'jpgs': load_images_byte([img2_path, img3_path])},
            {
                'json': {
                    'text': 'test',
                    'images': [img1_path, img2_path, img3_path]
                    },
                'jpgs': load_images_byte([img1_path, img2_path, img3_path])}
        ]
        dataset = RayDataset(ray.data.from_items(data))
        out_path = osp.join(self.tmp_dir, 'outdata.webdataset')
        ray_exporter = RayExporter(out_path)
        ray_exporter.export(dataset.data)

        ds = RayDataset.read_webdataset(out_path)
        res_list = ds.take_all()
        
        self.assertEqual(len(res_list), len(data))
        res_list.sort(key=lambda x: x['json']['text'])
        data.sort(key=lambda x: x['json']['text'])

        for i in range(len(data)):
            self.assertDictEqual(res_list[i]['json'], data[i]['json'])
            self.assertEqual(
                res_list[i]['jpgs'],
                [Image.open(io.BytesIO(v)) for v in data[i]['jpgs']]
            )

    @TEST_TAG('ray')
    def test_webdataset_multi_videos_frames_bytes(self):
        import io
        from PIL import Image
        import ray
        from data_juicer.core.data.ray_dataset import RayDataset

        data_dir = osp.abspath(osp.join(osp.dirname(osp.realpath(__file__)), '..', 'ops', 'data'))
        img1_path = osp.join(data_dir, 'img1.png')
        img2_path = osp.join(data_dir, 'img2.jpg')
        img3_path = osp.join(data_dir, 'img3.jpg')

        data = [
            {
                'json': {
                    'text': 'hello',
                    'videos': ['video1.mp4', 'video2.mp4']
                    },
                'mp4s': [
                    load_images_byte([img1_path]),  # as video1 frames bytes
                    load_images_byte([img1_path, img2_path])   # as video2 frames path
                    ]
            },
            {
                'json': {
                    'text': 'world',
                    'videos': ['video1.mp4']
                    },
                'mp4s': [
                    load_images_byte([img2_path, img3_path])  # as video1 frames
                    ]
            }
        ]
        dataset = RayDataset(ray.data.from_items(data))
        out_path = osp.join(self.tmp_dir, 'outdata.webdataset')
        ray_exporter = RayExporter(out_path, export_type='webdataset')
        ray_exporter.export(dataset.data)

        ds = RayDataset.read_webdataset(out_path)
        res_list = ds.take_all()
        
        self.assertEqual(len(res_list), len(data))
        res_list.sort(key=lambda x: x['json']['text'])
        data.sort(key=lambda x: x['json']['text'])
        
        for i in range(len(data)):
            if len(data[i]['mp4s']) > 1:
                tgt_mp4s = [[Image.open(io.BytesIO(f_i)) for f_i in v_i] for v_i in data[i]['mp4s']]
            else:
                tgt_mp4s = [Image.open(io.BytesIO(f_i)) for f_i in data[i]['mp4s'][0]]
            self.assertDictEqual(res_list[i]['json'], data[i]['json'])
            self.assertEqual(res_list[i]['mp4s'], tgt_mp4s)

    @TEST_TAG('ray')
    def test_webdataset_multi_videos_frames_path(self):
        import io
        from PIL import Image
        import ray
        from data_juicer.core.data.ray_dataset import RayDataset

        data_dir = osp.abspath(osp.join(osp.dirname(osp.realpath(__file__)), '..', 'ops', 'data'))
        img1_path = osp.join(data_dir, 'img8.jpg')
        img2_path = osp.join(data_dir, 'img9.jpg')
        img3_path = osp.join(data_dir, 'img10.jpg')

        data = [
            {
                'json': {
                    'text': 'hello',
                    'videos': ['video1.mp4', 'video2.mp4']
                    },
                'mp4s': [
                    [img1_path],  # as video1 frames path
                    [img1_path, img2_path]   # as video2 frames path
                    ]
            },
            {
                'json': {
                    'text': 'world',
                    'videos': ['video1.mp4']
                    },
                'mp4s': [
                    [img2_path, img3_path]  # as video1 frames path
                    ]
            }
        ]
        dataset = RayDataset(ray.data.from_items(data))
        out_path = osp.join(self.tmp_dir, 'outdata.webdataset')
        ray_exporter = RayExporter(out_path, export_type='webdataset')
        ray_exporter.export(dataset.data)

        ds = RayDataset.read_webdataset(out_path)
        res_list = ds.take_all()
        
        self.assertEqual(len(res_list), len(data))
        res_list.sort(key=lambda x: x['json']['text'])
        data.sort(key=lambda x: x['json']['text'])
        
        for i in range(len(data)):
            if len(data[i]['mp4s']) > 1:
                tgt_mp4s = [[Image.open(f_i, formats=['jpeg']) for f_i in v_i] for v_i in data[i]['mp4s']]
            else:
                tgt_mp4s = [Image.open(f_i, formats=['jpeg']) for f_i in data[i]['mp4s'][0]]
            self.assertDictEqual(res_list[i]['json'], data[i]['json'])
            self.assertEqual(res_list[i]['mp4s'], tgt_mp4s)

    @TEST_TAG('ray')
    def test_webdataset_multi_audios_path(self):
        import ray
        from data_juicer.core.data.ray_dataset import RayDataset
        from data_juicer.utils.mm_utils import load_audio

        data_dir = osp.abspath(osp.join(osp.dirname(osp.realpath(__file__)), '..', 'ops', 'data'))
        audio1_path = osp.join(data_dir, 'audio1.wav')
        audio2_path = osp.join(data_dir, 'audio2.wav')
        audio3_path = osp.join(data_dir, 'audio3.ogg')

        data = [
            {
                'json': {
                    'text': 'hello',
                    },
                'mp3s': [audio1_path]
            },
            {
                'json': {
                    'text': 'world',
                    },
                'mp3s': [audio2_path, audio3_path]
            }
        ]
        dataset = RayDataset(ray.data.from_items(data))
        out_path = osp.join(self.tmp_dir, 'outdata.webdataset')
        ray_exporter = RayExporter(out_path, export_type='webdataset')
        ray_exporter.export(dataset.data)

        ds = RayDataset.read_webdataset(out_path)
        res_list = ds.take_all()
        
        self.assertEqual(len(res_list), len(data))

        res_list.sort(key=lambda x: x['json']['text'])
        data.sort(key=lambda x: x['json']['text'])
        
        for i in range(len(data)):
            if len(data[i]['mp3s']) <= 1:
                mp3s_list = [res_list[i]['mp3s']]
            else:
                mp3s_list = res_list[i]['mp3s']

            tgt_mp3s = [load_audio(f_i) for f_i in data[i]['mp3s']]
            
            self.assertDictEqual(res_list[i]['json'], data[i]['json'])

            for j in range(len(mp3s_list)):
                arr, sampling_rate = mp3s_list[j]
                tgt_arr, tgt_sampling_rate = tgt_mp3s[j]
                import numpy as np
                np.testing.assert_array_equal(arr, tgt_arr)
                self.assertEqual(sampling_rate, tgt_sampling_rate)

    @TEST_TAG('ray')
    def test_lazy_dataset_export_with_shard_size(self):
        import ray

        lazy_ds = ray.data.from_items(self.data).filter(lambda row: True).map(lambda row: row)

        out_path = osp.join(self.tmp_dir, 'lazy_out.jsonl')
        ray_exporter = RayExporter(
            out_path,
            export_shard_size=1024,
            keep_stats_in_res_ds=False,
            keep_hashes_in_res_ds=False,
        )
        ray_exporter.export(lazy_ds)

        self.assertEqual(ray_exporter.export_extra_args, {})
        ds = ray.data.read_json(out_path)
        data_list = ds.take_all()
        self.assertListOfDictEqual(data_list, self._pop_raw_data_keys([Fields.stats, HashKeys.hash]))


class RayExporterEncryptTest(DataJuicerTestCaseBase):
    """Unit tests for RayExporter encryption features (no Ray dependency)."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        # Generate a fresh Fernet key for every test
        from cryptography.fernet import Fernet
        self._key = Fernet.generate_key()
        self._key_file = os.path.join(self.tmp_dir, 'test.key')
        with open(self._key_file, 'wb') as f:
            f.write(self._key)

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    # ------------------------------------------------------------------
    # __init__ – encryption flag and Fernet setup
    # ------------------------------------------------------------------

    def test_encrypt_disabled_by_default(self):
        """encrypt_before_export defaults to False; _fernet stays None."""
        exporter = RayExporter(export_path=os.path.join(self.tmp_dir, 'out.jsonl'))
        self.assertFalse(exporter.encrypt_before_export)
        self.assertIsNone(exporter._fernet)

    def test_encrypt_enabled_loads_fernet_key(self):
        """encrypt_before_export=True with a valid key file sets _fernet."""
        exporter = RayExporter(
            export_path=os.path.join(self.tmp_dir, 'out.jsonl'),
            encrypt_before_export=True,
            encryption_key_path=self._key_file,
        )
        self.assertTrue(exporter.encrypt_before_export)
        self.assertIsNotNone(exporter._fernet)

    @patch("data_juicer.utils.s3_utils.create_pyarrow_s3_filesystem")
    def test_s3_path_disables_encryption_with_warning(self, mock_create_s3_fs):
        """S3 export path silently disables local-file encryption."""
        warnings_seen = []
        from loguru import logger as _logger
        handler_id = _logger.add(
            lambda msg: warnings_seen.append(str(msg)),
            level='WARNING',
            format='{message}',
        )
        try:
            exporter = RayExporter(
                export_path='s3://some-bucket/out.jsonl',
                encrypt_before_export=True,
                encryption_key_path=self._key_file,
            )
        finally:
            _logger.remove(handler_id)
        self.assertFalse(exporter.encrypt_before_export)
        self.assertTrue(
            any('encrypt_before_export' in str(w) and 's3' in str(w).lower()
                for w in warnings_seen),
            'Expected warning about S3 + encrypt_before_export not found',
        )

    @patch("data_juicer.utils.hdfs_utils.create_pyarrow_hdfs_filesystem")
    def test_hdfs_path_disables_encryption_with_warning(self, mock_create_hdfs_fs):
        """HDFS export path silently disables local-file encryption."""
        warnings_seen = []
        from loguru import logger as _logger
        handler_id = _logger.add(
            lambda msg: warnings_seen.append(str(msg)),
            level='WARNING',
            format='{message}',
        )
        try:
            exporter = RayExporter(
                export_path='hdfs://namenode:8020/user/data/out.jsonl',
                encrypt_before_export=True,
                encryption_key_path=self._key_file,
            )
        finally:
            _logger.remove(handler_id)
        self.assertFalse(exporter.encrypt_before_export)
        self.assertTrue(
            any('encrypt_before_export' in str(w) for w in warnings_seen),
            'Expected warning about HDFS + encrypt_before_export not found',
        )

    @patch("data_juicer.utils.hdfs_utils.create_pyarrow_hdfs_filesystem")
    @patch("data_juicer.core.ray_exporter.is_remote_path")
    def test_hdfs_path_skips_local_makedirs(self, mock_is_remote, mock_create_hdfs_fs):
        """HDFS export_path should skip local os.makedirs via is_remote_path."""
        mock_is_remote.return_value = True

        exporter = RayExporter(
            export_path='hdfs://namenode:8020/user/data',
            export_type='jsonl',
        )

        mock_dataset = MagicMock()
        mock_dataset.columns.return_value = ['text']
        mock_dataset.count.return_value = 1
        mock_dataset.size_bytes.return_value = 50
        mock_dataset.drop_columns.return_value = mock_dataset

        with patch.object(RayExporter, '_router') as mock_router:
            mock_write = MagicMock(return_value=None)
            mock_router.return_value = {'jsonl': mock_write}
            with patch("data_juicer.core.ray_exporter.os.makedirs") as mock_makedirs:
                exporter._export_impl(mock_dataset, 'hdfs://namenode:8020/user/data')

        # os.makedirs should NOT be called because is_remote_path returned True
        mock_makedirs.assert_not_called()

    @patch("data_juicer.core.ray_exporter.os.makedirs")
    @patch("data_juicer.core.ray_exporter.create_filesystem_for_path")
    def test_empty_remote_export_uses_configured_writer(self, mock_create_filesystem, mock_makedirs):
        from unittest.mock import sentinel

        mock_create_filesystem.return_value = sentinel.filesystem, {}
        dataset = MagicMock()
        dataset.columns.return_value = None
        dataset.count.return_value = 0
        for path, writer_path in (
            ("s3://bucket/output.parquet", "s3://bucket/output.parquet"),
            ("hdfs://namenode:8020/output.parquet", "/output.parquet"),
        ):
            with self.subTest(path=path):
                dataset.write_parquet.reset_mock()
                exporter = RayExporter(path, export_shard_size=1024)
                exporter.export(dataset)
                dataset.write_parquet.assert_called_once_with(writer_path, filesystem=sentinel.filesystem)
        mock_makedirs.assert_not_called()


    # ------------------------------------------------------------------
    # _export_impl – encrypt_file called for each file in the output dir
    # ------------------------------------------------------------------

    def test_export_impl_encrypts_output_files(self):
        """After _export_impl, all files inside the output dir are encrypted."""
        from cryptography.fernet import Fernet
        from data_juicer.utils.encryption_utils import decrypt_file_to_bytes

        export_dir = os.path.join(self.tmp_dir, 'export_out')
        exporter = RayExporter(
            export_path=export_dir,
            export_type='jsonl',
            encrypt_before_export=True,
            encryption_key_path=self._key_file,
        )

        # Write two plain-text sentinel files to simulate Ray output
        os.makedirs(export_dir, exist_ok=True)
        sentinel = b'{"text": "hello"}\n'
        for fname in ('part-0.jsonl', 'part-1.jsonl'):
            fpath = os.path.join(export_dir, fname)
            with open(fpath, 'wb') as f:
                f.write(sentinel)

        # Mock the underlying Ray write call so _export_impl only runs
        # the post-write encryption step
        mock_dataset = MagicMock()
        mock_dataset.columns.return_value = ['text']
        mock_dataset.count.return_value = 2
        mock_dataset.size_bytes.return_value = 100
        mock_dataset.drop_columns.return_value = mock_dataset

        with patch.object(RayExporter, '_router') as mock_router:
            mock_write = MagicMock(return_value=None)
            mock_router.return_value = {'jsonl': mock_write}
            exporter._export_impl(mock_dataset, export_dir)

        # Verify every file is now encrypted (not plain text any more)
        fernet = Fernet(self._key)
        for fname in ('part-0.jsonl', 'part-1.jsonl'):
            fpath = os.path.join(export_dir, fname)
            raw = open(fpath, 'rb').read()
            self.assertNotEqual(raw, sentinel,
                                f'{fname} should have been encrypted')
            # Must be decryptable with the same key
            decrypted = decrypt_file_to_bytes(fpath, fernet)
            self.assertEqual(decrypted, sentinel)

    def test_export_impl_skips_encryption_when_disabled(self):
        """When encrypt_before_export=False, files are left as-is."""
        export_dir = os.path.join(self.tmp_dir, 'plain_out')
        exporter = RayExporter(
            export_path=export_dir,
            export_type='jsonl',
            encrypt_before_export=False,
        )

        os.makedirs(export_dir, exist_ok=True)
        sentinel = b'{"text": "world"}\n'
        fpath = os.path.join(export_dir, 'part-0.jsonl')
        with open(fpath, 'wb') as f:
            f.write(sentinel)

        mock_dataset = MagicMock()
        mock_dataset.columns.return_value = ['text']
        mock_dataset.count.return_value = 1
        mock_dataset.size_bytes.return_value = 50
        mock_dataset.drop_columns.return_value = mock_dataset

        with patch.object(RayExporter, '_router') as mock_router:
            mock_write = MagicMock(return_value=None)
            mock_router.return_value = {'jsonl': mock_write}
            exporter._export_impl(mock_dataset, export_dir)

        self.assertEqual(open(fpath, 'rb').read(), sentinel,
                         'File should not be modified when encryption is off')


class RayExporterEdgeCaseTest(DataJuicerTestCaseBase):
    """Unit tests for RayExporter lazy sizing, extra_args isolation, and edge cases."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def _capture_warnings(self):
        from loguru import logger as _logger

        warnings_seen = []
        handler_id = _logger.add(
            lambda msg: warnings_seen.append(str(msg)),
            level='WARNING',
            format='{message}',
        )
        return _logger, handler_id, warnings_seen

    def test_lazy_dataset_materializes_for_shard_size(self):
        out_path = os.path.join(self.tmp_dir, 'out.jsonl')
        exporter = RayExporter(out_path, export_shard_size=1000)

        materialized_ds = MagicMock()
        materialized_ds.size_bytes.return_value = 2500
        materialized_ds.count.return_value = 10

        lazy_ds = MagicMock()
        lazy_ds.columns.return_value = ['text']
        lazy_ds.size_bytes.return_value = None
        lazy_ds.materialize.return_value = materialized_ds

        exporter.export(lazy_ds)

        lazy_ds.materialize.assert_called_once_with()
        lazy_ds.count.assert_not_called()
        lazy_ds.write_json.assert_not_called()
        materialized_ds.write_json.assert_called_once_with(out_path, force_ascii=False, min_rows_per_file=3)

    def test_size_bytes_none_without_materialize_skips_min_rows_per_file_with_warning(self):
        class NoMaterializeDataset:
            def __init__(self):
                self.write_kwargs = None
                self.write_path = None

            def columns(self):
                return ['text']

            def size_bytes(self):
                return None

            def count(self):
                return 10

            def write_json(self, path, **kwargs):
                self.write_path = path
                self.write_kwargs = kwargs

        out_path = os.path.join(self.tmp_dir, 'out.jsonl')
        exporter = RayExporter(out_path, export_shard_size=1000)
        dataset = NoMaterializeDataset()

        _logger, handler_id, warnings_seen = self._capture_warnings()
        try:
            exporter.export(dataset)
        finally:
            _logger.remove(handler_id)

        self.assertEqual(dataset.write_path, out_path)
        self.assertEqual(dataset.write_kwargs, {'force_ascii': False})
        self.assertTrue(
            any('size_bytes' in w for w in warnings_seen),
            'Expected warning about size_bytes() returning None',
        )

    def test_size_bytes_none_after_materialize_skips_min_rows_per_file_with_warning(self):
        out_path = os.path.join(self.tmp_dir, 'out.jsonl')
        exporter = RayExporter(out_path, export_shard_size=1000)

        materialized_ds = MagicMock()
        materialized_ds.size_bytes.return_value = None
        materialized_ds.count.return_value = 10

        lazy_ds = MagicMock()
        lazy_ds.columns.return_value = ['text']
        lazy_ds.size_bytes.return_value = None
        lazy_ds.materialize.return_value = materialized_ds

        _logger, handler_id, warnings_seen = self._capture_warnings()
        try:
            exporter.export(lazy_ds)
        finally:
            _logger.remove(handler_id)

        lazy_ds.materialize.assert_called_once_with()
        materialized_ds.write_json.assert_called_once_with(out_path, force_ascii=False)
        self.assertTrue(
            any('size_bytes' in w for w in warnings_seen),
            'Expected warning about size_bytes() returning None',
        )

    def test_size_bytes_zero_and_rows_per_file_lower_bound(self):
        cases = (
            (0, 5, 1024, {'force_ascii': False, 'min_rows_per_file': 5}),
            (0, 0, 1024, {'force_ascii': False}),
            (100_000, 5, 100, {'force_ascii': False, 'min_rows_per_file': 1}),
        )
        for size_bytes, count, shard_size, expected_kwargs in cases:
            with self.subTest(size_bytes=size_bytes, count=count, shard_size=shard_size):
                out_path = os.path.join(self.tmp_dir, f'out_{size_bytes}_{count}.jsonl')
                exporter = RayExporter(out_path, export_shard_size=shard_size)
                dataset = MagicMock()
                dataset.columns.return_value = ['text']
                dataset.size_bytes.return_value = size_bytes
                dataset.count.return_value = count

                exporter.export(dataset)

                dataset.materialize.assert_not_called()
                dataset.write_json.assert_called_once_with(out_path, **expected_kwargs)

    def test_export_extra_args_not_mutated_across_calls(self):
        from unittest.mock import sentinel

        out_path = os.path.join(self.tmp_dir, 'out.jsonl')
        exporter = RayExporter(out_path, export_shard_size=1000, custom_arg='keep')

        first_ds = MagicMock()
        first_ds.columns.return_value = ['text']
        first_ds.size_bytes.return_value = 2500
        first_ds.count.return_value = 10
        exporter.export(first_ds)
        first_ds.write_json.assert_called_once_with(
            out_path, force_ascii=False, custom_arg='keep', min_rows_per_file=3
        )
        self.assertEqual(exporter.export_extra_args, {'custom_arg': 'keep'})

        second_ds = MagicMock()
        second_ds.columns.return_value = ['text']
        second_ds.size_bytes.return_value = 0
        second_ds.count.return_value = 0
        exporter.export(second_ds)
        second_ds.write_json.assert_called_once_with(out_path, force_ascii=False, custom_arg='keep')
        self.assertEqual(exporter.export_extra_args, {'custom_arg': 'keep'})

        for path, writer_path in (
            ('s3://bucket/out.parquet', 's3://bucket/out.parquet'),
            ('hdfs://namenode:8020/out.parquet', '/out.parquet'),
        ):
            with self.subTest(path=path):
                with patch('data_juicer.core.ray_exporter.create_filesystem_for_path') as mock_create_fs:
                    mock_create_fs.return_value = sentinel.filesystem, {'custom_arg': 'keep'}
                    remote_exporter = RayExporter(path, export_shard_size=1000, custom_arg='keep')

                remote_ds = MagicMock()
                remote_ds.columns.return_value = ['text']
                remote_ds.size_bytes.return_value = 2500
                remote_ds.count.return_value = 10
                remote_exporter.export(remote_ds)

                remote_ds.write_parquet.assert_called_once_with(
                    writer_path, filesystem=sentinel.filesystem, custom_arg='keep', min_rows_per_file=3
                )
                self.assertEqual(remote_exporter.export_extra_args, {'custom_arg': 'keep'})

    def test_remote_scheme_disables_encryption_with_warning(self):
        env = os.environ.copy()
        env.pop('DJ_ENCRYPTION_KEY', None)
        for path in (
            'gs://some-bucket/out.jsonl',
            'GS://SOME-BUCKET/out.jsonl',
            'https://example.com/out.jsonl',
        ):
            with self.subTest(path=path):
                _logger, handler_id, warnings_seen = self._capture_warnings()
                try:
                    with patch.dict(os.environ, env, clear=True):
                        exporter = RayExporter(export_path=path, encrypt_before_export=True)
                finally:
                    _logger.remove(handler_id)
                self.assertFalse(exporter.encrypt_before_export)
                self.assertIsNone(exporter._fernet)
                self.assertTrue(
                    any('encrypt_before_export' in w for w in warnings_seen),
                    f'Expected warning about remote encrypt_before_export for {path}',
                )

    def test_empty_local_export_directory_and_nonexistent_path(self):
        dataset = MagicMock()
        dataset.columns.return_value = None

        with self.subTest(case='existing_directory'):
            existing_dir = os.path.join(self.tmp_dir, 'existing_dir')
            os.makedirs(existing_dir)
            sentinel_file = os.path.join(existing_dir, 'keep.txt')
            with open(sentinel_file, 'w') as f:
                f.write('keep')
            exporter = RayExporter(existing_dir, export_type='jsonl')
            _logger, handler_id, warnings_seen = self._capture_warnings()
            try:
                exporter.export(dataset)
            finally:
                _logger.remove(handler_id)
            self.assertTrue(os.path.isdir(existing_dir))
            self.assertEqual(open(sentinel_file).read(), 'keep')
            self.assertTrue(any('directory' in w for w in warnings_seen))

        with self.subTest(case='nonexistent_file'):
            nonexistent_file = os.path.join(self.tmp_dir, 'nested', 'empty.jsonl')
            exporter = RayExporter(nonexistent_file)
            exporter.export(dataset)
            self.assertTrue(os.path.isfile(nonexistent_file))
            self.assertEqual(os.path.getsize(nonexistent_file), 0)

        with self.subTest(case='nonexistent_trailing_separator'):
            new_dir = os.path.join(self.tmp_dir, 'new_dir') + os.sep
            exporter = RayExporter(new_dir, export_type='jsonl')
            _logger, handler_id, warnings_seen = self._capture_warnings()
            try:
                exporter.export(dataset)
            finally:
                _logger.remove(handler_id)
            self.assertTrue(os.path.isdir(new_dir))
            self.assertTrue(any('directory' in w for w in warnings_seen))


if __name__ == '__main__':
    unittest.main()
