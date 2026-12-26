import errno
import json
import os
import pathlib
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
from datasets import config, load_dataset

from data_juicer.core import NestedDataset
from data_juicer.utils import cache_utils
from data_juicer.utils.compress import (
    CacheCompressManager,
    CompressionOff,
    CompressManager,
    Compressor,
    Extractor,
    cleanup_compressed_cache_files,
    compress,
    decompress,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class CacheCompressTest(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()
        self.temp_output_path = 'tmp/test_compress/'
        self.test_data_path = self.temp_output_path + 'test.json'
        os.makedirs(self.temp_output_path, exist_ok=True)
        with open(self.test_data_path, 'w') as fout:
            json.dump([{'test_key_1': 'test_val_1'}], fout)
        self.ori_cache_dir = config.HF_DATASETS_CACHE
        config.HF_DATASETS_CACHE = self.temp_output_path

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            os.system(f'rm -rf {self.temp_output_path}')
        config.HF_DATASETS_CACHE = self.ori_cache_dir

        super().tearDown()

    def test_basic_func(self):
        cache_utils.CACHE_COMPRESS = 'zstd'
        ds = load_dataset('json', data_files=self.test_data_path, split='train')
        prev_ds = ds.map(lambda s: {'test_key_2': 'test_val_2', **s})
        curr_ds = prev_ds.map(lambda s: {'test_key_3': 'test_val_3', **s})
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # won't compress original dataset
        compress(ds, prev_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # compress previous dataset
        compress(prev_ds, curr_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertFalse(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # decompress the previous dataset
        decompress(prev_ds)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

        # clean up the compressed cache files of the previous dataset
        cleanup_compressed_cache_files(prev_ds)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

    def test_dif_compress_method(self):
        cache_utils.CACHE_COMPRESS = 'gzip'
        ds = load_dataset('json', data_files=self.test_data_path, split='train')
        prev_ds = ds.map(lambda s: {'test_key_2': 'test_val_2', **s})
        curr_ds = prev_ds.map(lambda s: {'test_key_3': 'test_val_3', **s})
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # won't compress original dataset
        compress(ds, prev_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # compress previous dataset
        compress(prev_ds, curr_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertFalse(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # decompress the previous dataset
        decompress(prev_ds)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

        # clean up the compressed cache files of the previous dataset
        cleanup_compressed_cache_files(prev_ds)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

    def test_multiprocessing(self):
        cache_utils.CACHE_COMPRESS = 'zstd'
        ds = load_dataset('json', data_files=self.test_data_path, split='train')
        prev_ds = ds.map(lambda s: {'test_key_2': 'test_val_2', **s})
        curr_ds = prev_ds.map(lambda s: {'test_key_3': 'test_val_3', **s})
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        compress(prev_ds, curr_ds, num_proc=2)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertFalse(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # decompress the previous dataset
        decompress(prev_ds, num_proc=2)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

        # clean up the compressed cache files of the previous dataset
        cleanup_compressed_cache_files(prev_ds)
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))

    def test_compression_off(self):
        cache_utils.CACHE_COMPRESS = 'lz4'
        ds = load_dataset('json', data_files=self.test_data_path, split='train')
        prev_ds = ds.map(lambda s: {'test_key_2': 'test_val_2', **s})
        curr_ds = prev_ds.map(lambda s: {'test_key_3': 'test_val_3', **s})
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # disable cache compression
        with CompressionOff():
            compress(prev_ds, curr_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
            self.assertFalse(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

        # re-enable cache compression
        compress(prev_ds, curr_ds)
        # cache files of the original dataset always exist
        for fn in ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))
        # cache files of the previous dataset are deleted
        for fn in prev_ds.cache_files:
            self.assertFalse(os.path.exists(fn['filename']))
            self.assertTrue(os.path.exists(fn['filename'] + f'.{cache_utils.CACHE_COMPRESS}'))
        # cache files of the current dataset are kept
        for fn in curr_ds.cache_files:
            self.assertTrue(os.path.exists(fn['filename']))

    def test_dataset_without_cache(self):
        prev_ds = NestedDataset.from_list([{'test_key': 'test_val'}])
        curr_ds = prev_ds.map(lambda s: {'test_key_2': 'test_val_2', **s})
        # dataset from list does not have cache files
        self.assertTrue(len(prev_ds.cache_files) == 0)
        self.assertTrue(len(curr_ds.cache_files) == 0)
        compress(prev_ds, curr_ds)
        decompress(prev_ds)
        cleanup_compressed_cache_files(prev_ds)
        self.assertTrue(len(prev_ds.cache_files) == 0)
        self.assertTrue(len(curr_ds.cache_files) == 0)


class CacheCompressManagerHelperTest(DataJuicerTestCaseBase):
    """Test helper methods of CacheCompressManager directly."""

    def setUp(self):
        super().setUp()
        from data_juicer.utils.compress import CacheCompressManager
        self.manager = CacheCompressManager(compressor_format='gzip')

    def test_get_raw_filename(self):
        raw = self.manager._get_raw_filename('cache-abc123.arrow.gzip')
        self.assertEqual(raw, 'cache-abc123.arrow')

    def test_get_raw_filename_strips_only_extension(self):
        raw = self.manager._get_raw_filename('/path/to/cache-def.arrow.gzip')
        self.assertEqual(raw, '/path/to/cache-def.arrow')

    def test_get_raw_filename_asserts_on_wrong_extension(self):
        with self.assertRaises(AssertionError):
            self.manager._get_raw_filename('cache-abc.arrow.zstd')

    def test_get_compressed_filename(self):
        compressed = self.manager._get_compressed_filename('cache-abc.arrow')
        self.assertEqual(compressed, 'cache-abc.arrow.gzip')

    def test_get_compressed_filename_with_path(self):
        compressed = self.manager._get_compressed_filename('/data/cache-x.arrow')
        self.assertEqual(compressed, '/data/cache-x.arrow.gzip')

    def test_format_cache_file_name_replaces_shard_number(self):
        name = '/data/cache-abc_00003_of_00010.arrow'
        result = self.manager.format_cache_file_name(name)
        self.assertEqual(result, '/data/cache-abc_*_of_00010.arrow')

    def test_format_cache_file_name_no_shard(self):
        name = '/data/cache-abc.arrow'
        result = self.manager.format_cache_file_name(name)
        self.assertEqual(result, '/data/cache-abc.arrow')

    def test_format_cache_file_name_none_input(self):
        result = self.manager.format_cache_file_name(None)
        self.assertIsNone(result)

    def test_format_cache_file_name_empty_string(self):
        result = self.manager.format_cache_file_name('')
        self.assertEqual(result, '')

    def test_get_cache_file_names_none_directory(self):
        result = self.manager._get_cache_file_names(None)
        self.assertEqual(result, [])

    def test_get_cache_file_names_finds_arrow_files(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create cache files
            open(os.path.join(tmpdir, 'cache-abc123.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-def456.arrow'), 'w').close()
            # Create non-cache files that should be excluded
            open(os.path.join(tmpdir, 'other-file.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-ghi.txt'), 'w').close()

            result = self.manager._get_cache_file_names(tmpdir)
            self.assertEqual(sorted(result),
                             ['cache-abc123.arrow', 'cache-def456.arrow'])

    def test_get_cache_file_names_with_fingerprint_string(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, 'cache-abc123.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-def456.arrow'), 'w').close()

            result = self.manager._get_cache_file_names(tmpdir, fingerprints='abc123')
            self.assertEqual(result, ['cache-abc123.arrow'])

    def test_get_cache_file_names_with_fingerprint_list(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, 'cache-abc123.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-def456.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-ghi789.arrow'), 'w').close()

            result = self.manager._get_cache_file_names(
                tmpdir, fingerprints=['abc123', 'ghi789'])
            self.assertEqual(sorted(result),
                             ['cache-abc123.arrow', 'cache-ghi789.arrow'])

    def test_get_cache_file_names_with_custom_extension(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            open(os.path.join(tmpdir, 'cache-abc.arrow'), 'w').close()
            open(os.path.join(tmpdir, 'cache-abc.arrow.gzip'), 'w').close()

            result = self.manager._get_cache_file_names(
                tmpdir, extension='.gzip')
            self.assertEqual(result, ['cache-abc.arrow.gzip'])


class CompressManagerRoundtripTest(DataJuicerTestCaseBase):
    """Test CompressManager compress/decompress roundtrip with gzip."""

    def test_gzip_roundtrip(self):
        import tempfile
        from data_juicer.utils.compress import CompressManager

        manager = CompressManager(compressor_format='gzip')
        original_content = b'Hello, this is test data for compression roundtrip!'

        with tempfile.TemporaryDirectory() as tmpdir:
            input_path = os.path.join(tmpdir, 'input.txt')
            compressed_path = os.path.join(tmpdir, 'compressed.txt.gz')
            output_path = os.path.join(tmpdir, 'output.txt')

            # Write original
            with open(input_path, 'wb') as f:
                f.write(original_content)

            # Compress
            manager.compress(input_path, compressed_path)
            self.assertTrue(os.path.exists(compressed_path))

            # Verify compressed file is different from original
            with open(compressed_path, 'rb') as f:
                compressed_content = f.read()
            self.assertNotEqual(compressed_content, original_content)

            # Decompress
            manager.decompress(compressed_path, output_path)
            self.assertTrue(os.path.exists(output_path))

            # Verify roundtrip
            with open(output_path, 'rb') as f:
                result_content = f.read()
            self.assertEqual(result_content, original_content)


class CacheCompressIntegrityTest(DataJuicerTestCaseBase):
    """Regression tests for multiprocessing failure handling, retries, and target file safety."""

    @staticmethod
    def _write_arrow(path: pathlib.Path, rows) -> bytes:
        tbl = pa.table({'text': rows})
        with pa.OSFile(str(path), 'wb') as sink, pa.ipc.new_stream(sink, tbl.schema) as writer:
            writer.write_table(tbl)
        return path.read_bytes()

    @staticmethod
    def _read_arrow_rows(path: pathlib.Path):
        with pa.memory_map(str(path), 'r') as source, pa.ipc.open_stream(source) as reader:
            return reader.read_all().to_pydict()

    @staticmethod
    def _make_ds(filenames):
        return type('MockDS', (), {'cache_files': [{'filename': str(f)} for f in filenames]})()

    def _assert_no_temp_or_lock_files(self, directory: pathlib.Path):
        leftovers = [p.name for p in directory.iterdir() if p.name.endswith(('.tmp', '.lock'))]
        self.assertEqual(leftovers, [])

    def test_compress_worker_error_preserves_all_shards_and_allows_retry(self):
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc), tempfile.TemporaryDirectory() as tmp:
                directory = pathlib.Path(tmp)
                shards = [directory / f'cache-fp1_{i:05}_of_00002.arrow' for i in range(2)]
                original = [self._write_arrow(f, [f.stem]) for f in shards]
                ds = self._make_ds(shards)
                mgr = CacheCompressManager('zstd')

                # Fail the second write even when running the tests as root.
                blocked = pathlib.Path(str(shards[1]) + '.zstd')
                blocked.mkdir()
                with self.assertRaises(IsADirectoryError):
                    mgr.compress(ds, self._make_ds([]), num_proc=num_proc)
                self.assertEqual([f.read_bytes() for f in shards], original)
                self.assertTrue(blocked.is_dir())
                self._assert_no_temp_or_lock_files(directory)

                blocked.rmdir()
                mgr.compress(ds, self._make_ds([]), num_proc=num_proc)
                self.assertFalse(any(f.exists() for f in shards))
                mgr.decompress(ds, num_proc=num_proc)
                self.assertEqual([f.read_bytes() for f in shards], original)
                self._assert_no_temp_or_lock_files(directory)

    def test_compress_existing_zero_byte_target_recompresses_instead_of_deleting_original(self):
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc):
                with tempfile.TemporaryDirectory() as tmp:
                    d = pathlib.Path(tmp)
                    f1 = d / 'cache-fp2b_00000_of_00001.arrow'
                    f1_bytes = self._write_arrow(f1, ['recover-zero-target'])
                    z1 = pathlib.Path(str(f1) + '.zstd')
                    z1.write_bytes(b'')

                    mgr = CacheCompressManager('zstd')
                    mgr.compress(self._make_ds([f1]), self._make_ds([]), num_proc=num_proc)
                    self.assertFalse(f1.exists())
                    self.assertTrue(z1.is_file() and z1.stat().st_size > 0)
                    mgr.decompress(self._make_ds([f1]), num_proc=1)
                    self.assertEqual(f1.read_bytes(), f1_bytes)
                    self._assert_no_temp_or_lock_files(d)

    def test_compress_existing_valid_target_preserved_and_raw_removed(self):
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc):
                with tempfile.TemporaryDirectory() as tmp:
                    d = pathlib.Path(tmp)
                    f1 = d / 'cache-fp2c_00000_of_00002.arrow'
                    f2 = d / 'cache-fp2c_00001_of_00002.arrow'
                    f1_bytes = self._write_arrow(f1, ['existing-target'])
                    f2_bytes = self._write_arrow(f2, ['new-target'])
                    z1 = pathlib.Path(str(f1) + '.zstd')
                    z2 = pathlib.Path(str(f2) + '.zstd')

                    Compressor.compress(str(f1), str(z1), 'zstd')
                    z1_inode = z1.stat().st_ino
                    z1_bytes = z1.read_bytes()

                    mgr = CacheCompressManager('zstd')
                    mgr.compress(self._make_ds([f1, f2]), self._make_ds([]), num_proc=num_proc)
                    self.assertFalse(f1.exists())
                    self.assertFalse(f2.exists())
                    self.assertEqual(z1.stat().st_ino, z1_inode)
                    self.assertEqual(z1.read_bytes(), z1_bytes)
                    self.assertTrue(z2.is_file() and z2.stat().st_size > 0)

                    mgr.decompress(self._make_ds([f1, f2]), num_proc=num_proc)
                    self.assertEqual(f1.read_bytes(), f1_bytes)
                    self.assertEqual(f2.read_bytes(), f2_bytes)
                    self._assert_no_temp_or_lock_files(d)

    def test_parallel_decompress_corrupt_and_truncated_archives_raise_and_allow_retry(self):
        cases = [
            ('zstd_corrupt', 'zstd', b'CORRUPT ZSTD STREAM'),
            ('zstd_truncated', 'zstd', None),
            ('zstd_empty', 'zstd', b''),
            ('gzip_corrupt', 'gzip', b'NOT A GZIP STREAM'),
        ]
        for case_name, fmt, bad_bytes in cases:
            for num_proc in (1, 2):
                with self.subTest(case=case_name, num_proc=num_proc):
                    with tempfile.TemporaryDirectory() as tmp:
                        d = pathlib.Path(tmp)
                        good_raw = d / f'cache-fp3_00000_of_00002.arrow'
                        bad_raw = d / f'cache-fp3_00001_of_00002.arrow'
                        good_bytes = self._write_arrow(good_raw, ['good-shard'])
                        bad_bytes_expected = self._write_arrow(bad_raw, ['bad-shard-original'])

                        good_comp = pathlib.Path(str(good_raw) + f'.{fmt}')
                        bad_comp = pathlib.Path(str(bad_raw) + f'.{fmt}')
                        Compressor.compress(str(good_raw), str(good_comp), fmt)
                        if bad_bytes is None:
                            Compressor.compress(str(bad_raw), str(bad_comp), fmt)
                            bad_comp.write_bytes(bad_comp.read_bytes()[:-1])
                        else:
                            bad_comp.write_bytes(bad_bytes)
                        good_raw.unlink()
                        bad_raw.unlink()

                        mgr = CacheCompressManager(fmt)
                        ds = self._make_ds([good_raw, bad_raw])
                        with self.assertRaises(Exception):
                            mgr.decompress(ds, fingerprints='fp3', num_proc=num_proc)

                        self.assertFalse(
                            bad_raw.exists(),
                            f'Failed decompress ({case_name}) must not leave a 0-byte/partial raw file',
                        )
                        self._assert_no_temp_or_lock_files(d)

                        # Replace corrupt archive with valid one and retry
                        tmp_src = d / 'tmp_valid.arrow'
                        tmp_src.write_bytes(bad_bytes_expected)
                        Compressor.compress(str(tmp_src), str(bad_comp), fmt)
                        tmp_src.unlink()

                        mgr.decompress(ds, fingerprints='fp3', num_proc=num_proc)
                        self.assertEqual(good_raw.read_bytes(), good_bytes)
                        self.assertEqual(bad_raw.read_bytes(), bad_bytes_expected)
                        self._assert_no_temp_or_lock_files(d)

    def test_decompress_recovers_zero_byte_raw_and_preserves_existing_valid_raw(self):
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc):
                with tempfile.TemporaryDirectory() as tmp:
                    d = pathlib.Path(tmp)
                    zero_raw = d / 'cache-fp4_00000_of_00002.arrow'
                    valid_raw = d / 'cache-fp4_00001_of_00002.arrow'
                    zero_expected = self._write_arrow(zero_raw, ['recovered-from-zstd'])
                    valid_existing_bytes = self._write_arrow(valid_raw, ['already-valid-raw'])

                    zero_comp = pathlib.Path(str(zero_raw) + '.zstd')
                    valid_comp = pathlib.Path(str(valid_raw) + '.zstd')
                    Compressor.compress(str(zero_raw), str(zero_comp), 'zstd')
                    Compressor.compress(str(valid_raw), str(valid_comp), 'zstd')

                    # Simulate interrupted prior decompression leaving 0-byte raw file
                    zero_raw.write_bytes(b'')
                    valid_inode = valid_raw.stat().st_ino

                    mgr = CacheCompressManager('zstd')
                    mgr.decompress(self._make_ds([zero_raw, valid_raw]), fingerprints='fp4', num_proc=num_proc)

                    self.assertEqual(zero_raw.read_bytes(), zero_expected)
                    self.assertEqual(valid_raw.stat().st_ino, valid_inode)
                    self.assertEqual(valid_raw.read_bytes(), valid_existing_bytes)
                    self._assert_no_temp_or_lock_files(d)

    def test_decompress_preserves_existing_raw_on_stat_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = pathlib.Path(tmp) / 'cache-fp.arrow'
            archive = raw.with_suffix('.arrow.zstd')
            self._write_arrow(raw, ['older'])
            Compressor.compress(raw, archive, 'zstd')
            current = self._write_arrow(raw, ['current'])
            ds = self._make_ds([raw])
            mgr = CacheCompressManager('zstd')
            real_stat = os.stat
            failed = False

            def fail_once(path, *args, **kwargs):
                nonlocal failed
                if not failed and str(path) == str(raw):
                    failed = True
                    raise OSError(errno.EIO, os.strerror(errno.EIO), path)
                return real_stat(path, *args, **kwargs)

            with patch('os.stat', fail_once), self.assertRaises(OSError) as raised:
                mgr.decompress(ds)
            self.assertEqual(raised.exception.errno, errno.EIO)
            self.assertEqual(raw.read_bytes(), current)
            mgr.decompress(ds)
            self.assertEqual(raw.read_bytes(), current)

    def test_decompress_target_directory_raises_without_modifying_directory(self):
        for num_proc in (1, 2):
            with self.subTest(num_proc=num_proc):
                with tempfile.TemporaryDirectory() as tmp:
                    d = pathlib.Path(tmp)
                    raw_dir = d / 'cache-fp5_00000_of_00001.arrow'
                    raw_dir.mkdir()
                    sentinel = raw_dir / 'keep.txt'
                    sentinel.write_text('keep', encoding='utf-8')
                    comp = pathlib.Path(str(raw_dir) + '.zstd')
                    comp.write_bytes(b'placeholder')

                    mgr = CacheCompressManager('zstd')
                    with self.assertRaises(IsADirectoryError):
                        mgr.decompress(self._make_ds([raw_dir]), fingerprints='fp5', num_proc=num_proc)
                    self.assertTrue(raw_dir.is_dir())
                    self.assertEqual(sentinel.read_text(encoding='utf-8'), 'keep')
                    self._assert_no_temp_or_lock_files(d)

    def test_direct_compress_and_extract_preserve_existing_regular_file_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = pathlib.Path(tmp)
            good_raw = d / 'good.arrow'
            good_bytes = self._write_arrow(good_raw, ['good-content'])
            good_zstd = d / 'good.arrow.zstd'
            Compressor.compress(str(good_raw), str(good_zstd), 'zstd')

            bad_raw = d / 'missing.arrow'
            bad_zstd = d / 'bad.arrow.zstd'
            bad_zstd.write_bytes(b'NOT VALID ZSTD')

            existing_raw = d / 'existing.arrow'
            existing_raw_bytes = self._write_arrow(existing_raw, ['precious-existing-raw'])
            existing_zstd = d / 'existing.arrow.zstd'
            Compressor.compress(str(existing_raw), str(existing_zstd), 'zstd')
            existing_zstd_bytes = existing_zstd.read_bytes()
            existing_raw_inode = existing_raw.stat().st_ino
            existing_zstd_inode = existing_zstd.stat().st_ino

            with self.assertRaises(Exception):
                Extractor.extract(str(bad_zstd), str(existing_raw), 'zstd')
            self.assertEqual(existing_raw.stat().st_ino, existing_raw_inode)
            self.assertEqual(existing_raw.read_bytes(), existing_raw_bytes)

            with self.assertRaises(OSError):
                Compressor.compress(str(bad_raw), str(existing_zstd), 'zstd')
            self.assertEqual(existing_zstd.stat().st_ino, existing_zstd_inode)
            self.assertEqual(existing_zstd.read_bytes(), existing_zstd_bytes)

            # Valid direct overwrite of existing regular file still works cleanly
            Extractor.extract(str(good_zstd), str(existing_raw), 'zstd')
            self.assertEqual(existing_raw.read_bytes(), good_bytes)
            self._assert_no_temp_or_lock_files(d)

            # Bare relative filenames (empty dirname) work without FileNotFoundError
            orig_cwd = os.getcwd()
            try:
                os.chdir(d)
                Compressor.compress('good.arrow', 'rel.arrow.zstd', 'zstd')
                Extractor.extract('rel.arrow.zstd', 'rel_out.arrow', 'zstd')
                self.assertEqual(pathlib.Path('rel_out.arrow').read_bytes(), good_bytes)
                self._assert_no_temp_or_lock_files(d)
            finally:
                os.chdir(orig_cwd)

    def test_parallel_compress_and_decompress_normal_multi_shard_and_dedup_fingerprints(self):
        for fmt in ('zstd', 'gzip', 'lz4'):
            with self.subTest(fmt=fmt):
                with tempfile.TemporaryDirectory() as tmp:
                    d = pathlib.Path(tmp)
                    mgr = CacheCompressManager(fmt)
                    cm = CompressManager(fmt)
                    shards = []
                    expected_bytes = {}
                    expected_rows = {}
                    for idx in range(4):
                        shard = d / f'cache-fp6_{idx:05d}_of_00004.arrow'
                        rows = [f'{fmt}-shard-{idx}-row-{r}' for r in range(5)]
                        expected_bytes[shard] = self._write_arrow(shard, rows)
                        expected_rows[shard] = {'text': rows}
                        shards.append(shard)

                    prev_ds = self._make_ds(shards)
                    next_ds = self._make_ds([])
                    mgr.compress(prev_ds, next_ds, num_proc=3)
                    for shard in shards:
                        self.assertFalse(shard.exists())
                        comp = pathlib.Path(str(shard) + f'.{fmt}')
                        self.assertTrue(comp.is_file() and comp.stat().st_size > 0)
                    self._assert_no_temp_or_lock_files(d)

                    # Overlapping fingerprints must be deduplicated in _get_cache_file_names
                    matched = mgr._get_cache_file_names(
                        str(d), fingerprints=['fp6', 'fp6_00000', 'fp6_00001'], extension=f'.{fmt}'
                    )
                    self.assertEqual(len(matched), 4)
                    self.assertEqual(len(set(matched)), 4)

                    mgr.decompress(prev_ds, fingerprints=['fp6', 'fp6_00000', 'fp6_00001'], num_proc=3)
                    for shard in shards:
                        self.assertEqual(shard.read_bytes(), expected_bytes[shard])
                        self.assertEqual(self._read_arrow_rows(shard), expected_rows[shard])
                    self._assert_no_temp_or_lock_files(d)

                    # Verify direct CompressManager compatibility on existing file replacement
                    sample_comp = pathlib.Path(str(shards[0]) + f'.{fmt}')
                    sample_out = d / 'direct_roundtrip.arrow'
                    sample_out.write_bytes(b'stale')
                    cm.decompress(str(sample_comp), str(sample_out))
                    self.assertEqual(sample_out.read_bytes(), expected_bytes[shards[0]])
                    self._assert_no_temp_or_lock_files(d)


if __name__ == '__main__':
    unittest.main()
