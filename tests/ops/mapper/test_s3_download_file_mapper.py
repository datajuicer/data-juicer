import asyncio
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from data_juicer.ops.mapper.s3_download_file_mapper import S3DownloadFileMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class S3DownloadFileMapperTest(DataJuicerTestCaseBase):
    def test_save_dir_uses_bucket_and_full_key(self):
        op = S3DownloadFileMapper.__new__(S3DownloadFileMapper)
        op._s3_client = Mock()
        op.max_concurrent = 2
        op.s3_config = {}

        def download(bucket, key, filename):
            Path(filename).write_bytes(f"{bucket}/{key}".encode())

        op._s3_client.download_file.side_effect = download
        urls = ["s3://one/a/1.jpg", "s3://one/b/1.jpg", "s3://two/a/1.jpg"]
        with tempfile.TemporaryDirectory() as root:
            op.save_dir = root
            for resume in (False, True):
                op.resume_download = resume
                results = asyncio.run(op.download_files_async(urls, [True] * 3, root))
                self.assertEqual([r[2] for r in results], ["success"] * 3)
                paths = [Path(r[1]) for r in results]
                self.assertEqual(len(set(paths)), 3)
                for path, result, url in zip(paths, results, urls):
                    self.assertEqual(path.suffix, ".jpg")
                    self.assertEqual(path.read_bytes(), url[5:].encode())
                    self.assertEqual(result[4], path.read_bytes())
                self.assertEqual(op._s3_client.download_file.call_count, 3)

    def test_shared_transfer_and_failed_refresh(self):
        from data_juicer.ops.mapper import s3_download_file_mapper as mod

        op = S3DownloadFileMapper.__new__(S3DownloadFileMapper)
        op._s3_client = Mock()
        op.max_concurrent = 3
        op.s3_config = {}
        op.resume_download = False
        url = "s3://one/path/1.jpg"

        def download(bucket, key, filename):
            Path(filename).write_bytes(payload)
            if payload == b"partial":
                raise OSError("interrupted")

        op._s3_client.download_file.side_effect = download
        with tempfile.TemporaryDirectory() as root, patch.object(mod, "botocore_exceptions", Mock(ClientError=ValueError)):
            def run():
                return asyncio.run(op.download_files_async([url, url], [False, True], root))

            payload = b"first"
            first, second = run()
            path = Path(first[1])
            self.assertEqual(first[:2], (0, second[1]))
            self.assertEqual(second[0], 1)
            self.assertIsNone(first[4])
            self.assertEqual(second[4], payload)
            self.assertEqual(op._s3_client.download_file.call_count, 1)

            payload = b"partial"
            self.assertEqual([r[2] for r in run()], ["failed", "failed"])
            self.assertEqual(path.read_bytes(), b"first")
            op.resume_download = True
            self.assertEqual(run()[1][4], b"first")
            op.s3_config = {"endpoint_url": "https://storage.example.org"}
            self.assertEqual(run()[1][2], "failed")
            self.assertEqual(list(Path(root).iterdir()), [path])

            payload = b"second"
            other = run()[1]
            self.assertNotEqual(other[1], str(path))
            self.assertEqual(Path(other[1]).read_bytes(), payload)
            self.assertEqual(path.read_bytes(), b"first")


if __name__ == "__main__":
    unittest.main()
