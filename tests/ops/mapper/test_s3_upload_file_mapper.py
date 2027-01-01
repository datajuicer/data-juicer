import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from botocore.exceptions import ClientError

from data_juicer.ops.mapper.s3_upload_file_mapper import S3UploadFileMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class S3UploadFileMapperTest(DataJuicerTestCaseBase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "clip.mp4"
        self.content = b"second source"
        self.path.write_bytes(self.content)
        self.op = S3UploadFileMapper(
            upload_field="videos",
            s3_bucket="example",
            s3_prefix="videos",
            remove_local=True,
            skip_existing=True,
            aws_access_key_id="fixture",
            aws_secret_access_key="fixture",
        )
        self.client = Mock()
        self.op._s3_client = self.client
        self.url = "s3://example/videos/clip.mp4"

    def test_existing_key_preserves_local_file(self):
        self.client.head_object.return_value = {"ContentLength": 1}
        for _ in range(2):
            row = self.op.process_batched({"videos": [[str(self.path)]]})
            self.assertEqual(row["videos"], [[self.url]])
            self.assertEqual(self.path.read_bytes(), self.content)
        self.client.head_object.assert_called_with(Bucket="example", Key="videos/clip.mp4")
        self.assertEqual(self.client.head_object.call_count, 2)
        self.client.upload_file.assert_not_called()

    def test_failed_upload_preserves_local_file(self):
        self.client.head_object.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadObject")
        self.client.upload_file.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "PutObject")
        row = self.op.process_batched({"videos": [[str(self.path)]]})
        self.assertEqual(row["videos"], [[str(self.path)]])
        self.assertEqual(self.path.read_bytes(), self.content)
        self.client.upload_file.assert_called_once_with(str(self.path), "example", "videos/clip.mp4")

    def test_successful_upload_respects_cleanup(self):
        self.client.head_object.side_effect = ClientError({"Error": {"Code": "404"}}, "HeadObject")
        existing_url = "s3://example/other.mp4"
        for remove_local in (False, True):
            with self.subTest(remove_local=remove_local):
                self.op.remove_local = remove_local
                self.client.reset_mock()
                row = self.op.process_batched({"videos": [[str(self.path)], existing_url]})
                self.assertEqual(row["videos"], [[self.url], existing_url])
                self.client.head_object.assert_called_once_with(Bucket="example", Key="videos/clip.mp4")
                self.client.upload_file.assert_called_once_with(str(self.path), "example", "videos/clip.mp4")
                if remove_local:
                    self.assertFalse(self.path.exists())
                else:
                    self.assertEqual(self.path.read_bytes(), self.content)


if __name__ == "__main__":
    unittest.main()
