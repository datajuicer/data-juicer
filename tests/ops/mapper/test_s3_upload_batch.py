import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

from data_juicer.ops.mapper.s3_upload_file_mapper import S3UploadFileMapper


class S3BatchDestinationTest(unittest.TestCase):
    def setUp(self):
        self.op = S3UploadFileMapper.__new__(S3UploadFileMapper)
        self.op._s3_client = Mock()
        self.op.max_concurrent = 1
        self.op.s3_bucket = "example"
        self.op.s3_prefix = "images/"
        self.op.skip_existing = False
        self.op.remove_local = True

    def test_conflicts_leave_files_intact_and_allow_unrelated_uploads(self):
        with TemporaryDirectory() as root:
            paths = [Path(root) / name for name in ("a/1.jpg", "b/1.jpg", "a/2.jpg")]
            for i, path in enumerate(paths):
                path.parent.mkdir(exist_ok=True)
                path.write_bytes(bytes([i]))
            first, second, other = map(str, paths)
            rows = [[first, other], second, [first, "s3://example/kept"]]
            result, errors = asyncio.run(self.op.upload_nested_paths(rows))
            self.assertEqual(result, [[first, "s3://example/images/2.jpg"], second, rows[2]])
            self.assertIn("same S3 key", errors)
            self.op._s3_client.upload_file.assert_called_once_with(other, "example", "images/2.jpg")
            self.assertEqual([p.read_bytes() for p in paths[:2]], [bytes([0]), bytes([1])])
            self.assertFalse(paths[2].exists())

    def test_repeated_path_survives_removal_after_upload(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "image.jpg"
            path.write_bytes(b"image")
            result, errors = asyncio.run(self.op.upload_nested_paths([str(path), [str(path)]]))
            url = "s3://example/images/image.jpg"
            self.assertEqual(result, [url, [url]])
            self.assertEqual(errors, "")
            self.op._s3_client.upload_file.assert_called_once()
            self.assertFalse(path.exists())
