import os
import tempfile
import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.image_remove_background_mapper import ImageRemoveBackgroundMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.constant import Fields

REMBG = 'data_juicer.ops.mapper.image_remove_background_mapper.rembg'


class StubRembg:
    """Stand-in for the rembg package, so the test needs no model."""

    @staticmethod
    def remove(image, **kwargs):
        return image.convert('RGBA')


class ImageRemoveBackgroundMapperTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')
    img4_path = os.path.join(data_path, 'img4.png')
    img5_path = os.path.join(data_path, 'img5.jpg')
    img6_path = os.path.join(data_path, 'img6.jpg')

    def _run_mapper(self, op, source_list):
        dataset = Dataset.from_list(source_list)
        dataset = dataset.map(op.process)
        res_list = dataset.to_list()
        for source, res in zip(source_list, res_list):
            for src_path, res_path in zip(source[op.image_key], res[op.image_key]):
                self.assertNotEqual(src_path, res_path)
            self.assertIn(Fields.source_file, res)

    def test_single_image(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        op = ImageRemoveBackgroundMapper()
        self._run_mapper(op, ds_list)

    def test_multiple_images(self):
        ds_list = [{
            'images': [self.img1_path, self.img4_path]
        }, {
            'images': [self.img2_path, self.img5_path]
        }, {
            'images': [self.img3_path, self.img6_path]
        }]
        op = ImageRemoveBackgroundMapper()
        self._run_mapper(op, ds_list)

    def test_sample_without_images(self):
        ds_list = [{'text': 'text only', 'images': []}]
        op = ImageRemoveBackgroundMapper()
        res_list = Dataset.from_list(ds_list).map(op.process).to_list()
        self.assertEqual(len(res_list), 1)
        self.assertEqual(res_list[0]['text'], 'text only')
        self.assertEqual(res_list[0]['images'], [])
        self.assertEqual(res_list[0][Fields.source_file], [])

    def test_source_file_tracks_input(self):
        with tempfile.TemporaryDirectory() as save_dir, patch(REMBG, StubRembg):
            op = ImageRemoveBackgroundMapper(save_dir=save_dir)
            sample = {'images': [self.img1_path], Fields.source_file: ['older.png']}
            res = op.process_single(sample)
            self.assertNotEqual(res['images'][0], self.img1_path)
            self.assertEqual(res[Fields.source_file], [self.img1_path])

    def test_null_image_bytes(self):
        with tempfile.TemporaryDirectory() as save_dir, patch(REMBG, StubRembg):
            op = ImageRemoveBackgroundMapper(save_dir=save_dir)
            res = op.process_single({'images': [self.img1_path], 'image_bytes': None})
            self.assertIsNone(res['image_bytes'])
            self.assertEqual(res[Fields.source_file], [self.img1_path])
            self.assertNotEqual(res['images'][0], self.img1_path)


if __name__ == '__main__':
    unittest.main()
