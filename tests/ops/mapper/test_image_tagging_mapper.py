# flake8: noqa: E501
import os
import unittest
from io import BytesIO
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch
from PIL import Image

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.image_tagging_mapper import ImageTaggingMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ImageTaggingSlotsTest(unittest.TestCase):
    def setUp(self):
        self.op = ImageTaggingMapper.__new__(ImageTaggingMapper)
        self.op.image_key, self.op.image_bytes_key = "images", "image_bytes"
        self.op.model_key, self.op.tag_field_name = "test", "tags"
        self.op.use_cuda = lambda: False
        self.op.transform = Mock(side_effect=lambda image: torch.tensor(image.width))
        get_model = patch("data_juicer.ops.mapper.image_tagging_mapper.get_model")
        self.model = get_model.start().return_value
        self.addCleanup(get_model.stop)
        self.model.parameters.side_effect = lambda: iter([torch.empty(0)])
        self.model.generate_tag.side_effect = lambda tensor: ([f"width-{tensor.item()} | object"], None)

    @staticmethod
    def encoded(width):
        with Image.new("RGB", (width, 2)) as img, BytesIO() as buf:
            img.save(buf, "PNG")
            return buf.getvalue()

    def test_repeated_name_with_different_payloads(self):
        first = self.encoded(2)
        sample = {"images": ["frame"] * 3, "image_bytes": [first, self.encoded(5), first], Fields.meta: {}}
        self.op.process_single(sample)
        tags = sample[Fields.meta]["tags"]
        self.assertEqual([list(row) for row in tags],
                         [["width-2", "object"], ["width-5", "object"], ["width-2", "object"]])
        self.assertIsNot(tags[0], tags[2])
        self.assertEqual(self.model.generate_tag.call_count, 2)
        for call in self.op.transform.call_args_list:
            with self.assertRaises(ValueError):
                call.args[0].load()

    def test_context_keeps_bytes_and_path_fallback_separate(self):
        with TemporaryDirectory() as folder:
            path = os.path.join(folder, "frame.png")
            with open(path, "wb") as f:
                f.write(self.encoded(7))
            sample = {"images": [path, path], "image_bytes": [self.encoded(2), None],
                      Fields.meta: {}, Fields.context: {}}
            self.op.process_single(sample, context=True)
            for image in sample[Fields.context].values():
                self.addCleanup(image.close)
            first, second = [call.args[0] for call in self.op.transform.call_args_list]
            self.assertEqual([row[0] for row in sample[Fields.meta]["tags"]], ["width-2", "width-7"])
            sample[Fields.meta] = {}
            self.op.transform.reset_mock()
            self.op.process_single(sample, context=True)
            self.assertIs(self.op.transform.call_args_list[0].args[0], first)
            self.assertIs(self.op.transform.call_args_list[1].args[0], second)
            first.load()
            second.load()

    def test_inference_failure_releases_owned_images(self):
        self.model.generate_tag.side_effect = RuntimeError("inference failed")
        sample = {"images": ["frame"], "image_bytes": [self.encoded(3)], Fields.meta: {}}
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.op.process_single(sample)
        with self.assertRaises(ValueError):
            self.op.transform.call_args.args[0].load()


class ImageTaggingMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')


    def _run_image_tagging_mapper(self,
                                  op,
                                  source_list,
                                  target_list,
                                  num_proc=1):
        dataset = Dataset.from_list(source_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=num_proc, with_rank=True)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'bed', 'bedcover', 'bedroom', 'bedding', 'lamp', 'ceiling',
                    'chair', 'pillar', 'comfort', 'side table', 'floor',
                    'hardwood floor', 'headboard', 'linen', 'mattress',
                    'nightstand', 'picture frame', 'pillow', 'room', 'wall lamp',
                    'stool', 'white', 'window', 'wood floor']]},
        }, {
            'images': [self.img2_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'advertisement', 'back', 'bus', 'car', 'city bus',
                    'city street', 'curb', 'decker bus', 'drive', 'license plate',
                    'road', 'street scene', 'tour bus', 'travel', 'white']]},
        }, {
            'images': [self.img3_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'alley', 'black', 'building', 'catch', 'person', 'pavement',
                    'photo', 'rain', 'road', 'umbrella', 'walk', 'woman']]},
        }]
        op = ImageTaggingMapper()
        self._run_image_tagging_mapper(op, ds_list, tgt_list)

    def test_no_images(self):
        ds_list = [{
            'images': []
        }, {
            'images': [self.img2_path]
        }]
        tgt_list = [{
            'images': [],
            Fields.meta: {
                MetaKeys.image_tags: [[]]},
        }, {
            'images': [self.img2_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'advertisement', 'back', 'bus', 'car', 'city bus',
                    'city street', 'curb', 'decker bus', 'drive', 'license plate',
                    'road', 'street scene', 'tour bus', 'travel', 'white']]},
        }]
        op = ImageTaggingMapper()
        self._run_image_tagging_mapper(op, ds_list, tgt_list)

    def test_specified_tag_field_name(self):
        tag_field_name = 'my_tags'

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path],
            Fields.meta: {
                tag_field_name: [[
                    'bed', 'bedcover', 'bedroom', 'bedding', 'lamp', 'ceiling',
                    'chair', 'pillar', 'comfort', 'side table', 'floor',
                    'hardwood floor', 'headboard', 'linen', 'mattress',
                    'nightstand', 'picture frame', 'pillow', 'room', 'wall lamp',
                    'stool', 'white', 'window', 'wood floor']]},
        }, {
            'images': [self.img2_path],
            Fields.meta: {
                tag_field_name: [[
                    'advertisement', 'back', 'bus', 'car', 'city bus',
                    'city street', 'curb', 'decker bus', 'drive', 'license plate',
                    'road', 'street scene', 'tour bus', 'travel', 'white']]},
        }, {
            'images': [self.img3_path],
            Fields.meta: {
                tag_field_name: [[
                    'alley', 'black', 'building', 'catch', 'person', 'pavement',
                    'photo', 'rain', 'road', 'umbrella', 'walk', 'woman']]},
        }]
        op = ImageTaggingMapper(tag_field_name=tag_field_name)
        self._run_image_tagging_mapper(op, ds_list, tgt_list)

    def test_multi_process(self):
        # WARNING: current parallel tests only work in spawn method
        import multiprocess
        original_method = multiprocess.get_start_method()
        multiprocess.set_start_method('spawn', force=True)
        # WARNING: current parallel tests only work in spawn method
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'bed', 'bedcover', 'bedroom', 'bedding', 'lamp', 'ceiling',
                    'chair', 'pillar', 'comfort', 'side table', 'floor',
                    'hardwood floor', 'headboard', 'linen', 'mattress',
                    'nightstand', 'picture frame', 'pillow', 'room', 'wall lamp',
                    'stool', 'white', 'window', 'wood floor']]},
        }, {
            'images': [self.img2_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'advertisement', 'back', 'bus', 'car', 'city bus',
                    'city street', 'curb', 'decker bus', 'drive', 'license plate',
                    'road', 'street scene', 'tour bus', 'travel', 'white']]},
        }, {
            'images': [self.img3_path],
            Fields.meta: {
                MetaKeys.image_tags: [[
                    'alley', 'black', 'building', 'catch', 'person', 'pavement',
                    'photo', 'rain', 'road', 'umbrella', 'walk', 'woman']]},
        }]
        op = ImageTaggingMapper()
        self._run_image_tagging_mapper(op,
                                       ds_list,
                                       tgt_list,
                                       num_proc=2)
        # WARNING: current parallel tests only work in spawn method
        multiprocess.set_start_method(original_method, force=True)
        # WARNING: current parallel tests only work in spawn method


if __name__ == '__main__':
    unittest.main()
