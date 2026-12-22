# flake8: noqa: E501
import os
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.utils.constant import DEFAULT_VL_API_MODEL, Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.ops.mapper.image_tagging_vlm_mapper import ImageTaggingVLMMapper
import base64
from io import BytesIO
from unittest.mock import Mock
from unittest.mock import patch
from PIL import Image
from data_juicer.ops.mapper import image_tagging_vlm_mapper as vlm
from tests.ops.mapper.test_image_detection_yolo_mapper import _image_bytes


class ImageTaggingVLMMapperTest(DataJuicerTestCaseBase):
    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')

    def _run_image_tagging_vlm_mapper(self,
                                  op,
                                  source_list,
                                  num_proc=1):
        dataset = Dataset.from_list(source_list)
        if Fields.meta not in dataset.features:
            dataset = dataset.add_column(name=Fields.meta,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.process, num_proc=num_proc, with_rank=True)
        return dataset

    def test_default(self):
        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        op = ImageTaggingVLMMapper(
            api_or_hf_model="Qwen/Qwen2.5-VL-3B-Instruct",
            is_api_model=False,
            sampling_params={},
            model_params={"tensor_parallel_size": 1}
        )
        dataset = self._run_image_tagging_vlm_mapper(op, ds_list)
        res_list = dataset.to_list()
        for res in res_list:
            self.assertTrue(len(res[Fields.meta][MetaKeys.image_tags]) > 0)

    def test_no_images(self):
        ds_list = [{
            'images': []
        }, {
            'images': [self.img2_path]
        }]
        op = ImageTaggingVLMMapper(
            api_or_hf_model="Qwen/Qwen2.5-VL-3B-Instruct",
            is_api_model=False,
            sampling_params={},
            model_params={"tensor_parallel_size": 1}
        )
        dataset = self._run_image_tagging_vlm_mapper(op, ds_list)
        res_list = dataset.to_list()

        self.assertEqual(res_list[0][Fields.meta][MetaKeys.image_tags], [[]])
        self.assertTrue(len(res_list[1][Fields.meta][MetaKeys.image_tags]) > 0)

    def test_api_model(self):

        ds_list = [{
            'images': []
        }, {
            'images': [self.img2_path]
        }]

        op = ImageTaggingVLMMapper(
            api_or_hf_model=DEFAULT_VL_API_MODEL,
            is_api_model=True,
            sampling_params={}
        )
        dataset = self._run_image_tagging_vlm_mapper(op, ds_list)
        res_list = dataset.to_list()

        self.assertEqual(res_list[0][Fields.meta][MetaKeys.image_tags], [[]])
        self.assertTrue(len(res_list[1][Fields.meta][MetaKeys.image_tags]) > 0)

    def test_specify_tag_field(self):
        tag_field_name = 'my_tags'

        ds_list = [{
            'images': []
        }, {
            'images': [self.img2_path]
        }]
        op = ImageTaggingVLMMapper(
            api_or_hf_model="Qwen/Qwen2.5-VL-3B-Instruct",
            is_api_model=False,
            tag_field_name=tag_field_name,
            sampling_params={},
            model_params={"tensor_parallel_size": 1}
        )
        dataset = self._run_image_tagging_vlm_mapper(op, ds_list)
        res_list = dataset.to_list()

        self.assertEqual(res_list[0][Fields.meta]['my_tags'], [[]])
        self.assertTrue(len(res_list[1][Fields.meta]['my_tags']) > 0)




class ImageTaggingVLMMapperInputTest(unittest.TestCase):
    def setUp(self):
        with patch.object(vlm, "prepare_model", return_value="mock"):
            self.op = ImageTaggingVLMMapper(is_api_model=True, accelerator="cpu", image_bytes_key="pixels")
        model_patch = patch.object(vlm, "get_model")
        self.model = model_patch.start().return_value
        self.addCleanup(model_patch.stop)
        self.model.side_effect = ['{"tags": ["first"]}', '{"tags": ["second", "extra"]}']

    def test_bytes_with_repeated_name(self):
        first = _image_bytes((2, 3), rotated=True)
        sample = {"images": ["img"] * 3, "pixels": [first, _image_bytes((4, 5)), first], Fields.meta: {}}
        with patch.object(vlm, "image_to_bytes", wraps=vlm.image_to_bytes) as encode:
            self.op.process_single(sample)
        self.assertEqual(self.model.call_count, 2)
        for call, size in zip(self.model.call_args_list, [(3, 2), (4, 5)]):
            url = call.args[0][-1]["content"][1]["image_url"]["url"]
            prefix, payload = url.split(",", 1)
            self.assertEqual(prefix, "data:image/png;base64")
            with Image.open(BytesIO(base64.b64decode(payload))) as image:
                self.assertEqual(image.format, "PNG")
                self.assertEqual(image.size, size)
        for call in encode.call_args_list:
            with self.assertRaises(ValueError):
                call.args[0].load()
        tags = sample[Fields.meta][MetaKeys.image_tags]
        self.assertEqual([set(row) for row in tags], [{"first"}, {"second", "extra"}, {"first"}])
        tags[0].append("changed")
        self.assertEqual(tags[2], ["first"])

    def test_local_model_with_arrow_bytes(self):
        with (
            patch.object(vlm, "prepare_model", return_value="mock"),
            patch.object(vlm, "update_sampling_params", return_value={}),
            patch.object(vlm, "vllm", Mock()),
        ):
            op = ImageTaggingVLMMapper(accelerator="cpu", tag_field_name="my_tags")
        response = Mock()
        response.outputs = [Mock(text='{"tags": ["local"]}')]
        self.model.chat.return_value = [response]
        vlm.get_model.return_value = (self.model, None)
        sample = {"images": ["missing.png"], "image_bytes": [_image_bytes((3, 2))], Fields.meta: {}}
        result = Dataset.from_list([sample]).map(op.process, with_rank=True).to_list()[0]
        self.assertEqual(result[Fields.meta]["my_tags"], [["local"]])
        self.model.chat.assert_called_once()

    def test_repeated_path_and_cached_rgba(self):
        a, b = ImageTaggingVLMMapperTest.img1_path, ImageTaggingVLMMapperTest.img2_path
        cached = Image.new("RGBA", (3, 2))
        self.addCleanup(cached.close)
        sample = {"images": [a, b, a], Fields.meta: {}, Fields.context: {a: cached}}
        self.op.process_single(sample, context=True)
        self.addCleanup(sample[Fields.context][b].close)
        self.assertEqual(self.model.call_count, 2)
        self.assertEqual(len(sample[Fields.meta][MetaKeys.image_tags]), 3)
        url = self.model.call_args_list[0].args[0][-1]["content"][1]["image_url"]["url"]
        with Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))) as image:
            self.assertEqual(image.mode, "RGBA")
            self.assertEqual(image.size, cached.size)
        for image in sample[Fields.context].values():
            image.load()

if __name__ == '__main__':
    unittest.main()
