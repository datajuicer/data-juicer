# flake8: noqa: E501

import os
import unittest
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.utils.lazy_loader import LazyLoader

from data_juicer.utils.resource_utils import cuda_device_count
from data_juicer.ops.filter.image_watermark_filter import ImageWatermarkFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

cv2 = LazyLoader('cv2', 'opencv-contrib-python')

class ImageWatermarkFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')

    img1_path = os.path.join(data_path, 'img1.png')
    img2_path = os.path.join(data_path, 'img2.jpg')
    img3_path = os.path.join(data_path, 'img3.jpg')
    hf_watermark_model = 'amrul-hzz/watermark_detector'

    @classmethod
    def tearDownClass(cls) -> None:
        super().tearDownClass(cls.hf_watermark_model)

    def _run_filter(self, dataset: Dataset, target_list, op, num_proc=1):

        if Fields.stats not in dataset.features:
            # TODO:
            # this is a temp solution,
            # only add stats when calling filter op
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)

        dataset = dataset.map(op.compute_stats,
                              num_proc=num_proc,
                              with_rank=True)
        dataset = dataset.filter(op.process, num_proc=num_proc)
        dataset = dataset.select_columns(column_names=['images'])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_watermark_filter(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = ImageWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8)
        self._run_filter(dataset, tgt_list, op)

    def test_any(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img3_path]
        }]

        dataset = Dataset.from_list(ds_list)
        op = ImageWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.4,
                            any_or_all='any')
        self._run_filter(dataset, tgt_list, op)    

    def test_all(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img3_path]
        }]

        dataset = Dataset.from_list(ds_list)
        op = ImageWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8,
                            any_or_all='all')
        self._run_filter(dataset, tgt_list, op)   

    def test_multi_process(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img3_path]
        }
        ]

        # set num_proc <= the number of CUDA if it is available
        num_proc = 2
        if cuda_device_count() == 1:
            num_proc = 1

        dataset = Dataset.from_list(ds_list)
        op = ImageWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8)
        self._run_filter(dataset, tgt_list, op, num_proc=num_proc)


class ImageWatermarkFilterDuplicatePathTest(unittest.TestCase):
    def setUp(self):
        logits = {"img:a.png": [2.0, 0.0], "img:b.png": [0.0, 2.0]}
        self.low, self.high = torch.softmax(torch.tensor(list(logits.values())), dim=-1)[:, 1].tolist()

        def process_images(images, return_tensors):
            batch = Mock()
            batch.to.return_value = {"pixel_values": list(images)}
            return batch

        def predict(pixel_values):
            return Mock(logits=torch.tensor([logits[image] for image in pixel_values]))

        self.processor = Mock(side_effect=process_images)
        self.model = Mock(device="cpu", side_effect=predict)
        self.load_image = Mock(side_effect=lambda key: f"img:{key}")
        self.get_model = Mock(return_value=(self.model, self.processor))
        patches = patch.multiple(
            "data_juicer.ops.filter.image_watermark_filter",
            prepare_model=Mock(return_value="stub"),
            get_model=self.get_model,
            load_image=self.load_image,
        )
        patches.start()
        self.addCleanup(patches.stop)
        self.op = ImageWatermarkFilter(prob_threshold=0.5)

    def _check_duplicates(self, paths, expected, loads, context=None):
        sample = {"images": paths, Fields.stats: {}}
        if context is not None:
            sample[Fields.context] = context
        result = self.op.compute_stats_single(sample, context=context is not None)
        images = {key: f"img:{key}" for key in paths}
        if context is not None:
            self.assertEqual(result[Fields.context], images)
        self.assertEqual(self.load_image.call_args_list, [call(key) for key in loads])
        self.processor.assert_called_once_with(images=list(images.values()), return_tensors="pt")
        self.model.assert_called_once_with(pixel_values=list(images.values()))
        self.assertEqual(result[Fields.stats][StatsKeys.image_watermark_prob], expected)

    def test_repeated_path(self):
        self._check_duplicates(["a.png", "b.png", "a.png"], [self.low, self.high, self.low], ["a.png", "b.png"])

    def test_leading_duplicate(self):
        self._check_duplicates(["a.png", "a.png", "b.png"], [self.low, self.low, self.high], ["a.png", "b.png"])

    def test_all_duplicates(self):
        self._check_duplicates(["a.png"] * 3, [self.low] * 3, ["a.png"])

    def test_cold_context(self):
        self._check_duplicates(
            ["a.png", "b.png", "a.png"], [self.low, self.high, self.low], ["a.png", "b.png"], context={}
        )

    def test_warm_context(self):
        self._check_duplicates(
            ["a.png", "b.png", "a.png"], [self.low, self.high, self.low], ["b.png"], context={"a.png": "img:a.png"}
        )

    def test_empty_images(self):
        result = self.op.compute_stats_single({"images": [], Fields.stats: {}})
        probs = result[Fields.stats][StatsKeys.image_watermark_prob]
        self.assertIsInstance(probs, np.ndarray)
        self.assertEqual(probs.dtype, np.float64)
        self.assertEqual(probs.size, 0)
        self.load_image.assert_not_called()
        self.get_model.assert_not_called()

    def test_cached_stats(self):
        cached = [0.25, 0.25]
        sample = {"images": ["a.png", "a.png"], Fields.stats: {StatsKeys.image_watermark_prob: cached}}
        result = self.op.compute_stats_single(sample)
        self.assertIs(result[Fields.stats][StatsKeys.image_watermark_prob], cached)
        self.load_image.assert_not_called()
        self.get_model.assert_not_called()

    def test_batched_stats(self):
        paths = ["a.png", "b.png", "a.png"]
        batch = self.op.compute_stats({"images": [paths], Fields.stats: [{}]})
        probs = batch[Fields.stats][0][StatsKeys.image_watermark_prob]
        self.assertEqual(probs, [self.low, self.high, self.low])
        single = self.op.compute_stats_single({"images": paths, Fields.stats: {}})
        self.assertEqual(probs, single[Fields.stats][StatsKeys.image_watermark_prob])

    def test_filter_decisions(self):
        all_op = ImageWatermarkFilter(prob_threshold=0.5, any_or_all="all")
        for paths, keep_any, keep_all in [
            (["a.png", "b.png"], True, False),
            (["a.png", "b.png", "a.png"], True, False),
            (["b.png", "b.png"], False, False),
            (["a.png", "a.png"], True, True),
        ]:
            with self.subTest(paths=paths):
                sample = self.op.compute_stats_single({"images": paths, Fields.stats: {}})
                batch = {"images": [paths], Fields.stats: [sample[Fields.stats]]}
                for op, expected in [(self.op, keep_any), (all_op, keep_all)]:
                    self.assertEqual(op.process_single(sample), expected)
                    self.assertEqual(op.process(batch), [expected])


if __name__ == '__main__':
    unittest.main()
