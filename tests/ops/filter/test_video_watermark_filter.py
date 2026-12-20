# flake8: noqa: E501

import os
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.utils.resource_utils import cuda_device_count
from data_juicer.ops.filter.video_watermark_filter import VideoWatermarkFilter
from data_juicer.utils.constant import Fields
from data_juicer.utils.constant import StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class VideoWatermarkFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')

    video1_path = os.path.join(data_path, 'video1.mp4')
    video2_path = os.path.join(data_path, 'video2.mp4')
    video3_path = os.path.join(data_path, 'video3.mp4')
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
        dataset = dataset.select_columns(column_names=['videos'])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_all_keyframes(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8,
                            frame_sampling_method='all_keyframes')
        self._run_filter(dataset, tgt_list, op)

    def test_uniform_frames(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8,
                            frame_sampling_method='uniform',
                            frame_num=3)
        self._run_filter(dataset, tgt_list, op)

    def test_reduce_max(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = []

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.9,
                            frame_sampling_method='all_keyframes',
                            reduce_mode='max')
        self._run_filter(dataset, tgt_list, op)

    def test_reduce_min(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.85,
                            frame_sampling_method='all_keyframes',
                            reduce_mode='min')
        self._run_filter(dataset, tgt_list, op)

    def test_any(self):

        ds_list = [{
            'videos': [self.video1_path, self.video2_path]
        }, {
            'videos': [self.video1_path, self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path, self.video3_path]
        }]

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8,
                            frame_sampling_method='all_keyframes',
                            any_or_all='any')
        self._run_filter(dataset, tgt_list, op)    

    def test_all(self):

        ds_list = [{
            'videos': [self.video1_path, self.video2_path]
        }, {
            'videos': [self.video2_path, self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video2_path, self.video3_path]
        }]

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.9,
                            frame_sampling_method='all_keyframes',
                            any_or_all='all')
        self._run_filter(dataset, tgt_list, op)   

    def test_multi_process(self):

        ds_list = [{
            'videos': [self.video1_path]
        }, {
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }]
        tgt_list = [{
            'videos': [self.video3_path]
        }
        ]

        # set num_proc <= the number of CUDA if it is available
        num_proc = 2
        if cuda_device_count() == 1:
            num_proc = 1

        dataset = Dataset.from_list(ds_list)
        op = VideoWatermarkFilter(hf_watermark_model=self.hf_watermark_model,
                            prob_threshold=0.8,
                            frame_sampling_method='all_keyframes')
        self._run_filter(dataset, tgt_list, op, num_proc=num_proc)


class VideoWatermarkFilterNoGradTest(DataJuicerTestCaseBase):
    class Classifier(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(1.0))
            self.forward_states = []

        @property
        def device(self):
            return self.scale.device

        def forward(self, pixel_values):
            logits = pixel_values * self.scale
            self.forward_states.append((torch.is_grad_enabled(), logits.requires_grad, logits.grad_fn))
            return SimpleNamespace(logits=logits)

    class Inputs(dict):
        def to(self, device):
            return {"pixel_values": self["pixel_values"].to(device)}

    def setUp(self):
        super().setUp()
        self.model = self.Classifier().eval()
        self.frames = {"mixed": [[2.0, 0.0], [0.0, 0.0], [0.0, 2.0]], "low": [[2.0, 0.0]], "high": [[0.0, 2.0]]}

        def processor(images, return_tensors):
            return self.Inputs(pixel_values=torch.tensor(images))

        def extract(video, *args):
            return [Mock(to_image=Mock(return_value=row)) for row in self.frames[video]]

        self.get_model = Mock(return_value=(self.model, processor))
        self.load_data = Mock(side_effect=lambda sample, context, keys, loader: (sample, {key: key for key in keys}))
        mocks = patch.multiple(
            VideoWatermarkFilter.__module__,
            get_model=self.get_model,
            load_data_with_context=self.load_data,
            extract_key_frames=extract,
            extract_video_frames_uniformly=extract,
            close_video=Mock(),
        )
        mocks.start()
        self.addCleanup(mocks.stop)

    def test_forward_disables_grad_and_restores_caller(self):
        op = VideoWatermarkFilter()
        with torch.enable_grad():
            op.compute_stats_single({"videos": ["mixed"], Fields.stats: {}})
            self.assertTrue(torch.is_grad_enabled())
        self.assertEqual(self.model.forward_states, [(False, False, None)])

    def test_reductions(self):
        probs = torch.softmax(torch.tensor(self.frames["mixed"]), dim=-1)[:, 1]
        for mode, expected, keep in (
            ("avg", probs.mean(), True),
            ("max", probs.max(), False),
            ("min", probs.min(), True),
        ):
            with self.subTest(mode=mode):
                op = VideoWatermarkFilter(reduce_mode=mode, frame_sampling_method="uniform")
                sample = op.compute_stats_single({"videos": ["mixed"], Fields.stats: {}})
                self.assertEqual(sample[Fields.stats][StatsKeys.video_watermark_prob], [float(expected)])
                self.assertEqual(op.process_single(sample), keep)

    def test_zero_frames(self):
        self.frames["empty"] = []
        op = VideoWatermarkFilter()
        sample = op.compute_stats_single({"videos": ["empty"], Fields.stats: {}})
        self.assertEqual(sample[Fields.stats][StatsKeys.video_watermark_prob], [0.0])
        self.assertTrue(op.process_single(sample))
        self.assertEqual(self.model.forward_states, [])

    def test_empty_video_list(self):
        op = VideoWatermarkFilter()
        sample = op.compute_stats_single({"videos": [], Fields.stats: {}})
        scores = sample[Fields.stats][StatsKeys.video_watermark_prob]
        self.assertIsInstance(scores, np.ndarray)
        self.assertEqual(len(scores), 0)
        self.assertTrue(op.process_single(sample))
        self.get_model.assert_not_called()
        self.load_data.assert_not_called()

    def test_multi_video_strategies(self):
        videos = ["low", "high"]
        expected = [float(torch.softmax(torch.tensor(self.frames[key]), dim=-1)[0, 1]) for key in videos]
        for strategy, keep in (("any", True), ("all", False)):
            with self.subTest(strategy=strategy):
                op = VideoWatermarkFilter(any_or_all=strategy)
                sample = op.compute_stats_single({"videos": videos, Fields.stats: {}})
                self.assertEqual(sample[Fields.stats][StatsKeys.video_watermark_prob], expected)
                self.assertEqual(op.process_single(sample), keep)

    def test_cached_stats(self):
        cached = [0.25]
        sample = {"videos": ["mixed"], Fields.stats: {StatsKeys.video_watermark_prob: cached}}
        self.assertIs(VideoWatermarkFilter().compute_stats_single(sample), sample)
        self.assertIs(sample[Fields.stats][StatsKeys.video_watermark_prob], cached)
        self.get_model.assert_not_called()
        self.load_data.assert_not_called()


if __name__ == '__main__':
    unittest.main()
