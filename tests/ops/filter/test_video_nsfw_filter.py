# flake8: noqa: E501

import os
import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.utils.resource_utils import cuda_device_count
from data_juicer.ops.filter.video_nsfw_filter import VideoNSFWFilter
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class VideoNSFWFilterTest(DataJuicerTestCaseBase):

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')

    video1_path = os.path.join(data_path, 'video1.mp4')
    video2_path = os.path.join(data_path, 'video2.mp4')
    video3_path = os.path.join(data_path, 'video3.mp4')
    hf_nsfw_model = 'Falconsai/nsfw_image_detection'

    @classmethod
    def tearDownClass(cls) -> None:
        super().tearDownClass(cls.hf_nsfw_model)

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
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.1,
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
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.1,
                            frame_sampling_method='uniform',
                            video_backend='av',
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
        tgt_list = [{
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.9,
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
            'videos': [self.video1_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.0004,
                            frame_sampling_method='all_keyframes',
                            reduce_mode='min')
        self._run_filter(dataset, tgt_list, op)

    def test_any(self):

        ds_list = [{
            'videos': [self.video1_path, self.video3_path]
        }, {
            'videos': [self.video1_path, self.video2_path]
        }]
        tgt_list = [{
            'videos': [self.video1_path, self.video3_path]
        }]

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.01,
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
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.1,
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
            'videos': [self.video2_path]
        }, {
            'videos': [self.video3_path]
        }
        ]

        # set num_proc <= the number of CUDA if it is available
        num_proc = 2
        if cuda_device_count() == 1:
            num_proc = 1

        dataset = Dataset.from_list(ds_list)
        op = VideoNSFWFilter(hf_nsfw_model=self.hf_nsfw_model,
                            max_score=0.1,
                            frame_sampling_method='all_keyframes')
        self._run_filter(dataset, tgt_list, op, num_proc=num_proc)


class VideoNSFWFusionTest(unittest.TestCase):
    """The fused video cache holds PyAV containers, which this filter cannot read."""

    data_path = VideoNSFWFilterTest.data_path

    def test_fused_with_resolution_filter_matches_unfused(self):
        import json
        from unittest.mock import patch

        from data_juicer.ops.filter import video_nsfw_filter
        from data_juicer.ops.filter.video_resolution_filter import VideoResolutionFilter
        from data_juicer.ops.op_fusion import fuse_operators

        paths = [os.path.join(self.data_path, name) for name in ('video1.mp4', 'video2.mp4')]
        dataset = Dataset.from_dict({'videos': [[path] for path in paths]})
        # on a GPU the workers are started with forkserver, which drops the mocks
        options = {'num_proc': 1, 'auto_op_parallelism': False, 'skip_op_error': False, 'accelerator': 'cpu'}

        def operators(reverse):
            # no model is loaded: prepare_model, get_model and the scoring are mocked
            with patch.object(video_nsfw_filter, 'prepare_model', return_value='offline-model'):
                ops = [
                    VideoNSFWFilter(frame_sampling_method='all_keyframes', **options),
                    VideoResolutionFilter(min_width=600, **options),
                ]
            for op in ops:
                op._op_cfg = {op._name: {}}
            return list(reversed(ops)) if reverse else ops

        with patch.object(video_nsfw_filter, 'get_model', return_value=(None, None)), \
                patch.object(VideoNSFWFilter, '_calculate_score', return_value=0.1):
            for reverse in (False, True):
                with self.subTest(reverse=reverse):
                    expected = dataset.process(operators(reverse), open_monitor=False).to_list()
                    actual = dataset.process(fuse_operators(operators(reverse)), open_monitor=False).to_list()
                    for row in expected + actual:
                        if isinstance(row[Fields.stats], str):
                            row[Fields.stats] = json.loads(row[Fields.stats])
                    self.assertEqual([row['videos'] for row in expected], [[paths[0]]])
                    self.assertEqual(actual, expected)


if __name__ == '__main__':
    unittest.main()
