import os
import unittest
from unittest.mock import Mock, patch

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.image_aesthetics_filter import \
    ImageAestheticsFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ImageAestheticsFilterTest(DataJuicerTestCaseBase):

    maxDiff = None

    data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..',
                             'data')
    img1_path = os.path.join(data_path, 'cat.jpg')
    img2_path = os.path.join(data_path, 'blip.jpg')
    img3_path = os.path.join(data_path, 'lena-face.jpg')

    model_id = \
        'shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE'

    # with shunk031/aesthetics-predictor-v2-sac-logos-ava1-l14-linearMSE
    # the img1, img2, img3 gets scores 0.4382, 0.5973, 0.5216 respectively

    def _run_image_aesthetics_filter(self,
                                     dataset: Dataset,
                                     target_list,
                                     op,
                                     num_proc=1):
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats, num_proc=num_proc)
        dataset = dataset.filter(op.process, num_proc=num_proc)
        dataset = dataset.remove_columns(Fields.stats)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_filter_small(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{'images': [self.img2_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id,
                                   min_score=0.55,
                                   max_score=1.0)
        self._run_image_aesthetics_filter(dataset, tgt_list, op)

    def test_filter_large(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{'images': [self.img1_path]}, {'images': [self.img3_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id,
                                   min_score=0.4,
                                   max_score=0.55)
        self._run_image_aesthetics_filter(dataset, tgt_list, op)

    def test_filter_multimodal(self):

        ds_list = [{
            'text': 'a test sentence',
            'images': []
        }, {
            'text': 'a test sentence',
            'images': [self.img1_path]
        }, {
            'text': 'a test sentence',
            'images': [self.img2_path]
        }, {
            'text': 'a test sentence',
            'images': [self.img3_path]
        }]
        tgt_list = [{
            'text': 'a test sentence',
            'images': []
        }, {
            'text': 'a test sentence',
            'images': [self.img2_path]
        }, {
            'text': 'a test sentence',
            'images': [self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id, )
        self._run_image_aesthetics_filter(dataset, tgt_list, op)

    def test_any(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id,
                                   any_or_all='any')
        self._run_image_aesthetics_filter(dataset, tgt_list, op)

    def test_all(self):

        ds_list = [{
            'images': [self.img1_path, self.img2_path]
        }, {
            'images': [self.img2_path, self.img3_path]
        }, {
            'images': [self.img1_path, self.img3_path]
        }]
        tgt_list = [{'images': [self.img2_path, self.img3_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id,
                                   any_or_all='all')
        self._run_image_aesthetics_filter(dataset, tgt_list, op)

    def test_filter_multi_process(self):

        ds_list = [{
            'images': [self.img1_path]
        }, {
            'images': [self.img2_path]
        }, {
            'images': [self.img3_path]
        }]
        tgt_list = [{'images': [self.img2_path]}, {'images': [self.img3_path]}]
        dataset = Dataset.from_list(ds_list)
        op = ImageAestheticsFilter(hf_scorer_model=self.model_id, )
        self._run_image_aesthetics_filter(dataset, tgt_list, op, num_proc=3)


class ImageAestheticsFilterDuplicatePathTest(unittest.TestCase):

    def setUp(self):
        import torch
        scores = {'img:a.png': 2.0, 'img:b.png': 8.0}

        def process_images(images, return_tensors):
            batch = Mock()
            batch.to.return_value = {'pixel_values': list(images)}
            return batch

        def predict(pixel_values):
            return Mock(logits=torch.tensor([[scores[i]] for i in pixel_values]))

        self.processor = Mock(side_effect=process_images)
        self.model = Mock(device='cpu', side_effect=predict)
        patches = patch.multiple(
            'data_juicer.ops.filter.image_aesthetics_filter',
            prepare_model=Mock(return_value='stub'),
            get_model=Mock(return_value=(self.model, self.processor)),
            load_image=Mock(side_effect=lambda key, **kw: f'img:{key}'),
        )
        patches.start()
        self.addCleanup(patches.stop)
        self.op = ImageAestheticsFilter(hf_scorer_model='aesthetics-predictor-stub')

    def _scores(self, paths):
        sample = {'images': paths, Fields.stats: {}}
        result = self.op.compute_stats_single(sample)
        return [round(s, 4) for s in result[Fields.stats][StatsKeys.image_aesthetics_scores]]

    def test_repeated_path(self):
        self.assertEqual(self._scores(['a.png', 'b.png', 'a.png']),
                         [0.2, 0.8, 0.2])

    def test_leading_duplicate(self):
        self.assertEqual(self._scores(['a.png', 'a.png', 'b.png']),
                         [0.2, 0.2, 0.8])

    def test_all_duplicates(self):
        self.assertEqual(self._scores(['a.png'] * 3), [0.2, 0.2, 0.2])

    def test_no_duplicates(self):
        self.assertEqual(self._scores(['b.png', 'a.png']), [0.8, 0.2])

    def test_filter_decision(self):
        # min_score default 0.5: a -> 0.2 (drop), b -> 0.8 (keep)
        all_op = ImageAestheticsFilter(hf_scorer_model='aesthetics-predictor-stub',
                                       any_or_all='all')
        sample = {'images': ['a.png', 'a.png'], Fields.stats: {}}
        sample = self.op.compute_stats_single(sample)
        self.assertFalse(self.op.process_single(sample))
        self.assertFalse(all_op.process_single(sample))
        sample = {'images': ['b.png', 'b.png', 'a.png'], Fields.stats: {}}
        sample = self.op.compute_stats_single(sample)
        self.assertTrue(self.op.process_single(sample))
        self.assertFalse(all_op.process_single(sample))


if __name__ == '__main__':
    unittest.main()
