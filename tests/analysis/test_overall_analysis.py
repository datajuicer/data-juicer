import os
import unittest
import pandas as pd

from data_juicer.core.data import NestedDataset
from data_juicer.analysis.overall_analysis import OverallAnalysis, _single_column_analysis
from data_juicer.utils.constant import DEFAULT_PREFIX, Fields, MetaKeys

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class OverallAnalysisTest(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()

        data_list = [
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': 'human',
                    f'{DEFAULT_PREFIX}meta_str2': 'sft',
                    'meta_str3': 'code',
                },
                Fields.stats: {
                    'stats_num_list': [4, 5, 6],
                    'stats_num': 3.1,
                    'stats_str': 'zh',
                }
            },
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': 'assistant',
                    f'{DEFAULT_PREFIX}meta_str2': 'rlhf',
                    'meta_str3': 'math',
                },
                Fields.stats: {
                    'stats_num_list': [7, 8, 9],
                    'stats_num': 4.1,
                    'stats_str': 'en',
                }
            },
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': 'system',
                    f'{DEFAULT_PREFIX}meta_str2': 'dpo',
                    'meta_str3': 'reasoning',
                },
                Fields.stats: {
                    'stats_num_list': [10, 11, 12],
                    'stats_num': 5.1,
                    'stats_str': 'fr',
                }
            },
        ]
        self.dataset = NestedDataset.from_list(data_list)
        invalid_data_list = [
            {
                Fields.stats: {
                    'invalid_dict': {'lang': 'fr'},
                }
            },
            {
                Fields.stats: {
                    'invalid_dict': {'lang': 'zh'},
                }
            },
        ]
        self.invalid_dataset = NestedDataset.from_list(invalid_data_list)
        # the first sample misses its tags (e.g. an OP failed on it), while the
        # rest of each column is perfectly analyzable
        first_null_data_list = [
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': None,
                },
                Fields.stats: {
                    'stats_num_list': None,
                    'stats_str': None,
                }
            },
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': 'assistant',
                },
                Fields.stats: {
                    'stats_num_list': [7, 8, 9],
                    'stats_str': 'en',
                }
            },
            {
                Fields.meta: {
                    f'{DEFAULT_PREFIX}meta_str1': 'system',
                },
                Fields.stats: {
                    'stats_num_list': [10, 11, 12],
                    'stats_str': 'fr',
                }
            },
        ]
        self.first_null_dataset = NestedDataset.from_list(first_null_data_list)
        all_null_data_list = [
            {Fields.stats: {'stats_str': None}},
            {Fields.stats: {'stats_str': None}},
        ]
        self.all_null_dataset = NestedDataset.from_list(all_null_data_list)
        self.temp_output_path = 'tmp/test_overall_analysis/'

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            os.system(f'rm -rf {self.temp_output_path}')

        super().tearDown()

    def test_single_column_analysis(self):
        df = self.dataset.flatten().to_pandas()
        res = _single_column_analysis(df[f'{Fields.stats}.stats_num'])
        self.assertIsInstance(res, pd.Series)
        self.assertIn('min', res.index)
        self.assertIn('max', res.index)
        self.assertIn('mean', res.index)
        self.assertIn('std', res.index)

    def test_analyze(self):
        overall_analysis = OverallAnalysis(self.dataset, self.temp_output_path)
        res = overall_analysis.analyze()
        self.assertIsInstance(res, pd.DataFrame)
        self.assertIn('stats_num', res.columns)
        self.assertIn(f'{DEFAULT_PREFIX}meta_str1', res.columns)
        self.assertNotIn('meta_str3', res.columns)
        self.assertEqual(len(res.columns), 5)
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'overall.csv')))
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'overall.md')))

    def test_invalid_dataset(self):
        overall_analysis = OverallAnalysis(self.invalid_dataset, self.temp_output_path)
        res = overall_analysis.analyze()
        self.assertIsInstance(res, pd.DataFrame)
        self.assertEqual(len(res.columns), 0)
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'overall.csv')))
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'overall.md')))

    def test_first_row_is_null(self):
        # a missing value in the first row must not disqualify the whole column
        overall_analysis = OverallAnalysis(self.first_null_dataset, self.temp_output_path)
        res = overall_analysis.analyze()
        self.assertIn('stats_str', res.columns)
        self.assertIn('stats_num_list', res.columns)
        self.assertIn(f'{DEFAULT_PREFIX}meta_str1', res.columns)
        # the 2 remaining valid values are still counted
        self.assertEqual(res.loc['count', 'stats_str'], 2)
        self.assertEqual(res.loc['count', f'{DEFAULT_PREFIX}meta_str1'], 2)
        self.assertEqual(res.loc['count', 'stats_num_list'], 6)

    def test_all_null_column(self):
        # a column without any valid value is still skipped
        overall_analysis = OverallAnalysis(self.all_null_dataset, self.temp_output_path)
        res = overall_analysis.analyze()
        self.assertNotIn('stats_str', res.columns)

    def test_nested_list_column(self):
        # e.g. image_detection_yolo_mapper stores the class labels and boxes of
        # each image, so a sample holds a list of lists. Their inner lists are
        # neither numbers nor strings, so these columns are skipped like other
        # unsupported types
        dataset = NestedDataset.from_list([
            {
                Fields.meta: {
                    MetaKeys.class_label_tag: labels,
                    MetaKeys.bbox_tag: boxes,
                },
                Fields.stats: {
                    'stats_num': num,
                    'ratios': [num] if num else [],
                    'stats_dict_list': dicts,
                }
            }
            for labels, boxes, num, dicts in [
                ([], [], None, []),
                ([[0.0, 2.0], [1.0]], [[[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]], [[1.0, 1.0, 2.0, 2.0]]],
                 1.0, [{'lang': 'en'}]),
                ([[2.0]], [[[0.0, 0.0, 4.0, 4.0]]], 2.0, [{'lang': 'zh'}, {'lang': 'fr'}]),
            ]
        ])
        overall_analysis = OverallAnalysis(dataset, self.temp_output_path)
        res = overall_analysis.analyze()
        self.assertCountEqual(res.columns, ['stats_num', 'ratios'])
        self.assertEqual(res.loc['count', 'ratios'], 2)
        self.assertEqual(res.loc['count', 'stats_num'], 2)


if __name__ == '__main__':
    unittest.main()
