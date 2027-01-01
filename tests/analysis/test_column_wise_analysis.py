import os
import unittest
from collections import Counter
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from wordcloud import WordCloud

from data_juicer.core.data import NestedDataset
from data_juicer.analysis import CorrelationAnalysis, OverallAnalysis
from data_juicer.analysis.column_wise_analysis import get_row_col, ColumnWiseAnalysis
from data_juicer.utils.constant import DEFAULT_PREFIX, Fields, MetaKeys, StatsKeys

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class GetRowColFuncTest(DataJuicerTestCaseBase):

    def _run_test_data(self, data):
        for args, truth in data.items():
            res = get_row_col(*args)
            self.assertEqual(res, truth)

    def test_normal_func(self):
        test_data = {
            (4, 2): (2, 2, [(0, 0), (0, 1), (1, 0), (1, 1)]),
            (3, 3): (3, 1, [(0, 0), (1, 0), (2, 0)]),
        }
        self._run_test_data(test_data)

    def test_marginal_total_num(self):
        test_data = {
            (1, 1): (1, 1, [(0, 0)]),
            (0, 1): (0, 0, []),
            (-1, 1): (0, 0, []),
        }
        self._run_test_data(test_data)

    def test_marginal_factor(self):
        test_data = {
            (4, 0): (0, 0, []),
            (4, -1): (0, 0, []),
            (4, 1): (2, 2, [(0, 0), (0, 1), (1, 0), (1, 1)]),
        }
        self._run_test_data(test_data)


class ColumnWiseAnalysisTest(DataJuicerTestCaseBase):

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
        self.dataset_3_sample = NestedDataset.from_list(data_list)

        data_list.append({
            Fields.meta: {
                f'{DEFAULT_PREFIX}meta_str1': 'robot',
                f'{DEFAULT_PREFIX}meta_str2': 'sft',
                'meta_str3': 'edu',
            },
            Fields.stats: {
                'stats_num_list': [13, 14, 15],
                'stats_num': 2.1,
                'stats_str': 'it',
            }
        })
        self.dataset_4_sample = NestedDataset.from_list(data_list)
        self.temp_output_path = 'tmp/test_column_wise_analysis/'

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            os.system(f'rm -rf {self.temp_output_path}')

        super().tearDown()

    def test_init(self):
        column_wise_analysis = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path)
        # test if the non-tag columns are removed
        self.assertNotIn('meta_str3', column_wise_analysis.meta.columns)
        self.assertIn(f'{DEFAULT_PREFIX}meta_str1',
                      column_wise_analysis.meta.columns)
        self.assertIn(f'{DEFAULT_PREFIX}meta_str2',
                      column_wise_analysis.meta.columns)
        # test if overall_result is None
        self.assertIsInstance(column_wise_analysis.overall_result, pd.DataFrame)
        self.assertEqual(column_wise_analysis.save_stats_in_one_file, True)

        # test for specify overall_result
        column_wise_analysis = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path, overall_result='temp_palceholder')
        self.assertEqual(column_wise_analysis.overall_result, 'temp_palceholder')
        # test for save_stats_in_one_file is False
        column_wise_analysis = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path, save_stats_in_one_file=False)
        self.assertEqual(column_wise_analysis.save_stats_in_one_file, False)

        # test number of stats and meta
        self.assertEqual(len(column_wise_analysis.stats), 3)
        self.assertEqual(len(column_wise_analysis.meta), 3)
        self.assertEqual(len(column_wise_analysis.stats.columns), 3)
        self.assertEqual(len(column_wise_analysis.meta.columns), 2)

    def test_basic_analyze(self):
        # test basic analyze
        column_wise_analysis_3_sample = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path)
        column_wise_analysis_3_sample.analyze()
        self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'all-stats.png')))

    def test_skip_export(self):
        # test skip_export
        column_wise_analysis_4_sample = ColumnWiseAnalysis(
            self.dataset_4_sample, self.temp_output_path)
        column_wise_analysis_4_sample.analyze(skip_export=True)
        for stats in column_wise_analysis_4_sample.stats.columns:
            self.assertFalse(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-hist.png')))
            self.assertFalse(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-box.png')))
        for meta in column_wise_analysis_4_sample.meta.columns:
            self.assertFalse(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-hist.png')))
            self.assertFalse(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-wordcloud.png')))

    def test_not_save_stats_in_one_file(self):
        # test analyze with save_stats_in_one_file is False
        column_wise_analysis_3_sample = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path,
            save_stats_in_one_file=False)
        column_wise_analysis_3_sample.analyze()
        for stats in column_wise_analysis_3_sample.stats.columns:
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-hist.png')))
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-box.png'))
                            or os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-wordcloud.png')))
        for meta in column_wise_analysis_3_sample.meta.columns:
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-hist.png')))
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-wordcloud.png')))

    def test_save_stats_in_one_file(self):
        # test analyze with percentiles is True
        column_wise_analysis_3_sample = ColumnWiseAnalysis(
            self.dataset_3_sample, self.temp_output_path,
            save_stats_in_one_file=False)
        column_wise_analysis_3_sample.analyze(show_percentiles=True)
        for stats in column_wise_analysis_3_sample.stats.columns:
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-hist.png')))
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-box.png'))
                            or os.path.exists(
                os.path.join(self.temp_output_path, f'{stats}-wordcloud.png')))
        for meta in column_wise_analysis_3_sample.meta.columns:
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-hist.png')))
            self.assertTrue(os.path.exists(
                os.path.join(self.temp_output_path, f'{meta}-wordcloud.png')))

    def test_samples_without_values_are_skipped(self):
        # e.g. image filters write an empty list for samples without images and
        # llm_extract_mapper writes None for samples without text
        dataset = NestedDataset.from_list([
            {Fields.stats: {'ratios': ratios, 'num': num},
             Fields.meta: {f'{DEFAULT_PREFIX}lang': lang, f'{DEFAULT_PREFIX}topics': topics}}
            for ratios, num, lang, topics in [
                ([1.0, 2.0], 1.0, 'zh', ['cat', 'dog']),
                ([], None, None, []),
                ([3.0], 3.0, 'en', ['cat']),
            ]
        ])
        for save_stats_in_one_file in [True, False]:
            with self.subTest(save_stats_in_one_file=save_stats_in_one_file):
                medians = []
                words = set()
                draw_boxplot = Axes.boxplot
                draw_words = WordCloud.generate_from_frequencies

                def record_boxplot(ax, data, *args, **kwargs):
                    result = draw_boxplot(ax, data, *args, **kwargs)
                    medians.append(result['medians'][0].get_ydata()[0])
                    return result

                def record_words(wc, frequencies, *args, **kwargs):
                    words.update(frequencies)
                    return draw_words(wc, frequencies, *args, **kwargs)

                analysis = ColumnWiseAnalysis(
                    dataset, self.temp_output_path,
                    save_stats_in_one_file=save_stats_in_one_file)
                with patch.object(Axes, 'boxplot', record_boxplot), \
                        patch.object(WordCloud, 'generate_from_frequencies', record_words):
                    analysis.analyze()

                self.assertCountEqual(medians, [2.0, 2.0])
                self.assertEqual(words, {'zh', 'en', 'cat', 'dog'})

    def test_sparse_boolean_lists_use_numeric_plots(self):
        dataset = NestedDataset.from_list([
            {Fields.stats: {'flag': flag}, Fields.meta: {}}
            for flag in [[True], [], None, [None], [False]]
        ])
        for combined in [True, False]:
            with self.subTest(combined=combined):
                analysis = ColumnWiseAnalysis(
                    dataset, self.temp_output_path, save_stats_in_one_file=combined)
                with patch.object(analysis, 'draw_box', wraps=analysis.draw_box) as box:
                    analysis.analyze()
                values = box.call_args.args[1]
                self.assertTrue(pd.api.types.is_integer_dtype(values))
                self.assertEqual(values.tolist(), [1, 0])
                files = ['all-stats.png'] if combined else ['flag-hist.png', 'flag-box.png']
                for name in files:
                    self.assertGreater(os.path.getsize(os.path.join(self.temp_output_path, name)), 0)

    def test_nested_list_column_is_skipped(self):
        # e.g. image_detection_yolo_mapper stores the class labels of each image
        dataset = NestedDataset.from_list([
            {Fields.stats: {'num': num}, Fields.meta: {MetaKeys.class_label_tag: labels}}
            for num, labels in [(1.0, [[0.0, 2.0], [1.0]]), (3.0, [[2.0]])]
        ])
        for save_stats_in_one_file in [True, False]:
            with self.subTest(save_stats_in_one_file=save_stats_in_one_file):
                analysis = ColumnWiseAnalysis(
                    dataset, self.temp_output_path,
                    save_stats_in_one_file=save_stats_in_one_file)
                self.assertEqual(list(analysis.overall_result.columns), ['num'])
                analysis.analyze()
                if save_stats_in_one_file:
                    self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'all-stats.png')))
                else:
                    self.assertTrue(os.path.exists(os.path.join(self.temp_output_path, 'num-hist.png')))
                    self.assertFalse(os.path.exists(
                        os.path.join(self.temp_output_path, f'{MetaKeys.class_label_tag}-hist.png')))

    def test_repeated_analysis_draws_on_new_figures(self):
        # insight mining runs the analyzer after every OP in the same process,
        # and a notebook may already have a figure open
        plt.close('all')
        user_fig, user_ax = plt.subplots()
        self.addCleanup(plt.close, user_fig)
        user_ax.plot([0, 1], [1, 0])
        overall = OverallAnalysis(self.dataset_3_sample, self.temp_output_path).analyze()

        saved = []
        save_figure = Figure.savefig

        def record_savefig(fig, fname, *args, **kwargs):
            saved.append((os.path.basename(fname), fig is user_fig, len(fig.axes)))
            return save_figure(fig, fname, *args, **kwargs)

        with patch.object(Figure, 'savefig', record_savefig):
            for _ in range(2):
                for save_stats_in_one_file in [False, True]:
                    ColumnWiseAnalysis(
                        self.dataset_3_sample, self.temp_output_path, overall_result=overall,
                        save_stats_in_one_file=save_stats_in_one_file).analyze()
                CorrelationAnalysis(self.dataset_3_sample, self.temp_output_path).analyze()

        column_plots = [s for s in saved if s[0].endswith(('-hist.png', '-box.png'))]
        # 5 histograms and 2 box plots in each round
        self.assertEqual(len(column_plots), 14)
        for name, on_user_fig, num_axes in column_plots:
            with self.subTest(name=name):
                self.assertFalse(on_user_fig)
                self.assertEqual(num_axes, 1)
        # the figure of the user is untouched and no figure is left open
        self.assertEqual(len(user_ax.lines), 1)
        self.assertEqual(plt.get_fignums(), [user_fig.number])

    def test_string_histogram_counts_each_category(self):
        # language_id_score_filter on a multilingual corpus: there are more
        # languages than the 10 recommended bins of 100 samples
        langs = ['en'] * 60 + ['zh'] * 15 + [f'l{i:02d}' for i in range(23)] + ['fr'] * 2
        dataset = NestedDataset.from_list([
            {Fields.stats: {StatsKeys.lang: lang, StatsKeys.lang_score: 0.9}} for lang in langs
        ])
        # matplotlib orders the categories by their first appearance
        expected = list(Counter(langs).values())
        for save_stats_in_one_file in [True, False]:
            with self.subTest(save_stats_in_one_file=save_stats_in_one_file):
                counts = []
                draw_hist = Axes.hist

                def record_hist(ax, x, *args, **kwargs):
                    result = draw_hist(ax, x, *args, **kwargs)
                    if not pd.api.types.is_numeric_dtype(pd.Series(x)):
                        counts.append(result[0].tolist())
                    return result

                analysis = ColumnWiseAnalysis(
                    dataset, self.temp_output_path,
                    save_stats_in_one_file=save_stats_in_one_file)
                with patch.object(Axes, 'hist', record_hist):
                    analysis.analyze()

                self.assertEqual(counts, [expected])

    def test_no_sample_has_values(self):
        # e.g. an image OP on a text-only dataset
        dataset = NestedDataset.from_dict({
            Fields.stats: [{'ratios': np.array([], dtype=np.float64)}] * 3,
            Fields.meta: [{}] * 3,
        })
        for save_stats_in_one_file in [True, False]:
            with self.subTest(save_stats_in_one_file=save_stats_in_one_file):
                ColumnWiseAnalysis(
                    dataset, self.temp_output_path,
                    save_stats_in_one_file=save_stats_in_one_file).analyze()

    def test_no_column_to_plot(self):
        # A tagging-only recipe or one with only per-image bounding boxes.
        for meta in [{'prompt_tokens': 3}, {MetaKeys.bbox_tag: [[[1.0, 2.0, 3.0, 4.0]]]}]:
            dataset = NestedDataset.from_list([
                {Fields.stats: {'score': None}, Fields.meta: meta},
            ] * 2)
            for combined in [True, False]:
                with self.subTest(meta=meta, combined=combined):
                    analysis = ColumnWiseAnalysis(
                        dataset, self.temp_output_path, save_stats_in_one_file=combined)
                    self.assertEqual(len(analysis.overall_result.columns), 0)
                    analysis.analyze()
                    self.assertFalse(any(f.endswith('.png') for f in os.listdir(self.temp_output_path)))


if __name__ == '__main__':
    unittest.main()
