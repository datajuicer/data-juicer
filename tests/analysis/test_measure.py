import os
import torch
import unittest

import numpy as np
import torch.distributions as td

from data_juicer.analysis.measure import Measure, KLDivMeasure, EntropyMeasure, CrossEntropyMeasure, JSDivMeasure, RelatedTTestMeasure

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class MeasureTest(DataJuicerTestCaseBase):

    def setUp(self) -> None:
        super().setUp()

        self.temp_output_path = 'tmp/test_measure/'
        if not os.path.exists(self.temp_output_path):
            os.makedirs(self.temp_output_path)

    def tearDown(self):
        if os.path.exists(self.temp_output_path):
            os.system(f'rm -rf {self.temp_output_path}')

        super().tearDown()

    def test_convert_to_tensor(self):
        measure = Measure()

        # tensor to tensor
        x = torch.rand((16, 3, 224, 224), dtype=torch.float32)
        self.assertTrue(measure._convert_to_tensor(x).equal(x))
        # categorical to tensor
        cat = td.Categorical(torch.rand((16, 4096)))
        self.assertTrue(measure._convert_to_tensor(cat).equal(cat.probs))
        # file to tensor
        torch.save(x, os.path.join(self.temp_output_path, 'temp_tensor.pt'))
        self.assertTrue(measure._convert_to_tensor(os.path.join(self.temp_output_path, 'temp_tensor.pt')).equal(x))
        # scalar
        self.assertTrue(measure._convert_to_tensor(1.0).equal(torch.tensor(1.0)))
        # list/tuple
        self.assertTrue(measure._convert_to_tensor([1, 2]).equal(torch.tensor([1, 2])))

    def test_convert_to_categorical(self):
        measure = Measure()

        # tensor to categorical
        x = torch.rand((16, 4096), dtype=torch.float32)
        self.assertIsInstance(measure._convert_to_categorical(x), td.Categorical)
        # categorical to categorical
        cat = td.Categorical(torch.rand((16, 4096)))
        self.assertIsInstance(measure._convert_to_categorical(cat), td.Categorical)
        # file to tensor
        torch.save(x, os.path.join(self.temp_output_path, 'temp_tensor.pt'))
        self.assertIsInstance(measure._convert_to_categorical(os.path.join(self.temp_output_path, 'temp_tensor.pt')), td.Categorical)
        # scalar: ValueError
        with self.assertRaises(ValueError):
            _ = measure._convert_to_categorical(1.0)
        # list/tuple
        self.assertIsInstance(measure._convert_to_categorical([1, 2]), td.Categorical)

    def test_convert_to_ndarray(self):
        measure = Measure()

        # tensor to tensor
        x = torch.rand((16, 3, 224, 224), dtype=torch.float32)
        self.assertIsInstance(measure._convert_to_ndarray(x), np.ndarray)
        # categorical to tensor
        cat = td.Categorical(torch.rand((16, 4096)))
        self.assertIsInstance(measure._convert_to_ndarray(cat), np.ndarray)
        # file to tensor
        torch.save(x, os.path.join(self.temp_output_path, 'temp_tensor.pt'))
        self.assertIsInstance(measure._convert_to_ndarray(os.path.join(self.temp_output_path, 'temp_tensor.pt')), np.ndarray)
        # scalar
        self.assertIsInstance(measure._convert_to_ndarray(1.0), np.ndarray)
        # list/tuple
        self.assertIsInstance(measure._convert_to_ndarray([1, 2]), np.ndarray)


class KLDivMeasureTest(DataJuicerTestCaseBase):

    def test_measure(self):
        dis1 = [0.1, 0.2, 0.3, 0.4]
        dis2 = [0.1, 0.2, 0.3, 0.4]
        dis3 = [0.4, 0.25, 0.3, 0.05]

        measure = KLDivMeasure()
        self.assertEqual(measure.measure(dis1, dis2).item(), 0.0)
        self.assertEqual(measure.measure(dis2, dis1).item(), 0.0)
        self.assertAlmostEqual(measure.measure(dis1, dis3).item(), 0.6485, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis3, dis1).item(), 0.5063, delta=1e-4)

class JSDivMeasureTest(DataJuicerTestCaseBase):

    def test_disjoint_counts_have_maximal_divergence(self):
        # Each corpus contributes half the mixture regardless of token count.
        self.assertAlmostEqual(JSDivMeasure()([9, 0], [0, 1]).item(), np.log(2), places=6)

    def test_counts_match_categorical_inputs_per_batch(self):
        p = torch.tensor([[9, 1], [3, 1]])
        q = torch.tensor([[1, 1], [1, 9]])
        measure = JSDivMeasure()
        expected = measure(td.Categorical(p), td.Categorical(q))
        torch.testing.assert_close(measure(p, q), expected)
        torch.testing.assert_close(measure(td.Categorical(p), q), expected)

    def test_measure(self):
        dis1 = [0.1, 0.2, 0.3, 0.4]
        dis2 = [0.1, 0.2, 0.3, 0.4]
        dis3 = [0.4, 0.25, 0.3, 0.05]

        measure = JSDivMeasure()
        self.assertEqual(measure.measure(dis1, dis2).item(), 0.0)
        self.assertEqual(measure.measure(dis2, dis1).item(), 0.0)
        self.assertAlmostEqual(measure.measure(dis1, dis3).item(), 0.1270, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis3, dis1).item(), 0.1270, delta=1e-4)

class CrossEntropyMeasureTest(DataJuicerTestCaseBase):

    def test_measure(self):
        dis1 = [0.1, 0.2, 0.3, 0.4]
        dis2 = [0.1, 0.2, 0.3, 0.4]
        dis3 = [0.4, 0.25, 0.3, 0.05]

        measure = CrossEntropyMeasure()
        self.assertAlmostEqual(measure.measure(dis1, dis2).item(), 1.2799, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis2, dis1).item(), 1.2799, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis1, dis3).item(), 1.9284, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis3, dis1).item(), 1.7304, delta=1e-4)

class EntropyMeasureTest(DataJuicerTestCaseBase):

    def test_measure(self):
        dis1 = [0.1, 0.2, 0.3, 0.4]
        dis2 = [0.1, 0.2, 0.3, 0.4]
        dis3 = [0.4, 0.25, 0.3, 0.05]

        measure = EntropyMeasure()
        self.assertAlmostEqual(measure.measure(dis1).item(), 1.2799, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis2).item(), 1.2799, delta=1e-4)
        self.assertAlmostEqual(measure.measure(dis3).item(), 1.2241, delta=1e-4)

class RelatedTTestMeasureTest(DataJuicerTestCaseBase):

    def test_measure_discrete(self):
        feat1 = [[['a'], ['b', 'c']], 'e', 'g', 'e', 'h']
        feat2 = ['a', 'b', 'd', 'a', ['f', ['b', 'a']]]
        measure = RelatedTTestMeasure()
        res = measure.measure(feat1, feat2)
        # chi-square test on the 2 x 8 table of category counts
        self.assertEqual(res.dof, 7)
        self.assertAlmostEqual(res.statistic, 8.3333, delta=1e-4)
        self.assertAlmostEqual(res.pvalue, 0.3041, delta=1e-4)

    def test_measure_continuous(self):
        feat1 = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
        feat2 = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        measure = RelatedTTestMeasure()
        res = measure.measure(feat1, feat2)
        # Welch's t-test on the raw values
        self.assertAlmostEqual(res.statistic, -2.5981, delta=1e-4)
        self.assertAlmostEqual(res.pvalue, 0.0233, delta=1e-4)
        self.assertAlmostEqual(res.df, 12.0, delta=1e-4)

    def test_measure_continuous_shift_with_same_size(self):
        # e.g. a mapper changes every value but keeps the number of samples
        feat1 = np.random.default_rng(0).normal(100, 10, 2000)
        measure = RelatedTTestMeasure()
        self.assertLess(measure.measure(feat1.tolist(), (feat1 + 5).tolist()).pvalue, 0.05)
        self.assertLess(measure.measure(feat1.tolist(), (feat1 * 2).tolist()).pvalue, 0.05)

    def test_measure_continuous_subsample_without_shift(self):
        # e.g. a filter drops a uniform random 30% of the samples
        rng = np.random.default_rng(0)
        feat1 = rng.normal(100, 10, 2000)
        feat2 = rng.permutation(feat1)[:1400]
        measure = RelatedTTestMeasure()
        self.assertGreater(measure.measure(feat1.tolist(), feat2.tolist()).pvalue, 0.05)

    def test_measure_discrete_proportion_change_with_same_size(self):
        feat1 = ['en'] * 900 + ['zh'] * 100
        feat2 = ['en'] * 100 + ['zh'] * 900
        measure = RelatedTTestMeasure()
        self.assertLess(measure.measure(feat1, feat2).pvalue, 0.05)

    def test_measure_discrete_subsample_without_change(self):
        feat1 = ['en'] * 900 + ['zh'] * 100
        feat2 = ['en'] * 450 + ['zh'] * 50
        measure = RelatedTTestMeasure()
        res = measure.measure(feat1, feat2)
        self.assertAlmostEqual(res.statistic, 0.0)
        self.assertAlmostEqual(res.pvalue, 1.0)

    def test_measure_identical(self):
        measure = RelatedTTestMeasure()
        feat = np.random.default_rng(0).normal(100, 10, 2000).tolist()
        for feat1, feat2 in [
            (feat, list(feat)),
            ([3.0] * 10, [3.0] * 10),
            (['a', 'b', 'a'], ['a', 'b', 'a']),
            (['a'] * 5, ['a'] * 5),
        ]:
            res = measure.measure(feat1, feat2)
            self.assertAlmostEqual(res.statistic, 0.0)
            self.assertAlmostEqual(res.pvalue, 1.0)

    def test_measure_empty(self):
        measure = RelatedTTestMeasure()
        for feat1, feat2 in [([], [1.0, 2.0]), ([1.0, 2.0], []), ([[]], [['a']])]:
            res = measure.measure(feat1, feat2)
            self.assertEqual(res.statistic, 0.0)
            self.assertEqual(res.pvalue, 1.0)

    def test_measure_discrete_ignores_missing(self):
        measure = RelatedTTestMeasure()
        expected = measure.measure(['en', 'zh', 'en'], ['en', 'en', 'zh'])
        for feat1, feat2 in [
            ([None, 'en', 'zh', 'en'], ['en', 'en', 'zh']),
            (['en', None, 'zh', 'en'], ['en', 'en', None, 'zh']),
            ([float('nan'), 'en', 'zh', 'en'], ['en', np.nan, 'en', 'zh']),
            ([[None], ['en', 'zh'], ['en']], ['en', 'zh', 'en']),
        ]:
            res = measure.measure(feat1, feat2)
            self.assertEqual(res.dof, expected.dof)
            self.assertAlmostEqual(res.statistic, expected.statistic)
            self.assertAlmostEqual(res.pvalue, expected.pvalue)

        # literal 'nan' strings remain valid categories
        res_literal = measure.measure(['en', 'nan'], ['en', 'zh'])
        self.assertEqual(res_literal.dof, 2)

        for feat1, feat2 in [([None, None], ['en', 'zh']), (['en', 'zh'], [None, np.nan])]:
            res = measure.measure(feat1, feat2)
            self.assertEqual(res.statistic, 0.0)
            self.assertEqual(res.pvalue, 1.0)

    def test_measure_continuous_ignores_missing(self):
        measure = RelatedTTestMeasure()
        clean_a = [1.0, 2.0, 3.0, 4.0]
        clean_b = [100.0, 101.0, 102.0, 103.0]
        expected = measure.measure(clean_a, clean_b)
        for feat1, feat2 in [
            ([None] + clean_a, clean_b),
            ([1.0, float('nan'), 2.0, 3.0, 4.0], [100.0, np.float32('nan'), 101.0, 102.0, 103.0]),
            ([[None, 1.0], [2.0, 3.0], [4.0]], [[100.0, 101.0], [None], [102.0, 103.0]]),
        ]:
            res = measure.measure(feat1, feat2)
            self.assertAlmostEqual(res.statistic, expected.statistic)
            self.assertAlmostEqual(res.pvalue, expected.pvalue)
            self.assertLess(res.pvalue, 0.05)

        for feat1, feat2 in [([None, np.nan], clean_b), (clean_a, [None, float('nan')])]:
            res = measure.measure(feat1, feat2)
            self.assertEqual(res.statistic, 0.0)
            self.assertEqual(res.pvalue, 1.0)

        # zeros and booleans are kept as valid numeric values
        self.assertLess(measure.measure([0, 0.0, False], [1.0, 1.0, True]).pvalue, 0.05)


if __name__ == '__main__':
    unittest.main()
