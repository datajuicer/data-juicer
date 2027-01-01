import unittest

from datasets import Dataset

from data_juicer.utils.sample import random_sample, ratio_to_count
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RandomSampleTest(DataJuicerTestCaseBase):
    """Test random_sample: subset selection by weight or number."""

    def _make_dataset(self, num_rows):
        return Dataset.from_dict({"text": [f"row{i}" for i in range(num_rows)]})

    def test_sample_by_weight(self):
        ds = self._make_dataset(10)
        result = random_sample(ds, weight=0.5)
        self.assertEqual(len(result), 5)

    def test_sample_by_number(self):
        ds = self._make_dataset(10)
        result = random_sample(ds, sample_number=3)
        self.assertEqual(len(result), 3)

    def test_number_overrides_weight(self):
        """When sample_number > 0, it takes precedence over weight."""
        ds = self._make_dataset(10)
        result = random_sample(ds, weight=0.1, sample_number=7)
        self.assertEqual(len(result), 7)

    def test_full_dataset_returns_same(self):
        """weight=1.0 with full dataset returns the original dataset."""
        ds = self._make_dataset(10)
        result = random_sample(ds, weight=1.0)
        self.assertIs(result, ds)

    def test_default_seed_is_42(self):
        """Two calls without seed should produce identical results."""
        ds = self._make_dataset(20)
        r1 = random_sample(ds, weight=0.5)
        r2 = random_sample(ds, weight=0.5)
        self.assertEqual(r1["text"], r2["text"])

    def test_different_seeds_differ(self):
        ds = self._make_dataset(20)
        r1 = random_sample(ds, weight=0.5, seed=1)
        r2 = random_sample(ds, weight=0.5, seed=2)
        self.assertNotEqual(r1["text"], r2["text"])

    def test_upsample_repeats(self):
        """sample_number > dataset size should repeat rows."""
        ds = self._make_dataset(3)
        result = random_sample(ds, sample_number=7)
        self.assertEqual(len(result), 7)

    def test_upsample_matches_seeded_cycles(self):
        dataset = self._make_dataset(10)
        for source in (dataset, dataset.shuffle(seed=19)):
            for sample_number in (11, 20, 21):
                with self.subTest(sample_number=sample_number):
                    expected = source.shuffle(seed=42).select([i % len(source) for i in range(sample_number)])
                    result = random_sample(source, sample_number=sample_number)
                    self.assertEqual(list(result["text"]), list(expected["text"]))

    def test_weight_zero(self):
        """weight=0 with sample_number=0 → ceil(0)=0 → empty subset."""
        ds = self._make_dataset(10)
        result = random_sample(ds, weight=0.0, sample_number=0)
        self.assertEqual(len(result), 0)

    def test_fractional_weight_rounds_up(self):
        """np.ceil ensures partial rows round up."""
        ds = self._make_dataset(10)
        result = random_sample(ds, weight=0.15)
        # ceil(10 * 0.15) = ceil(1.5) = 2
        self.assertEqual(len(result), 2)

    def test_ratio_to_count_ignores_float_representation_error(self):
        cases = (
            (0.29, 100, False, 29),  # 0.29 * 100 == 28.999999999999996
            (0.57, 100, False, 57),
            (0.07, 100, True, 7),  # 0.07 * 100 == 7.000000000000001
            (0.55, 100, True, 55),
            (0.15, 10, True, 2),
            (0.15, 10, False, 1),
            (1 / 3, 3, False, 1),
            (1 / 3, 10, True, 4),
            (0.0, 10, True, 0),
            (1.0, 7, False, 7),
            (2.5, 4, False, 10),
            (1e-9, 10, True, 1),
            (1e-9, 10, False, 0),
        )
        for ratio, total, round_up, expected in cases:
            with self.subTest(ratio=ratio, total=total, round_up=round_up):
                self.assertEqual(ratio_to_count(ratio, total, round_up=round_up), expected)

    def test_weight_float_error_does_not_add_a_row(self):
        ds = self._make_dataset(100)
        for weight, expected in ((0.07, 7), (0.14, 14), (0.28, 28), (0.55, 55)):
            with self.subTest(weight=weight):
                result = random_sample(ds, weight=weight)
                self.assertEqual(result["text"], ds.shuffle(seed=42).select(range(expected))["text"])

    def test_matches_shuffle_selection_for_same_seed(self):
        """The fast path must keep the rows `shuffle(seed).select()` returns."""
        ds = self._make_dataset(10)
        for sample_number in (3, 7):
            for seed in (0, 1, 123):
                result = random_sample(ds, sample_number=sample_number, seed=seed)
                expected = ds.shuffle(seed=seed).select(range(sample_number))
                self.assertEqual(result["text"], expected["text"])


if __name__ == "__main__":
    unittest.main()
