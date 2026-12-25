import random
import unittest
from collections import Counter

import yaml
from datasets import Dataset

from data_juicer.core.data import NestedDataset
from data_juicer.ops.load import load_ops
from data_juicer.ops.selector.stratified_field_selector import (
    StratifiedFieldSelector,
    allocate_stratified_counts,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def _language_dataset():
    # 600 en, 300 zh, 90 fr and 10 sw rows in a fixed shuffled order.
    langs = ["en"] * 600 + ["zh"] * 300 + ["fr"] * 90 + ["sw"] * 10
    random.Random(0).shuffle(langs)
    return Dataset.from_dict({"id": list(range(len(langs))), "lang": langs})


class AllocateStratifiedCountsTest(DataJuicerTestCaseBase):

    def test_proportional_allocation_uses_largest_remainders(self):
        self.assertEqual(allocate_stratified_counts([50, 30, 20], 10), [5, 3, 2])
        # Exact quotas are 3.5, 2.1 and 1.4: the extra row goes to 3.5.
        self.assertEqual(allocate_stratified_counts([5, 3, 2], 7), [4, 2, 1])
        # Equal remainders go to the strata listed first.
        self.assertEqual(allocate_stratified_counts([1, 1, 1], 2), [1, 1, 0])
        self.assertEqual(allocate_stratified_counts([4, 6], 0), [0, 0])
        self.assertEqual(allocate_stratified_counts([4, 6], 10), [4, 6])
        self.assertEqual(allocate_stratified_counts([], 0), [])

    def test_min_per_stratum_keeps_small_groups(self):
        self.assertEqual(allocate_stratified_counts([90, 9, 1], 10), [9, 1, 0])
        self.assertEqual(allocate_stratified_counts([90, 9, 1], 10, min_per_stratum=2), [7, 2, 1])

    def test_invalid_budgets_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "min_per_stratum=1 keeps 3 rows"):
            allocate_stratified_counts([5, 5, 5], 2, min_per_stratum=1)
        with self.assertRaisesRegex(ValueError, "Cannot select 11 rows from 10 rows"):
            allocate_stratified_counts([4, 6], 11)
        with self.assertRaises(ValueError):
            allocate_stratified_counts([4, 6], -1)

    def test_random_cases_keep_totals_bounds_and_quotas(self):
        rng = random.Random(7)
        for _ in range(500):
            sizes = [rng.randint(1, 50) for _ in range(rng.randint(1, 8))]
            total = rng.randint(0, sum(sizes))
            minimum = rng.randint(0, 5)
            if sum(min(minimum, size) for size in sizes) > total:
                minimum = 0
            counts = allocate_stratified_counts(sizes, total, minimum)
            plain = allocate_stratified_counts(sizes, total)
            with self.subTest(sizes=sizes, total=total, minimum=minimum):
                self.assertEqual(sum(counts), total)
                for size, count in zip(sizes, counts):
                    self.assertLessEqual(min(minimum, size), count)
                    self.assertLessEqual(count, size)
                for size, count in zip(sizes, plain):
                    self.assertLess(abs(count * sum(sizes) - total * size), sum(sizes))
                # The minimum changes nothing when every quota already meets it.
                if all(total * size >= min(minimum, size) * sum(sizes) for size in sizes):
                    self.assertEqual(counts, plain)
                # Raising small strata never lifts another stratum a full row above its quota.
                for size, count in zip(sizes, counts):
                    if count > minimum:
                        self.assertLess(count * sum(sizes), total * size + sum(sizes))


class StratifiedFieldSelectorTest(DataJuicerTestCaseBase):

    def test_keeps_each_language_share(self):
        dataset = _language_dataset()
        result = StratifiedFieldSelector(field_key="lang", select_num=100).process(dataset)
        self.assertEqual(Counter(result["lang"]), {"en": 60, "zh": 30, "fr": 9, "sw": 1})
        ids = result["id"]
        self.assertEqual(ids, sorted(set(ids)))
        for row in result:
            self.assertEqual(dataset[row["id"]], row)

    def test_seed_reproduces_and_changes_rows_not_counts(self):
        dataset = _language_dataset()
        first = StratifiedFieldSelector(field_key="lang", select_num=100, seed=3).process(dataset)
        again = StratifiedFieldSelector(field_key="lang", select_num=100, seed=3).process(dataset)
        other = StratifiedFieldSelector(field_key="lang", select_num=100, seed=4).process(dataset)
        self.assertEqual(first.to_list(), again.to_list())
        self.assertNotEqual(first["id"], other["id"])
        self.assertEqual(Counter(first["lang"]), Counter(other["lang"]))

    def test_ratio_uses_written_decimal_and_smaller_total(self):
        dataset = Dataset.from_dict({"id": list(range(100)), "lang": ["en", "zh"] * 50})
        self.assertEqual(int(0.29 * 100), 28)
        self.assertEqual(len(StratifiedFieldSelector(field_key="lang", select_ratio=0.29).process(dataset)), 29)
        third = StratifiedFieldSelector(field_key="lang", select_ratio=1 / 3)
        self.assertEqual(len(third.process(dataset.select(range(3)))), 1)
        for config in ({"select_ratio": 0.5, "select_num": 10}, {"select_ratio": 0.1, "select_num": 50}):
            with self.subTest(**config):
                self.assertEqual(len(StratifiedFieldSelector(field_key="lang", **config).process(dataset)), 10)

    def test_min_per_stratum_keeps_rare_languages(self):
        dataset = _language_dataset()
        plain = StratifiedFieldSelector(field_key="lang", select_num=20).process(dataset)
        self.assertEqual(Counter(plain["lang"]), {"en": 12, "zh": 6, "fr": 2})
        kept = StratifiedFieldSelector(field_key="lang", select_num=20, min_per_stratum=2).process(dataset)
        self.assertEqual(Counter(kept["lang"]), {"en": 11, "zh": 5, "fr": 2, "sw": 2})

    def test_min_per_stratum_larger_than_a_stratum(self):
        dataset = Dataset.from_dict({"lang": ["en"] * 30 + ["sw"]})
        result = StratifiedFieldSelector(field_key="lang", select_num=10, min_per_stratum=3).process(dataset)
        self.assertEqual(Counter(result["lang"]), {"en": 9, "sw": 1})

    def test_reserved_rows_above_total_fail(self):
        dataset = _language_dataset()
        op = StratifiedFieldSelector(field_key="lang", select_num=5, min_per_stratum=2)
        with self.assertRaisesRegex(ValueError, "min_per_stratum=2 keeps 8 rows across 4 strata"):
            op.process(dataset)

    def test_null_empty_and_nan_values_form_strata(self):
        labels = Dataset.from_dict({"lang": [None] * 20 + [""] * 20 + ["en"] * 60})
        result = StratifiedFieldSelector(field_key="lang", select_num=10).process(labels)
        self.assertEqual(Counter(result["lang"]), {None: 2, "": 2, "en": 6})

        # All NaN rows share one stratum, so they reserve one row, not five.
        scores = Dataset.from_dict({"score": [float("nan")] * 5 + [1.0] * 95})
        result = StratifiedFieldSelector(field_key="score", select_num=10, min_per_stratum=1).process(scores)
        nan_rows = sum(score != score for score in result["score"])
        self.assertEqual((nan_rows, len(result) - nan_rows), (1, 9))

    def test_nested_field_with_null_parent(self):
        meta = [{"lang": "en"}] * 60 + [{"lang": "zh"}] * 20 + [None] * 20
        dataset = NestedDataset(Dataset.from_dict({"id": list(range(100)), "meta": meta}))
        result = StratifiedFieldSelector(field_key="meta.lang", select_num=10).process(dataset)
        langs = [None if item is None else item["lang"] for item in result["meta"]]
        self.assertEqual(Counter(langs), {"en": 6, "zh": 2, None: 2})

    def test_literal_dotted_column_name(self):
        dataset = Dataset.from_dict({"meta.lang": ["en"] * 80 + ["zh"] * 20})
        result = StratifiedFieldSelector(field_key="meta.lang", select_num=10).process(dataset)
        self.assertEqual(Counter(result["meta.lang"]), {"en": 8, "zh": 2})

    def test_multiple_fields_define_combined_strata(self):
        rows = [("en", "web")] * 40 + [("en", "code")] * 20 + [("zh", "web")] * 30 + [("zh", "code")] * 10
        dataset = Dataset.from_dict({"lang": [r[0] for r in rows], "meta": [{"domain": r[1]} for r in rows]})
        op = StratifiedFieldSelector(field_key=["lang", "meta.domain"], select_num=10)
        result = op.process(dataset)
        pairs = Counter((lang, meta["domain"]) for lang, meta in zip(result["lang"], result["meta"]))
        self.assertEqual(pairs, {("en", "web"): 4, ("en", "code"): 2, ("zh", "web"): 3, ("zh", "code"): 1})

    def test_noop_and_empty_selections(self):
        dataset = _language_dataset()
        for config in ({}, {"select_num": 1000}, {"select_num": 5000}, {"select_ratio": 1.0}):
            with self.subTest(**config):
                self.assertEqual(
                    StratifiedFieldSelector(field_key="lang", **config).process(dataset).to_list(), dataset.to_list()
                )
        self.assertEqual(len(StratifiedFieldSelector(field_key="lang", select_num=0).process(dataset)), 0)

        empty = Dataset.from_dict({"lang": []})
        self.assertEqual(len(StratifiedFieldSelector(field_key="lang", select_num=3).process(empty)), 0)

        single = Dataset.from_dict({"lang": ["en"]})
        self.assertEqual(
            StratifiedFieldSelector(field_key="lang", select_num=1).process(single).to_list(), [{"lang": "en"}]
        )
        self.assertEqual(len(StratifiedFieldSelector(field_key="lang", select_ratio=0.5).process(single)), 0)

    def test_invalid_configuration(self):
        for config in (
            {},
            {"field_key": ""},
            {"field_key": []},
            {"field_key": ["lang", "lang"]},
            {"field_key": "lang", "select_ratio": 1.5},
            {"field_key": "lang", "select_num": -1},
            {"field_key": "lang", "min_per_stratum": 1.5},
            {"field_key": "lang", "seed": True},
        ):
            with self.subTest(**config), self.assertRaises(ValueError):
                StratifiedFieldSelector(**config)

    def test_invalid_field_values(self):
        cases = (
            (Dataset.from_dict({"lang": ["en", "zh"]}), "missing", "not in the dataset columns"),
            (Dataset.from_dict({"meta": [{"lang": "en"}, {"lang": "zh"}]}), "meta.domain", "missing in row 0"),
            (Dataset.from_dict({"tags": [["en"], ["zh"]]}), "tags", "is a list"),
        )
        for dataset, field_key, message in cases:
            with self.subTest(field_key=field_key), self.assertRaisesRegex(ValueError, message):
                StratifiedFieldSelector(field_key=field_key, select_num=1).process(dataset)

    def test_recipe_loads_through_load_ops(self):
        dataset = _language_dataset()
        recipe = yaml.safe_load(
            "process:\n"
            "  - stratified_field_selector:\n"
            "      field_key: lang\n"
            "      select_ratio: 0.05\n"
            "      min_per_stratum: 2\n"
            "      seed: 7\n"
        )
        op = load_ops(recipe["process"])[0]
        self.assertIsInstance(op, StratifiedFieldSelector)
        result = op.run(NestedDataset(dataset))
        expected = StratifiedFieldSelector(field_key="lang", select_ratio=0.05, min_per_stratum=2, seed=7)
        self.assertEqual(result.to_list(), expected.process(dataset).to_list())
        self.assertEqual(Counter(result["lang"]), {"en": 29, "zh": 15, "fr": 4, "sw": 2})


if __name__ == "__main__":
    unittest.main()
