import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.filter.general_field_filter import GeneralFieldFilter
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class GeneralFieldFilterTest(DataJuicerTestCaseBase):

    def _run_general_field_filter(self, dataset: Dataset, op, target: list):
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)
        dataset = dataset.select_columns(column_names=['text'])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target)

    def test_second_condition_is_applied_to_surviving_rows(self):
        rows = [{"text": "one", "n": 1}, {"text": "two", "n": 2}, {"text": "three", "n": 3}]
        first = GeneralFieldFilter(filter_condition="n >= 2", num_proc=1)
        second = GeneralFieldFilter(filter_condition="n < 3", num_proc=1)
        candidates = first.run(Dataset.from_list(rows))
        self.assertEqual(list(candidates["n"]), [2, 3])
        self.assertEqual(list(second.run(candidates)["n"]), [2])

    def test_recompute_after_field_edit_and_ignore_stale_stats_when_disabled(self):
        op = GeneralFieldFilter(filter_condition="n > 0")
        row = {"n": 0, Fields.stats: {"other": 9}}
        op.compute_stats_single(row)
        self.assertFalse(op.process_single(row))
        self.assertTrue(GeneralFieldFilter().process_single(row))
        row["n"] = 1
        op.compute_stats_single(row)
        self.assertTrue(op.process_single(row))
        self.assertEqual(row[Fields.stats]["other"], 9)

    def test_simple_comparison(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2', 'num': 15},
            {'text': 'sample3', 'num': 25},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="10 < num < 20")
        self._run_general_field_filter(dataset, op, target_list)

    def test_logical_and(self):
        ds_list = [
            {'text': 'sample1', 'num': 5, 'flag': True},
            {'text': 'sample2', 'num': 15, 'flag': False},
            {'text': 'sample3', 'num': 25, 'flag': True},
        ]
        target_list = [{'text': 'sample1'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="num < 10 and flag == True")
        self._run_general_field_filter(dataset, op, target_list)

    def test_logical_or(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2', 'num': 15},
            {'text': 'sample3', 'num': 25},
        ]
        target_list = [{'text': 'sample1'}, {'text': 'sample3'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="num < 10 or num > 20")
        self._run_general_field_filter(dataset, op, target_list)

    def test_field_missing(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2'},
            {'text': 'sample3', 'num': 25},
        ]
        target_list = [{'text': 'sample1'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="num <= 5")
        self._run_general_field_filter(dataset, op, target_list)

    def test_membership_with_literal_containers(self):
        ds_list = [
            {'text': 'sample1', 'lang': 'en', 'domain': 'news'},
            {'text': 'sample2', 'lang': 'fr', 'domain': 'news'},
            {'text': 'sample3', 'lang': 'zh', 'domain': 'spam'},
            {'text': 'sample4', 'lang': 'ja', 'domain': 'blog'},
        ]
        target_list = [{'text': 'sample1'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="lang in ['en', 'zh'] and domain not in ('spam', 'ads')")
        self._run_general_field_filter(dataset, op, target_list)

    def test_membership_with_sample_field_and_string(self):
        ds_list = [
            {'text': 'clean sample', 'tag': 'news', 'allowed_tags': ['news', 'qa']},
            {'text': 'bad sample', 'tag': 'qa', 'allowed_tags': ['news', 'qa']},
            {'text': 'clean sample', 'tag': 'spam', 'allowed_tags': ['news', 'qa']},
        ]
        target_list = [{'text': 'clean sample'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="tag in allowed_tags and 'bad' not in text")
        self._run_general_field_filter(dataset, op, target_list)

    def test_membership_with_set_literal(self):
        ds_list = [
            {'text': 'sample1', 'lang': 'en'},
            {'text': 'sample2', 'lang': 'fr'},
            {'text': 'sample3', 'lang': 'zh'},
        ]
        target_list = [{'text': 'sample1'}, {'text': 'sample3'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="lang in {'en', 'zh'}")
        self._run_general_field_filter(dataset, op, target_list)

    def test_membership_missing_operand(self):
        ds_list = [
            {'text': 'sample1', 'tag': 'news', 'allowed_tags': ['news']},
            {'text': 'sample2', 'tag': 'qa', 'allowed_tags': None},
            {'text': 'sample3', 'tag': None, 'allowed_tags': ['news']},
        ]
        target_list = [{'text': 'sample1'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="tag in allowed_tags")
        self._run_general_field_filter(dataset, op, target_list)

    def test_notin_missing_operand(self):
        ds_list = [
            {'text': 'sample1', 'tag': 'news', 'allowed_tags': ['news']},
            {'text': 'sample2', 'tag': None, 'allowed_tags': ['news']},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="tag not in allowed_tags")
        self._run_general_field_filter(dataset, op, target_list)

    def test_compare_with_literal_none(self):
        ds_list = [
            {'text': 'sample1', 'tag': 'news'},
            {'text': 'sample2', 'tag': None},
            {'text': 'sample3'},
        ]
        for condition, target in [
            ("tag != None", ['sample1']),
            ("tag == None", ['sample2', 'sample3']),
            ("None != tag", ['sample1']),
            ("tag != None and tag == 'news'", ['sample1']),
            # comparisons with other values keep treating a missing tag as no match
            ("tag != 'qa'", ['sample1']),
        ]:
            with self.subTest(condition=condition):
                dataset = Dataset.from_list(ds_list)
                op = GeneralFieldFilter(filter_condition=condition)
                self._run_general_field_filter(dataset, op, [{'text': text} for text in target])

    def test_nested_field(self):
        ds_list = [
            {'text': 'sample1', '__dj__meta__': {'a': 1}},
            {'text': 'sample2', '__dj__meta__': {'a': 2}},
            {'text': 'sample3', '__dj__meta__': {'a': 3}},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="__dj__meta__.a == 2")
        self._run_general_field_filter(dataset, op, target_list)

    def test_combined_conditions(self):
        ds_list = [
            {'text': 'sample1', 'num': 5, '__dj__meta__': {'a': 1}},
            {'text': 'sample2', 'num': 15, '__dj__meta__': {'a': 2}},
            {'text': 'sample3', 'num': 25, '__dj__meta__': {'a': 3}},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="10 < num < 20 and __dj__meta__.a == 2")
        self._run_general_field_filter(dataset, op, target_list)

    def test_invalid_condition(self):
        ds_list = [{'text': 'sample1', 'num': 5}]
        dataset = Dataset.from_list(ds_list)
        with self.assertRaises(ValueError):
            GeneralFieldFilter(filter_condition="invalid syntax")

    def test_empty_condition(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2', 'num': 15},
        ]
        target_list = [{'text': 'sample1'}, {'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="")
        self._run_general_field_filter(dataset, op, target_list)

    def test_whitespace_only_condition(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2', 'num': 15},
        ]
        target_list = [{'text': 'sample1'}, {'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="  \n")
        self._run_general_field_filter(dataset, op, target_list)

    def test_condition_with_surrounding_whitespace(self):
        ds_list = [
            {'text': 'sample1', 'num': 5},
            {'text': 'sample2', 'num': 15},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        # e.g. a condition written as an indented triple-quoted string
        op = GeneralFieldFilter(filter_condition="""
            num > 10 and text != 'nothing here'
        """)
        self._run_general_field_filter(dataset, op, target_list)

    def test_complex_condition(self):
        ds_list = [
            {'text': 'sample1', 'num': 5, 'flag': True},
            {'text': 'sample2', 'num': 15, 'flag': False},
            {'text': 'sample3', 'num': 25, 'flag': True},
            {'text': 'sample4', 'num': 30, 'flag': False},
        ]
        target_list = [{'text': 'sample1'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="(num < 10 or num > 20) and flag == True and text!='sample3'")
        self._run_general_field_filter(dataset, op, target_list)

    def test_negative_number_literal(self):
        # A negative literal like "-0.5" is parsed by `ast` as a UnaryOp
        # (USub) wrapping a positive Constant, not as a negative Constant.
        # Filter conditions comparing against a negative threshold (common
        # for signed stats such as sentiment/score deltas) must not crash.
        ds_list = [
            {'text': 'sample1', 'score': -1.0},
            {'text': 'sample2', 'score': -0.2},
            {'text': 'sample3', 'score': 0.5},
        ]
        target_list = [{'text': 'sample2'}, {'text': 'sample3'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="score > -0.5")
        self._run_general_field_filter(dataset, op, target_list)

    def test_unary_not_and_plus(self):
        ds_list = [
            {'text': 'sample1', 'num': 3, 'flag': True},
            {'text': 'sample2', 'num': 3, 'flag': False},
        ]
        target_list = [{'text': 'sample2'}]
        dataset = Dataset.from_list(ds_list)
        op = GeneralFieldFilter(filter_condition="not flag and num == +3")
        self._run_general_field_filter(dataset, op, target_list)


if __name__ == '__main__':
    unittest.main()
