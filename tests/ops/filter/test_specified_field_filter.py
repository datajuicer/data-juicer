import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.specified_field_filter import SpecifiedFieldFilter
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class SpecifiedFieldFilterTest(DataJuicerTestCaseBase):

    def _run_specified_field_filter(self, dataset: Dataset, target_list, op):
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)
        dataset = dataset.remove_columns(Fields.stats)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_null_parent_behaves_like_a_null_leaf(self):
        rows = [
            {"text": "first", "meta": None},
            {"text": "second", "meta": {"quality": {"score": 3}}},
            {"text": "third", "meta": {"quality": None}},
            {"text": "last", "meta": {"quality": {"score": None}}},
        ]
        op = SpecifiedFieldFilter(field_key="meta.quality.score", num_proc=1, target_value=[3])
        self._run_specified_field_filter(Dataset.from_list(rows), [rows[1]], op)
        existing = Dataset.from_list([dict(row, **{Fields.stats: {"length": i}}) for i, row in enumerate(rows)])
        result = op.run(existing)
        self.assertEqual(list(result[Fields.stats]), [{"length": 1, "meta.quality.score": 3}])
        self.assertNotIn("meta.quality.score", existing.features[Fields.stats])
        with self.assertRaises(AssertionError):
            op.compute_stats_single({"meta": {"typo": 3}, Fields.stats: {}})

    def test_case(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf',
                'star': 50
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'suffix': '.docx',
                'star': 6
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'suffix': '.txt',
                'star': 100
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'suffix': '',
                'star': 12.51
            }
        }, {
            'text': 'dasdasdasdasdasdasdasd',
            'meta': {
                'suffix': None
            }
        }]
        tgt_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf',
                'star': 50
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'suffix': '.txt',
                'star': 100
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedFieldFilter(field_key='meta.suffix',
                                  target_value=['.pdf', '.txt'])
        self._run_specified_field_filter(dataset, tgt_list, op)

    def test_list_case(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf',
                'star': 50,
                'path': {
                    'test': ['txt', 'json'],
                    'test2': 'asadd'
                }
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'suffix': '.docx',
                'star': 6,
                'path': {
                    'test': ['pdf', 'txt', 'xbs'],
                    'test2': ''
                }
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'suffix': '.txt',
                'star': 100,
                'path': {
                    'test': ['docx', '', 'html'],
                    'test2': 'abcd'
                }
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'suffix': '',
                'star': 12.51,
                'path': {
                    'test': ['json'],
                    'test2': 'aasddddd'
                }
            }
        }, {
            'text': 'dasdasdasdasdasdasdasd',
            'meta': {
                'suffix': None,
                'star': 333,
                'path': {
                    'test': ['pdf', 'txt', 'json', 'docx'],
                    'test2': None
                }
            }
        }]
        tgt_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf',
                'star': 50,
                'path': {
                    'test': ['txt', 'json'],
                    'test2': 'asadd'
                }
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'suffix': '',
                'star': 12.51,
                'path': {
                    'test': ['json'],
                    'test2': 'aasddddd'
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedFieldFilter(field_key='meta.path.test',
                                  target_value=['pdf', 'txt', 'json'])
        self._run_specified_field_filter(dataset, tgt_list, op)

    def test_empty_field_key_keeps_all(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf'
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'suffix': '.docx'
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedFieldFilter(target_value=['pdf', 'txt'])
        self._run_specified_field_filter(dataset, ds_list, op)
        res_list = op.run(dataset).remove_columns(Fields.stats).to_list()
        self.assertEqual(res_list, ds_list)


if __name__ == '__main__':
    unittest.main()
