import unittest

import numpy as np

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.specified_numeric_field_filter import \
    SpecifiedNumericFieldFilter
from data_juicer.ops.mapper.replace_content_mapper import ReplaceContentMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.constant import Fields


class SpecifiedNumericFieldFilterTest(DataJuicerTestCaseBase):

    def _run_specified_numeric_field_filter(self, dataset: Dataset,
                                            target_list, op):
        if Fields.stats not in dataset.features:
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)
        dataset = dataset.remove_columns(Fields.stats)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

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
                'suffix': '.html',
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
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'suffix': '.html',
                'star': 12.51
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedNumericFieldFilter(field_key='meta.star',
                                         min_value=10,
                                         max_value=70)
        self._run_specified_numeric_field_filter(dataset, tgt_list, op)

    def test_multi_case(self):

        ds_list = [{
            'text': 'Today is Sun',
            'count': 101,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 34
                    },
                    'count': 5
                }
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'count': 16,
            'meta': {
                'suffix': '.docx',
                'key1': {
                    'key2': {
                        'count': 243
                    },
                    'count': 63
                }
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'count': 162,
            'meta': {
                'suffix': '.txt',
                'key1': {
                    'key2': {
                        'count': None
                    },
                    'count': 23
                }
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'count': None,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 18
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': 'Today is Sun',
            'count': 101,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 34
                    },
                    'count': 5
                }
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'count': None,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 18
                    },
                    'count': 48
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedNumericFieldFilter(field_key='meta.key1.key2.count',
                                         min_value=10,
                                         max_value=70)
        self._run_specified_numeric_field_filter(dataset, tgt_list, op)

    def test_str_case(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'suffix': '.pdf',
                'star': '36'
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'suffix': '.docx',
                'star': '13.5'
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'suffix': '.txt',
                'star': 'asdkc'
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'suffix': '.html',
                'star': '441'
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
                'star': '36'
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'suffix': '.docx',
                'star': '13.5'
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedNumericFieldFilter(field_key='meta.star',
                                         min_value=10,
                                         max_value=70)
        self._run_specified_numeric_field_filter(dataset, tgt_list, op)

    def test_zero_value_case(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'star': 0
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'star': 3
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'star': -2
            }
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！',
            'meta': {
                'star': 8
            }
        }]
        tgt_list = [{
            'text': 'Today is Sun',
            'meta': {
                'star': 0
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'star': 3
            }
        }, {
            'text': '中文也是一个字算一个长度',
            'meta': {
                'star': -2
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedNumericFieldFilter(field_key='meta.star',
                                         min_value=-5,
                                         max_value=5)
        self._run_specified_numeric_field_filter(dataset, tgt_list, op)

    def test_empty_field_key_keeps_all(self):

        ds_list = [{
            'text': 'Today is Sun',
            'meta': {
                'star': 50
            }
        }, {
            'text': 'a v s e c s f e f g a a a  ',
            'meta': {
                'star': 200
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecifiedNumericFieldFilter()
        self._run_specified_numeric_field_filter(dataset, ds_list, op)
        res_list = op.run(dataset).remove_columns(Fields.stats).to_list()
        self.assertEqual(res_list, ds_list)

    def test_repeated_filter_uses_mapped_values(self):
        dataset = Dataset.from_list([{'text': value} for value in ['12', '21', '11', '22']])
        params = dict(field_key='text', min_value=0, auto_op_parallelism=False)
        first = SpecifiedNumericFieldFilter(max_value=30, **params)
        mapper = ReplaceContentMapper(pattern=r'^(.)(.)$', repl=r'\2\1', auto_op_parallelism=False)
        last = SpecifiedNumericFieldFilter(max_value=15, **params)
        rows = list(last.run(mapper.run(first.run(dataset))))
        self.assertEqual([r['text'] for r in rows], ['12', '11'])
        self.assertEqual([r[Fields.stats]['text'] for r in rows], ['12', '11'])

    def test_partial_numeric_stats(self):
        dataset = Dataset.from_list([
            {'meta': {'score': 0}, Fields.stats: {'meta.score': 0}},
            {'meta': {'score': 10}, Fields.stats: {}},
            {'meta': {'score': 15}, Fields.stats: {'other': 33}},
            {'meta': {'score': 16}, Fields.stats: {'meta.score': 10}},
            {'meta': {'score': None}, Fields.stats: {'meta.score': 12}},
        ])
        op = SpecifiedNumericFieldFilter(field_key='meta.score', min_value=0, max_value=15,
                                         auto_op_parallelism=False)
        rows = op.run(dataset).to_list()
        self.assertEqual([r['meta']['score'] for r in rows], [0, 10, 15])
        self.assertEqual([r[Fields.stats]['meta.score'] for r in rows], [0, 10, 15])
        self.assertEqual(rows[2][Fields.stats]['other'], 33)

    def test_null_stats_parent(self):
        op = SpecifiedNumericFieldFilter(field_key='score', min_value=0, max_value=15)
        row = op.compute_stats_single({'score': 10, Fields.stats: None})
        self.assertEqual(row[Fields.stats], {'score': 10})
        self.assertTrue(op.process_single(row))

    def test_large_int_boundary(self):
        t = 1_700_000_000_000_000_000
        op = SpecifiedNumericFieldFilter(field_key='timestamp_ns',
                                         min_value=0,
                                         max_value=t)
        res = []
        for delta in (-1, 0, 1, 256):
            row = {'timestamp_ns': t + delta, Fields.stats: {}}
            res.append(op.process_single(op.compute_stats_single(row)))
        self.assertEqual(res, [True, True, False, False])

        op = SpecifiedNumericFieldFilter(field_key='timestamp_ns',
                                         min_value=t,
                                         max_value=t + 1000)
        res = []
        for delta in (-256, -1, 0, 1):
            row = {'timestamp_ns': t + delta, Fields.stats: {}}
            res.append(op.process_single(op.compute_stats_single(row)))
        self.assertEqual(res, [False, False, True, True])

        op = SpecifiedNumericFieldFilter(field_key='timestamp_ns',
                                         min_value=0,
                                         max_value=float(t))
        res = []
        for value in (t, t + 1, np.int64(t), np.int64(t + 1),
                      np.uint64(t), np.uint64(t + 1)):
            row = {'timestamp_ns': value, Fields.stats: {}}
            res.append(op.process_single(op.compute_stats_single(row)))
        self.assertEqual(res, [True, False, True, False, True, False])

    def test_large_integer_strings(self):
        t = 1_700_000_000_000_000_000
        op = SpecifiedNumericFieldFilter(field_key='timestamp_ns',
                                         min_value=t, max_value=float(t))
        res = []
        for value in (str(t - 1), str(t), str(t + 1), '1.7e18'):
            row = {'timestamp_ns': value, Fields.stats: {}}
            res.append(op.process_single(op.compute_stats_single(row)))
        self.assertEqual(res, [False, True, False, True])

    def test_large_integer_strings_overflow(self):
        op = SpecifiedNumericFieldFilter(field_key='value',
                                         min_value=np.float64(-7),
                                         max_value=np.float64(7))
        rows = [{'value': v} for v in ('3', '9' * 309, '4')]
        self.assertEqual(list(op.process_batched({Fields.stats: rows})),
                         [True, False, True])


if __name__ == '__main__':
    unittest.main()
