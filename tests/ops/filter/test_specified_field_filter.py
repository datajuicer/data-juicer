import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.specified_field_filter import SpecifiedFieldFilter
from data_juicer.ops.mapper.replace_content_mapper import ReplaceContentMapper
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

    def test_filter_after_category_change(self):
        dataset = Dataset.from_list([{'status': 'draft'}, {'status': 'published'}])
        params = dict(field_key='status', auto_op_parallelism=False)
        first = SpecifiedFieldFilter(target_value=['draft', 'published'], **params)
        mapper = ReplaceContentMapper(text_key='status', pattern='^draft$', repl='published',
                                      auto_op_parallelism=False)
        updated = mapper.run(first.run(dataset))
        for reverse in (False, True):
            with self.subTest(reverse=reverse):
                op = SpecifiedFieldFilter(target_value=['published'], reversed_range=reverse, **params)
                rows = list(op.run(updated))
                self.assertEqual(len(rows), 0 if reverse else 2)
                self.assertEqual([r[Fields.stats]['status'] for r in rows], [r['status'] for r in rows])

    def test_nested_lists_refresh_sparse_stats(self):
        dataset = Dataset.from_list([
            {'meta': {'tags': ['news']}, Fields.stats: {'meta.tags': ['sports'], 'other': 7}},
            {'meta': {'tags': ['news', 'docs']}, Fields.stats: {'other': 8}},
            {'meta': {'tags': ['sports']}, Fields.stats: {'meta.tags': ['news']}},
        ])
        op = SpecifiedFieldFilter(field_key='meta.tags', target_value=['news', 'docs'],
                                  auto_op_parallelism=False)
        rows = list(op.run(dataset))
        self.assertEqual([r[Fields.stats]['other'] for r in rows], [7, 8])
        self.assertEqual([r[Fields.stats]['meta.tags'] for r in rows], [['news'], ['news', 'docs']])

    def test_missing_stats_parent(self):
        op = SpecifiedFieldFilter(field_key='status', target_value=['published'])
        for row in ({'status': 'published'}, {'status': 'published', Fields.stats: None}):
            self.assertEqual(op.compute_stats_single(row)[Fields.stats], {'status': 'published'})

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
