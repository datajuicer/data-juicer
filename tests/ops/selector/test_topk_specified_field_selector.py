import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.selector.topk_specified_field_selector import \
    TopkSpecifiedFieldSelector
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TopkSpecifiedFieldSelectorTest(DataJuicerTestCaseBase):

    def _run_topk_selector(self, dataset: Dataset, target_list, op):
        dataset = op.process(dataset)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_null_parent_ranks_like_a_null_leaf(self):
        dataset = Dataset.from_dict({
            'id': list(range(5)),
            'score': [None, 2, None, 1, None],
            'meta': [None, {'stats': {'score': 2}}, {'stats': None},
                     {'stats': {'score': 1}}, {'stats': {'score': None}}],
        })
        for reverse in (True, False):
            with self.subTest(reverse=reverse):
                plain = TopkSpecifiedFieldSelector(field_key='score', topk=4, reverse=reverse)
                nested = TopkSpecifiedFieldSelector(field_key='meta.stats.score', topk=4, reverse=reverse)
                self.assertEqual(list(nested.process(dataset)['id']), list(plain.process(dataset)['id']))

    def test_decimal_ratio_keeps_all_expected_top_rows(self):
        dataset = Dataset.from_dict({"score": list(range(100))})
        for cap, expected in [(None, 29), (20, 20)]:
            with self.subTest(topk=cap):
                op = TopkSpecifiedFieldSelector(field_key="score", top_ratio=0.29, topk=cap, reverse=True)
                self.assertEqual(list(op.process(dataset)["score"]), list(range(99, 99 - expected, -1)))

    def test_nan_scores_follow_ordered_scores_in_both_directions(self):
        dataset = Dataset.from_dict({
            'id': ['nan-first', 'low', 'nan-second', 'high'],
            'score': [float('nan'), float('-inf'), float('nan'), float('inf')],
        })
        for reverse, ordered in ((True, ['high', 'low']), (False, ['low', 'high'])):
            for topk in (1, 3, 4):
                with self.subTest(reverse=reverse, topk=topk):
                    op = TopkSpecifiedFieldSelector(field_key='score', topk=topk, reverse=reverse)
                    result = op.run(dataset).to_list()
                    self.assertEqual([row['id'] for row in result], (ordered + ['nan-first', 'nan-second'])[:topk])

    def test_nan_scores_from_string_conversion_are_ranked_last(self):
        dataset = Dataset.from_dict({'score': ['nan', '0.1', '0.9']})
        for reverse, expected in ((True, '0.9'), (False, '0.1')):
            with self.subTest(reverse=reverse):
                op = TopkSpecifiedFieldSelector(field_key='score', topk=1, reverse=reverse)
                self._run_topk_selector(dataset, [{'score': expected}], op)

    def test_integer_strings_do_not_tie_at_float_precision_limit(self):
        t = 1_700_000_000_000_000_000
        for reverse, scores in ((False, [t + 1, t]), (True, [t, t + 1])):
            with self.subTest(reverse=reverse):
                dataset = Dataset.from_dict({'score': [str(x) for x in scores]})
                op = TopkSpecifiedFieldSelector(field_key='score', topk=1, reverse=reverse)
                self._run_topk_selector(dataset, [{'score': str(scores[1])}], op)

    def test_topratio_select(self):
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
        }, {
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 551
                    },
                    'count': 78
                }
            }
        }, {
            'text': '这是一个测试',
            'count': None,
            'meta': {
                'suffix': '.py',
                'key1': {
                    'key2': {
                        'count': 89
                    },
                    'count': 3
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 67
                }
            }
        }, {
            'text': 'emoji表情测试下😊，😸31231\n',
            'count': 2,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 32
                }
            }
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 33
                    },
                    'count': 33
                }
            }
        }, {
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': 18
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 551
                    },
                    'count': 78
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 67
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = TopkSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        top_ratio=0.2,
                                        topk=5,
                                        reverse=True)
        self._run_topk_selector(dataset, tgt_list, op)

    def test_topk_select(self):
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
        }, {
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 551
                    },
                    'count': 78
                }
            }
        }, {
            'text': '这是一个测试',
            'count': None,
            'meta': {
                'suffix': '.py',
                'key1': {
                    'key2': {
                        'count': 89
                    },
                    'count': 3
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 67
                }
            }
        }, {
            'text': 'emoji表情测试下😊，😸31231\n',
            'count': 2,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 32
                }
            }
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 33
                    },
                    'count': 33
                }
            }
        }, {
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': 18
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 551
                    },
                    'count': 78
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 67
                }
            }
        }, {
            'text': 'emoji表情测试下😊，😸31231\n',
            'count': 2,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 32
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
        }]
        dataset = Dataset.from_list(ds_list)
        op = TopkSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        top_ratio=0.5,
                                        topk=4,
                                        reverse=True)
        self._run_topk_selector(dataset, tgt_list, op)

    def test_reverse_select(self):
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
        }, {
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 551
                    },
                    'count': 78
                }
            }
        }, {
            'text': '这是一个测试',
            'count': None,
            'meta': {
                'suffix': '.py',
                'key1': {
                    'key2': {
                        'count': 89
                    },
                    'count': 3
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 67
                }
            }
        }, {
            'text': 'emoji表情测试下😊，😸31231\n',
            'count': 2,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': 354.32
                    },
                    'count': 32
                }
            }
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 33
                    },
                    'count': 33
                }
            }
        }, {
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': 2
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': 2
                    },
                    'count': 48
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
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': 33
                    },
                    'count': 33
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = TopkSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        top_ratio=0.5,
                                        topk=3,
                                        reverse=False)
        self._run_topk_selector(dataset, tgt_list, op)

    def test_str_select(self):
        ds_list = [{
            'text': 'Today is Sun',
            'count': 101,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': '34'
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
                        'count': '243'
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
                        'count': ''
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
                        'count': None
                    },
                    'count': 48
                }
            }
        }, {
            'text': '他的英文名字叫Harry Potter',
            'count': 88,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': '551'
                    },
                    'count': 78
                }
            }
        }, {
            'text': '这是一个测试',
            'count': None,
            'meta': {
                'suffix': '.py',
                'key1': {
                    'key2': {
                        'count': '89'
                    },
                    'count': 3
                }
            }
        }, {
            'text': '我出生于2023年12月15日',
            'count': None,
            'meta': {
                'suffix': '.java',
                'key1': {
                    'key2': {
                        'count': '354.32'
                    },
                    'count': 67
                }
            }
        }, {
            'text': 'emoji表情测试下😊，😸31231\n',
            'count': 2,
            'meta': {
                'suffix': '.html',
                'key1': {
                    'key2': {
                        'count': '354.32'
                    },
                    'count': 32
                }
            }
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': '33'
                    },
                    'count': 33
                }
            }
        }, {
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': '2'
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': '使用片段分词器对每个页面进行分词，使用语言',
            'count': 666,
            'meta': {
                'suffix': '.xml',
                'key1': {
                    'key2': {
                        'count': '2'
                    },
                    'count': 48
                }
            }
        }, {
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': '33'
                    },
                    'count': 33
                }
            }
        }, {
            'text': 'Today is Sun',
            'count': 101,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': '34'
                    },
                    'count': 5
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = TopkSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        top_ratio=0.5,
                                        topk=3,
                                        reverse=False)
        self._run_topk_selector(dataset, tgt_list, op)

    def test_top_level_str_select(self):
        ds_list = [{
            'text': 'a',
            'score': '9'
        }, {
            'text': 'b',
            'score': '10'
        }, {
            'text': 'c',
            'score': '2.5'
        }, {
            'text': 'd',
            'score': '100'
        }]
        tgt_list = [{
            'text': 'd',
            'score': '100'
        }, {
            'text': 'b',
            'score': '10'
        }]
        dataset = Dataset.from_list(ds_list)
        op = TopkSpecifiedFieldSelector(field_key='score', topk=2)
        self._run_topk_selector(dataset, tgt_list, op)

    def test_top_level_none_select(self):
        ds_list = [{
            'text': 'a',
            'score': 3.0
        }, {
            'text': 'b',
            'score': None
        }, {
            'text': 'c',
            'score': 7.0
        }]
        dataset = Dataset.from_list(ds_list)

        op = TopkSpecifiedFieldSelector(field_key='score', topk=2)
        self._run_topk_selector(dataset, [{
            'text': 'c',
            'score': 7.0
        }, {
            'text': 'a',
            'score': 3.0
        }], op)

        op = TopkSpecifiedFieldSelector(field_key='score',
                                        topk=2,
                                        reverse=False)
        self._run_topk_selector(dataset, [{
            'text': 'a',
            'score': 3.0
        }, {
            'text': 'c',
            'score': 7.0
        }], op)

    def test_top_level_large_int_select(self):
        # 2**53 and 2**53 + 1 collapse to the same float
        small, large = 2**53, 2**53 + 1
        for a, b in [(small, large), (-large, -small)]:
            ds_list = [{'text': 'a', 'score': a}, {'text': 'b', 'score': b}]
            dataset = Dataset.from_list(ds_list)

            op = TopkSpecifiedFieldSelector(field_key='score', topk=1)
            self._run_topk_selector(dataset, [{'text': 'b', 'score': b}], op)

            op = TopkSpecifiedFieldSelector(field_key='score',
                                            topk=1,
                                            reverse=False)
            self._run_topk_selector(dataset, [{'text': 'a', 'score': a}], op)

    def test_top_ratio_and_topk_options(self):
        dataset = Dataset.from_list([{
            'text': text,
            'score': score
        } for text, score in [('a', 1), ('b', 2), ('c', 3), ('d', 4)]])
        for kwargs, expected_rows in [
            ({}, 4),
            ({'topk': 1}, 1),
            ({'top_ratio': 0.5}, 2),
            ({'top_ratio': 0.5, 'topk': 1}, 1),
            ({'top_ratio': 0.0}, 0),
            ({'top_ratio': 0.0, 'topk': 1}, 0),
            ({'top_ratio': 0.1}, 0),
        ]:
            with self.subTest(**kwargs):
                op = TopkSpecifiedFieldSelector(field_key='score', **kwargs)
                result = op.process(dataset)
                self.assertEqual(len(result), expected_rows)
                self.assertEqual(result.features, dataset.features)

    def test_explicit_zero_ratio_drops_a_single_row(self):
        dataset = Dataset.from_list([{'score': 1}])
        for options in ({}, {'topk': 1}):
            with self.subTest(**options):
                op = TopkSpecifiedFieldSelector(field_key='score', top_ratio=0.0, **options)
                result = op.run(dataset)
                self.assertEqual(len(result), 0)
                self.assertEqual(result.features, dataset.features)

    def test_single_row_honors_the_selection_count(self):
        single = Dataset.from_list([{'text': 'a', 'score': 1}])
        # a ratio that rounds down to zero rows selects nothing, as it does
        # for larger datasets
        result = TopkSpecifiedFieldSelector(field_key='score', top_ratio=0.5).process(single)
        self.assertEqual(len(result), 0)
        self.assertEqual(result.features, single.features)
        for kwargs in [{}, {'top_ratio': 1.0}, {'topk': 1}]:
            with self.subTest(**kwargs):
                op = TopkSpecifiedFieldSelector(field_key='score', **kwargs)
                self.assertEqual(op.process(single).to_list(), single.to_list())

    def test_empty_datasets_are_returned_unchanged(self):
        empty = Dataset.from_dict({'text': [], 'score': []})
        for kwargs in [{}, {'top_ratio': 0.5}, {'topk': 1}]:
            with self.subTest(**kwargs):
                op = TopkSpecifiedFieldSelector(field_key='score', **kwargs)
                result = op.process(empty)
                self.assertEqual(result.to_list(), [])
                self.assertEqual(result.features, empty.features)


if __name__ == '__main__':
    unittest.main()
