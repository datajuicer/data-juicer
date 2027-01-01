import unittest

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.selector.frequency_specified_field_selector import \
    FrequencySpecifiedFieldSelector
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class FrequencySpecifiedFieldSelectorTest(DataJuicerTestCaseBase):

    def test_null_parent_counts_with_null_leaf(self):
        dataset = Dataset.from_list([
            {"id": 0, "meta": {"domain": "news"}},
            {"id": 1, "meta": None},
            {"id": 2, "meta": {"domain": None}},
            {"id": 3, "meta": {"domain": "books"}},
        ])
        for reverse, expected in ((True, [1, 2]), (False, [0])):
            with self.subTest(reverse=reverse):
                op = FrequencySpecifiedFieldSelector(field_key="meta.domain", topk=1, reverse=reverse)
                self.assertEqual(list(op.process(dataset)["id"]), expected)

    def test_topk_above_sys_maxsize_keeps_all_unique_groups(self):
        import sys

        dataset = Dataset.from_list([{"group": "b"}, {"group": "a"}])
        for reverse in (True, False):
            with self.subTest(reverse=reverse):
                op = FrequencySpecifiedFieldSelector(field_key="group", topk=sys.maxsize + 1, reverse=reverse)
                self.assertEqual(op.process(dataset).to_list(), dataset.to_list())

    def test_stable_topk_matches_frequency_group_reference(self):
        import math
        from collections import Counter

        def normalize(value):
            return ("nan",) if isinstance(value, float) and math.isnan(value) else value

        cases = [
            ["a", "b", "a", "c", "b", "d", None, None],
            [1.0, float("nan"), 2.0, float("nan"), None, 1.0, 3.0],
            ["z", "y", "x", "w"],
            [f"group-{i}" for i in range(40) for _ in range(i % 5 + 1)],
        ]
        options = [{"topk": 1}, {"topk": 3}, {"topk": 100}, {"top_ratio": 0},
                   {"top_ratio": 0.5}, {"top_ratio": 1}, {"top_ratio": 0.5, "topk": 1}]
        for values in cases:
            keys = [normalize(v) for v in values]
            counts = Counter(keys)
            for reverse in (True, False):
                for option in options:
                    count = len(counts)
                    if option.get("top_ratio") is not None:
                        count = int(option["top_ratio"] * len(counts))
                    if option.get("topk") is not None:
                        count = min(count, option["topk"])
                    selected = sorted(counts, key=counts.get, reverse=reverse)[:count]
                    expected = [i for key in selected for i, value in enumerate(keys) if value == key]
                    for nested in (True, False):
                        rows = [{"id": i, "field": {"group": value} if nested else value}
                                for i, value in enumerate(values)]
                        data = Dataset.from_list(rows)
                        op = FrequencySpecifiedFieldSelector(
                            field_key="field.group" if nested else "field", reverse=reverse, **option)
                        self.assertEqual(list(op.process(data)["id"]), expected)

    def _run_frequency_selector(self, dataset: Dataset, target_list, op):
        dataset = op.process(dataset)
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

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
        }]
        dataset = Dataset.from_list(ds_list)
        op = FrequencySpecifiedFieldSelector(field_key='meta.suffix',
                                             top_ratio=0.3,
                                             topk=5,
                                             reverse=True)
        self._run_frequency_selector(dataset, tgt_list, op)

    def test_float32_nan_group_survives_both_passes(self):
        from datasets import Features, Value

        nan = float("nan")
        dataset = Dataset.from_dict(
            {"id": list(range(6)), "score": [nan, 5.0, nan, 4.0, 5.0, nan]},
            features=Features({"id": Value("int64"), "score": Value("float32")}),
        ).select([4, 5, 1, 3, 2, 0])
        for view in (dataset, dataset.with_format("numpy")):
            for reverse, topk, expected in (
                (True, 1, [5, 2, 0]),
                (False, 1, [3]),
                (True, 3, [5, 2, 0, 4, 1, 3]),
            ):
                with self.subTest(format=view.format["type"], reverse=reverse, topk=topk):
                    op = FrequencySpecifiedFieldSelector(field_key="score", topk=topk, reverse=reverse)
                    result = op.run(view)
                    self.assertEqual(list(result["id"]), expected)
                    self.assertEqual(result.format, view.format)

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
                        'count': 34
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
                        'count': 34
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
                        'count': 34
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
                        'count': 34
                    },
                    'count': 33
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
        }]
        dataset = Dataset.from_list(ds_list)
        op = FrequencySpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                             top_ratio=0.4,
                                             topk=2,
                                             reverse=True)
        self._run_frequency_selector(dataset, tgt_list, op)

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
                        'count': 34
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
                        'count': 34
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
        }]
        dataset = Dataset.from_list(ds_list)
        op = FrequencySpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                             top_ratio=0.4,
                                             topk=2,
                                             reverse=False)
        self._run_frequency_selector(dataset, tgt_list, op)

    def test_top_ratio_and_topk_options(self):
        # three distinct values: en (3 rows), zh (2 rows), fr (1 row)
        dataset = Dataset.from_list([{
            'text': str(i),
            'lang': lang
        } for i, lang in enumerate(['en', 'en', 'en', 'zh', 'zh', 'fr'])])
        for kwargs, expected_rows in [
            ({}, 6),
            ({'topk': 1}, 3),
            ({'top_ratio': 0.7}, 5),
            ({'top_ratio': 0.7, 'topk': 1}, 3),
            ({'top_ratio': 0.0}, 0),
            ({'top_ratio': 0.0, 'topk': 1}, 0),
            ({'top_ratio': 0.1}, 0),
        ]:
            with self.subTest(**kwargs):
                op = FrequencySpecifiedFieldSelector(field_key='lang', **kwargs)
                result = op.process(dataset)
                self.assertEqual(len(result), expected_rows)
                self.assertEqual(result.features, dataset.features)

    def test_explicit_zero_ratio_drops_a_single_row(self):
        dataset = Dataset.from_list([{'lang': 1}])
        for options in ({}, {'topk': 1}):
            with self.subTest(**options):
                op = FrequencySpecifiedFieldSelector(field_key='lang', top_ratio=0.0, **options)
                result = op.run(dataset)
                self.assertEqual(len(result), 0)
                self.assertEqual(result.features, dataset.features)

    def test_single_row_honors_the_selection_count(self):
        single = Dataset.from_list([{'text': 'a', 'lang': 'en'}])
        # one value group, so a ratio below one selects no group at all
        result = FrequencySpecifiedFieldSelector(field_key='lang', top_ratio=0.5).process(single)
        self.assertEqual(len(result), 0)
        self.assertEqual(result.features, single.features)
        for kwargs in [{}, {'top_ratio': 1.0}, {'topk': 1}]:
            with self.subTest(**kwargs):
                op = FrequencySpecifiedFieldSelector(field_key='lang', **kwargs)
                self.assertEqual(op.process(single).to_list(), single.to_list())

    def test_empty_datasets_are_returned_unchanged(self):
        empty = Dataset.from_dict({'text': [], 'lang': []})
        for kwargs in [{}, {'top_ratio': 0.5}, {'topk': 1}]:
            with self.subTest(**kwargs):
                op = FrequencySpecifiedFieldSelector(field_key='lang', **kwargs)
                result = op.process(empty)
                self.assertEqual(result.to_list(), [])
                self.assertEqual(result.features, empty.features)


if __name__ == '__main__':
    unittest.main()
