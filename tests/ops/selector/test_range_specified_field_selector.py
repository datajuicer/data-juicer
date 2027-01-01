from fractions import Fraction
import unittest

from datasets import Dataset

from data_juicer.ops.selector.range_specified_field_selector import \
    RangeSpecifiedFieldSelector
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RangeSpecifiedFieldSelectorTest(DataJuicerTestCaseBase):

    def _run_range_selector(self, dataset: Dataset, target_list, op):
        dataset = op.process(dataset)
        res_list = dataset.to_list()
        res_list = sorted(res_list, key=lambda x: x['text'])
        target_list = sorted(target_list, key=lambda x: x['text'])
        self.assertEqual(res_list, target_list)

    def test_null_parent_ranks_like_a_null_leaf(self):
        dataset = Dataset.from_dict({
            'id': list(range(5)),
            'score': [None, 2, None, 1, None],
            'meta': [None, {'stats': {'score': 2}}, {'stats': None},
                     {'stats': {'score': 1}}, {'stats': {'score': None}}],
        })
        for rank in (1, 3, 5):
            with self.subTest(rank=rank):
                plain = RangeSpecifiedFieldSelector(field_key='score', upper_rank=rank)
                nested = RangeSpecifiedFieldSelector(field_key='meta.stats.score', upper_rank=rank)
                self.assertEqual(list(nested.process(dataset)['id']), list(plain.process(dataset)['id']))

    def test_adjacent_large_integers_keep_their_ranks(self):
        for low in (2**53, -(2**53) - 1):
            dataset = Dataset.from_list([
                {"score": value, "meta": {"score": value}} for value in (low + 1, low)
            ])
            for key in ("score", "meta.score"):
                with self.subTest(low=low, key=key):
                    first = RangeSpecifiedFieldSelector(field_key=key, upper_rank=1)
                    second = RangeSpecifiedFieldSelector(field_key=key, lower_rank=1)
                    self.assertEqual(first.process(dataset)[0]["score"], low)
                    self.assertEqual(second.process(dataset)[0]["score"], low + 1)

    def test_integer_strings_keep_distinct_ranks_and_stable_ties(self):
        for low in (2**53, -(2**53) - 1):
            scores = [str(low + 1), str(low), str(low)]
            dataset = Dataset.from_dict({"id": [0, 1, 2], "meta": [{"score": s} for s in scores]})
            first = RangeSpecifiedFieldSelector(field_key="meta.score", upper_rank=1)
            rest = RangeSpecifiedFieldSelector(field_key="meta.score", lower_rank=1)
            self.assertEqual(list(first.process(dataset)["id"]), [1])
            self.assertEqual(list(rest.process(dataset)["id"]), [0, 2])

    def test_single_bound_select(self):
        samples = [{"text": str(score), "score": score, "meta": {"quality": score}} for score in (4, 1, 3, 2, 0)]
        dataset = Dataset.from_list(samples)
        cases = (
            ({"upper_rank": 2}, [0, 1]),
            ({"lower_rank": 2}, [2, 3, 4]),
            ({"upper_percentile": 0.4}, [0, 1]),
            ({"lower_percentile": 0.4}, [2, 3, 4]),
            ({"upper_percentile": 0.0}, []),
            ({"lower_percentile": 0.0}, [0, 1, 2, 3, 4]),
            ({"upper_percentile": 1.0}, [0, 1, 2, 3, 4]),
            ({"lower_percentile": 1.0}, []),
        )
        for field_key in ("score", "meta.quality"):
            for bounds, expected_scores in cases:
                with self.subTest(field_key=field_key, bounds=bounds):
                    op = RangeSpecifiedFieldSelector(field_key=field_key, **bounds)
                    expected = [sample for sample in samples if sample["score"] in expected_scores]
                    self._run_range_selector(dataset, expected, op)

    def test_no_bounds_keeps_dataset(self):
        dataset = Dataset.from_list([{"score": 2}, {"score": 0}, {"score": 1}])
        op = RangeSpecifiedFieldSelector(field_key="score")
        self.assertEqual(op.process(dataset).to_list(), dataset.to_list())

    def test_percentile_select(self):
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
        op = RangeSpecifiedFieldSelector(field_key='meta.key1.count',
                                        lower_percentile=0.78,
                                        upper_percentile=0.9,
                                        lower_rank=5,
                                        upper_rank=10)
        self._run_range_selector(dataset, tgt_list, op)

    def test_rank_select(self):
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
        op = RangeSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        lower_percentile=0.3,
                                        upper_percentile=1.0,
                                        lower_rank=7,
                                        upper_rank=9)
        self._run_range_selector(dataset, tgt_list, op)

    def test_percentile_rank_select(self):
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
        op = RangeSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        lower_percentile=0.7,
                                        upper_percentile=1.0,
                                        lower_rank=3,
                                        upper_rank=9)
        self._run_range_selector(dataset, tgt_list, op)

    def test_list_select(self):
        ds_list = [{
            'text': 'Today is Sun',
            'count': 101,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': [34.0]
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
                        'count': [243.0]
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
                        'count': []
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
                        'count': [551.0]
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
                        'count': [89.0]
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
                        'count': [354.32]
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
                        'count': [354.32]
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
                        'count': [33.0, 33.0]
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
                        'count': [2.0, 2.0]
                    },
                    'count': 48
                }
            }
        }]
        tgt_list = [{
            'text': 'a=1\nb\nc=1+2+3+5\nd=6',
            'count': 178,
            'meta': {
                'suffix': '.pdf',
                'key1': {
                    'key2': {
                        'count': [33.0, 33.0]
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
                        'count': [2.0, 2.0]
                    },
                    'count': 48
                }
            }
        }]
        dataset = Dataset.from_list(ds_list)
        op = RangeSpecifiedFieldSelector(field_key='meta.key1.key2.count',
                                        lower_percentile=0.0,
                                        upper_percentile=0.5,
                                        lower_rank=2,
                                        upper_rank=4)
        self._run_range_selector(dataset, tgt_list, op)

    def test_reject_invalid_bounds_before_processing(self):
        invalid_values = {
            "lower_rank": (
                "1", "invalid", 0, -1, True, 1.5,
                float("nan"), float("inf"), float("-inf"),
                Fraction(3, 2),
            ),
            "upper_rank": (
                "3", "invalid", 0, -1, True, 2.5,
                float("nan"), float("inf"), float("-inf"),
                Fraction(3, 2),
            ),
            "lower_percentile": (
                "0.5", "invalid", True, -0.1, 1.1,
                float("nan"), float("inf"), float("-inf"),
            ),
            "upper_percentile": (
                "0.5", "invalid", True, -0.1, 1.1,
                float("nan"), float("inf"), float("-inf"),
            ),
        }

        for key, values in invalid_values.items():
            for value in values:
                with self.subTest(key=key, value=value):
                    with self.assertRaisesRegex(ValueError, key):
                        RangeSpecifiedFieldSelector(
                            field_key="score", **{key: value}
                        )

    def test_accept_valid_numeric_bounds(self):
        op = RangeSpecifiedFieldSelector(
            field_key="score",
            lower_rank=Fraction(1, 1),
            upper_rank=3.0,
            lower_percentile=Fraction(0, 1),
            upper_percentile=Fraction(1, 1),
        )

        self.assertEqual(op.lower_rank, 1)
        self.assertEqual(op.upper_rank, 3)
        self.assertEqual(op.lower_percentile, 0)
        self.assertEqual(op.upper_percentile, 1)

    def test_equal_values_at_lower_bound_select_the_requested_ranks(self):
        # Ranked by score, then by row: b, c, d, e (score 1), a (3), f (5).
        scores = {'a': 3, 'b': 1, 'c': 1, 'd': 1, 'e': 1, 'f': 5}
        dataset = Dataset.from_list(
            [{'text': text, 'score': score} for text, score in scores.items()])

        cases = [
            (dict(upper_rank=2), ['b', 'c']),
            (dict(lower_rank=2, upper_rank=4), ['d', 'e']),
            (dict(lower_rank=4), ['a', 'f']),
            (dict(upper_percentile=0.5), ['b', 'c', 'd']),
            (dict(lower_percentile=0.5), ['a', 'e', 'f']),
        ]
        for kwargs, expected in cases:
            with self.subTest(**kwargs):
                op = RangeSpecifiedFieldSelector(field_key='score', **kwargs)
                self.assertEqual(sorted(op.process(dataset)['text']), expected)

    def test_single_row_honors_the_requested_range(self):
        single = Dataset.from_list([{'text': 'a', 'score': 1}])
        excluding = [
            dict(upper_percentile=0.0),
            dict(upper_percentile=0.5),
            dict(lower_percentile=1.0),
            dict(lower_rank=1),
        ]
        for kwargs in excluding:
            with self.subTest(**kwargs):
                result = RangeSpecifiedFieldSelector(
                    field_key='score', **kwargs).process(single)
                self.assertEqual(len(result), 0)
                self.assertEqual(result.features, single.features)

        including = [dict(), dict(upper_rank=1), dict(upper_percentile=1.0)]
        for kwargs in including:
            with self.subTest(**kwargs):
                result = RangeSpecifiedFieldSelector(
                    field_key='score', **kwargs).process(single)
                self.assertEqual(result.to_list(), single.to_list())

    def test_empty_dataset_is_returned_unchanged(self):
        empty = Dataset.from_dict({'text': [], 'score': []})
        for kwargs in [dict(), dict(upper_percentile=0.5), dict(upper_rank=1)]:
            with self.subTest(**kwargs):
                result = RangeSpecifiedFieldSelector(
                    field_key='score', **kwargs).process(empty)
                self.assertEqual(result.to_list(), [])
                self.assertEqual(result.features, empty.features)

    def test_complementary_ranges_split_equal_values(self):
        dataset = Dataset.from_list(
            [{'text': text, 'score': 1} for text in 'abcd'])
        lower = RangeSpecifiedFieldSelector(
            field_key='score', upper_percentile=0.5).process(dataset)
        upper = RangeSpecifiedFieldSelector(
            field_key='score', lower_percentile=0.5).process(dataset)

        self.assertEqual(sorted(lower['text']), ['a', 'b'])
        self.assertEqual(sorted(upper['text']), ['c', 'd'])


if __name__ == '__main__':
    unittest.main()
