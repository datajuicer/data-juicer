import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.load import load_ops
from data_juicer.ops.op_fusion import FusedFilter, fuse_operators
from data_juicer.utils.constant import Fields, StatsKeys


class TextStatsReuseTest(unittest.TestCase):
    filters = [
        ('text_length_filter', StatsKeys.text_len, {'min_len': 3}, 5),
        ('words_num_filter', StatsKeys.num_words, {'min_num': 2}, 2),
        ('special_characters_filter', StatsKeys.special_char_ratio, {'max_ratio': 0.3}, 0.2),
        ('alphanumeric_filter', StatsKeys.alnum_ratio, {'min_ratio': 0.7}, 0.8),
    ]

    def test_filter_on_each_column(self):
        rows = [
            {'id': 0, 'title': 'aa bb', 'text': '!'},
            {'id': 1, 'title': '!', 'text': 'aa bb'},
            {'id': 2, 'title': 'aa bb', 'text': 'aa bb'},
        ]
        for name, key, limits, score in self.filters:
            for fusion in (False, True):
                with self.subTest(name=name, fusion=fusion):
                    ops = load_ops([
                        {name: dict(text_key=column, auto_op_parallelism=False, **limits)}
                        for column in ('title', 'text')
                    ])
                    dataset = NestedDataset.from_list(rows)
                    if fusion:
                        ops = fuse_operators(ops)
                    for op in ops:
                        dataset = op.run(dataset)
                    self.assertEqual([r['id'] for r in dataset], [2])
                    self.assertEqual(dataset[0][Fields.stats], {key: score})

    def test_return_to_previous_column(self):
        for name, key, limits, score in self.filters:
            with self.subTest(name=name):
                ops = load_ops([{name: dict(text_key=c, **limits)} for c in ('text', 'title', 'text')])
                batch = {'text': ['aa bb'], 'title': ['!'], Fields.stats: [{'other': 9}]}
                for op, keep in zip(ops, [True, False, True]):
                    batch = op.compute_stats_batched(batch)
                    self.assertEqual(list(op.process_batched(batch)), [keep])
                self.assertEqual(batch[Fields.stats], [{key: score, 'other': 9}])

    def test_same_column_keeps_fusion_and_prefilled_count(self):
        ops = load_ops([{'words_num_filter': {'min_num': n}} for n in (1, 3)])
        fused, = fuse_operators(ops)
        self.assertIsInstance(fused, FusedFilter)
        batch = {'text': ['aa bb'], Fields.stats: [{StatsKeys.num_words: 4}]}
        result = fused.compute_stats_batched(batch)
        self.assertEqual(result[Fields.stats], [{StatsKeys.num_words: 4}])
        self.assertEqual(list(fused.process_batched(result)), [True])

    def test_switching_columns_only_refreshes_the_active_ratio(self):
        ops = load_ops([{'alphanumeric_filter': {'text_key': col}} for col in ('title', 'text')])
        batch = {'title': ['!'], 'text': ['abc'], Fields.stats: [{StatsKeys.alpha_token_ratio: 2.5}]}
        for op in ops:
            batch = op.compute_stats_batched(batch)
        self.assertEqual(batch[Fields.stats], [{StatsKeys.alpha_token_ratio: 2.5, StatsKeys.alnum_ratio: 1.0}])
