import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.load import load_ops
from data_juicer.ops.op_fusion import fuse_operators
from data_juicer.utils.constant import Fields, StatsKeys


class RepetitionStatsReuseTest(unittest.TestCase):
    filters = [
        ('character_repetition_filter', StatsKeys.char_rep_ratio, ''),
        ('word_repetition_filter', StatsKeys.word_rep_ratio, ' '),
    ]

    def test_change_ngram_length(self):
        for name, key, sep in self.filters:
            for first, last, expected in [(8, 1, 0.75), (1, 8, 0.0)]:
                with self.subTest(name=name, first=first):
                    ops = load_ops([{name: {'rep_len': n, 'max_ratio': 1.0}} for n in (first, last)])
                    batch = {'text': [sep.join('aaab')], Fields.stats: [{'other': 7}]}
                    for op in ops:
                        batch = op.compute_stats_batched(batch)
                    self.assertEqual(batch[Fields.stats], [{key: expected, 'other': 7}])

    def test_filter_intersection_with_fusion(self):
        for name, key, sep in self.filters:
            with self.subTest(name=name):
                rows = [{'text': sep.join(text)} for text in ['aaaa', 'aaab', 'abcd']]
                ops = load_ops([
                    {name: {'rep_len': 1, 'min_ratio': 0.6, 'max_ratio': 1.0, 'auto_op_parallelism': False}},
                    {name: {'rep_len': 3, 'max_ratio': 0.5, 'auto_op_parallelism': False}},
                ])
                dataset = NestedDataset.from_list(rows)
                for op in fuse_operators(ops, probe_res=[{'speed': 1}, {'speed': 2}]):
                    dataset = op.run(dataset)
                self.assertEqual([r['text'] for r in dataset], [sep.join('aaab')])
                self.assertEqual(dataset[0][Fields.stats][key], 0.0)

    def test_same_length_reuses_prefilled_ratio(self):
        for name, key, sep in self.filters:
            with self.subTest(name=name):
                ops = load_ops([{name: {'rep_len': 1, 'max_ratio': limit}} for limit in (1.0, 0.5)])
                batch = {'text': [sep.join('aaaa')], Fields.stats: [{key: 0.25}]}
                for op in ops:
                    batch = op.compute_stats_batched(batch)
                    self.assertEqual(list(op.process_batched(batch)), [True])
                self.assertEqual(batch[Fields.stats], [{key: 0.25}])

    def test_probe_cannot_move_a_consumer_before_the_refresh(self):
        ops = load_ops([
            {'character_repetition_filter': {'rep_len': n, 'max_ratio': limit, 'auto_op_parallelism': False}}
            for n, limit in [(8, 1.0), (1, 1.0), (1, 0.5)]
        ])
        dataset = NestedDataset.from_list([{'text': 'aaaa'}, {'text': 'abcd'}])
        for op in fuse_operators(ops, probe_res=[{'speed': i} for i in (1, 2, 3)]):
            dataset = op.run(dataset)
        self.assertEqual([r['text'] for r in dataset], ['abcd'])

    def test_reconstructed_filter_uses_current_column(self):
        for name, key, sep in self.filters:
            with self.subTest(name=name):
                recipe = [{name: {'rep_len': 1, 'text_key': col}} for col in ('title', 'text')]
                first, last = load_ops(recipe)
                batch = {'title': [sep.join('abcd')], 'text': [sep.join('aaaa')], Fields.stats: [{}]}
                last = type(last)(*last._init_args, **last._init_kwargs)
                result = last.compute_stats_batched(first.compute_stats_batched(batch))
                self.assertEqual(result[Fields.stats], [{key: 1.0}])
                self.assertEqual(recipe[1], {name: {'rep_len': 1, 'text_key': 'text'}})
