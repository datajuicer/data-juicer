import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.maximum_line_length_filter import \
    MaximumLineLengthFilter
from data_juicer.utils.constant import Fields, InterVars, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class MaximumLineLengthFilterTest(DataJuicerTestCaseBase):
    text_key = 'text'
    ds_list = [{
            text_key: 'a=1\nb\nc=1+2+3+5\nd=6'
        }, {
            text_key:
            "Today is Sund Sund Sund Sunda and it's a happy day!\nYou know"
        }, {
            text_key: 'a v s e e f g a qkc'
        }, {
            text_key: '，。、„”“«»１」「《》´∶：？！（）；–—．～’…━〈〉【】％►'
        }, {
            text_key: 'Do you need a cup of coffee?'
        }, {
            text_key: 'emoji表情测试下😊，😸31231\n'
        }]
    tgt_list = [{
            text_key: 'a v s e e f g a qkc'
        }, {
            text_key: 'emoji表情测试下😊，😸31231\n'
        }]

    def _run_maximum_line_length_filter(self, dataset: Dataset, target_list,
                                        op, context=False):
        if Fields.stats not in dataset.features:
            # TODO:
            # this is a temp solution,
            # only add stats when calling filter op
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        if context:
            dataset = dataset.add_column(name=Fields.context,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(
            op.compute_stats,
            batch_size=op.batch_size,
            fn_kwargs={'context': context}
            )
        dataset = dataset.filter(op.process, batch_size=op.batch_size)
        dataset_test = dataset.select_columns(column_names=[self.text_key])
        res_list = dataset_test.to_list()
        self.assertEqual(res_list, target_list)

        return dataset

    def test_case_default(self):
        dataset = Dataset.from_list(self.ds_list)
        op = MaximumLineLengthFilter(min_len=10, max_len=20, batch_size=3)
        self._run_maximum_line_length_filter(dataset, self.tgt_list, op, context=False)

    def test_case_context(self):
        dataset = Dataset.from_list(self.ds_list)
        op = MaximumLineLengthFilter(min_len=10, max_len=20, batch_size=2)
        dataset = self._run_maximum_line_length_filter(dataset, self.tgt_list, op, context=True)

        dataset = dataset.select_columns(column_names=[Fields.context])
        res_list = dataset.to_list()

        tgt_context_list = [
            {
                Fields.context: {
                    f'{InterVars.lines}-{self.text_key}': tgt[self.text_key].splitlines()
                    }
            } for tgt in self.tgt_list
        ]

        self.assertEqual(res_list, tgt_context_list)

    def test_chunked_stats_match_splitlines(self):
        op = MaximumLineLengthFilter(text_key='body')
        chunk_size = 16
        separators = ('\n', '\r', '\r\n', '\v', '\f', '\x1c', '\x1d',
                      '\x1e', '\x85', '\u2028', '\u2029')
        texts = [
            '',
            'x' * 60,
            '猫' * 60,
            '\n' * 60,
            ('x' * 13 + '\n') * 4,
            'one\n' + '猫' * 40 + '\nlast',
        ]
        texts += [
            'x' * position + separator + '猫' * 20 + separator
            for separator in separators
            for position in (chunk_size - 1, chunk_size, chunk_size + 1)
        ]
        texts += [
            'x' * (chunk_size - 1) + separator + 'y' * 20
            for separator in separators if separator.isascii()
        ]
        samples = {'body': texts, Fields.stats: [{} for _ in texts]}
        with patch('data_juicer.ops.filter.maximum_line_length_filter._LINE_CHUNK_SIZE', chunk_size):
            stats = op.compute_stats_batched(samples)[Fields.stats]
        self.assertEqual(
            [stat[StatsKeys.max_line_length] for stat in stats],
            [max(map(len, text.splitlines()), default=0) for text in texts],
        )


if __name__ == '__main__':
    unittest.main()
