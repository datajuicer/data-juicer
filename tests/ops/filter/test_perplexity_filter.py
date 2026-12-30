import unittest
from unittest.mock import Mock, call, patch

from data_juicer.core.data import NestedDataset as Dataset

import data_juicer.ops.filter.perplexity_filter as perplexity
from data_juicer.ops.filter.perplexity_filter import PerplexityFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class PerplexityFilterTest(DataJuicerTestCaseBase):

    def _run_perplexity_filter(self, dataset: Dataset, target_list, op, context=False):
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
        dataset_test = dataset.select_columns(column_names=['text'])
        res_list = dataset_test.to_list()
        self.assertEqual(res_list, target_list)
        return dataset

    def _test_en_case(self, context=False):

        ds_list = [{
            'text': "Today is Sunday and it's a happy day!"
        }, {
            'text':
            "Today is Sund Sund Sund Sund Sunda and it's a happy day!"
        }, {
            'text': 'a v s e c s f e f g a qkc'
        }, {
            'text': '，。、„”“«»１」「《》´∶：？！（）；–—．～’…━〈〉【】％►'
        }, {
            'text': 'Do you need a cup of coffee?'
        }, {
            'text': 'emoji表情测试下😊，😸31231'
        }]
        tgt_list = [{
            'text': "Today is Sunday and it's a happy day!"
        }, {
            'text': 'Do you need a cup of coffee?'
        }]
        dataset = Dataset.from_list(ds_list)
        op = PerplexityFilter(lang='en', max_ppl=900, batch_size=2)
        dataset= self._run_perplexity_filter(dataset, tgt_list, op, context)
        if context:
            dataset = dataset.select_columns(column_names=[Fields.context])
            context_list = dataset.to_list()
            res_words_list = [list(context_list[i][Fields.context].values()) \
                for i in range(len(context_list))]
            tgt_words_list = [
                [['▁Today', '▁is', '▁Sunday', '▁and', '▁it', "'", 's', '▁a', '▁happy', '▁day', '!']], 
                [['▁Do', '▁you', '▁need', '▁a', '▁cup', '▁of', '▁coffee', '?']]
            ]
            self.assertListEqual(res_words_list, tgt_words_list)

    def test_long_token_lines_match_python_whitespace_rules(self):
        # A token can span several blocks. KenLM still needs each original
        # line, including empty lines and a CRLF crossing the block boundary.
        pieces = ["abcdefghijk", "x\t\u00a0b", "cd\r\n\r\n", "尾\u2028x\v\f", "a\x1cb\x85"]
        lines = " ".join(pieces).splitlines()
        scorer = Mock()
        scorer.score.side_effect = lambda line: -0.25 * len(line)
        tokenizer = Mock()
        tokenizer.encode_as_pieces.return_value = pieces
        expected = 10 ** (0.25 * sum(map(len, lines)) / sum(len(s.split()) + 1 for s in lines))

        with patch.object(perplexity, "prepare_model", side_effect=["sp", "klm"]):
            op = PerplexityFilter()
        for size in (1, 2, 4, 8, 64):
            scorer.score.reset_mock()
            tokenizer.encode_as_pieces.reset_mock()
            samples = {"text": ["source"], Fields.stats: [{}], Fields.context: [{}]}
            with self.subTest(size=size), patch.object(perplexity, "_BLOCK_SIZE", size), patch.object(
                perplexity, "get_model", side_effect={"sp": tokenizer, "klm": scorer}.get
            ):
                op.compute_stats_batched(samples, context=True)
                self.assertEqual(samples[Fields.stats][0][StatsKeys.perplexity], round(expected, 1))
                self.assertEqual(scorer.score.call_args_list, [call(line) for line in lines])
                samples[Fields.stats] = [{}]
                op.compute_stats_batched(samples, context=True)
                tokenizer.encode_as_pieces.assert_called_once_with("source")
                self.assertEqual(samples[Fields.stats][0][StatsKeys.perplexity], round(expected, 1))

    def test_en_case_default(self):
        self._test_en_case(context=False)

    def test_en_case_context(self):
        self._test_en_case(context=True)


if __name__ == '__main__':
    unittest.main()
