import unittest
from unittest.mock import Mock, patch

from data_juicer.core.data import NestedDataset as Dataset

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

    def test_en_case_default(self):
        self._test_en_case(context=False)

    def test_en_case_context(self):
        self._test_en_case(context=True)

    def test_recompute_missing_and_null_scores_when_reusing_stats(self):
        tokenizer = Mock()
        tokenizer.encode_as_pieces.return_value = ["example"]
        model = Mock()
        model.score.return_value = -2.0
        module = "data_juicer.ops.filter.perplexity_filter"
        score = StatsKeys.perplexity
        cases = [
            (
                [{score: 0.0, "text_len": 7}, {"text_len": 7}, {score: None, "text_len": 7}, None],
                [{score: 0.0, "text_len": 7}, {score: 10.0, "text_len": 7},
                 {score: 10.0, "text_len": 7}, {score: 10.0, "text_len": None}],
                3,
            ),
            (
                [{score: None, "text_len": 7}, None],
                [{score: 10.0, "text_len": 7}, {score: 10.0, "text_len": None}],
                2,
            ),
        ]
        for stats, expected, uncached_rows in cases:
            with self.subTest(stats=stats):
                tokenizer.reset_mock()
                model.reset_mock()
                dataset = Dataset.from_dict({"text": ["example"] * len(stats), Fields.stats: stats})
                with (
                    patch(f"{module}.prepare_model", side_effect=["tokenizer", "kenlm"]),
                    patch(f"{module}.get_model", side_effect={"tokenizer": tokenizer, "kenlm": model}.__getitem__),
                ):
                    op = PerplexityFilter(max_ppl=20, batch_size=1)
                    result = dataset.map(op.compute_stats, batched=True, batch_size=op.batch_size)
                    result = result.filter(op.process, batched=True, batch_size=op.batch_size)
                self.assertEqual(list(result[Fields.stats]), expected)
                self.assertEqual(model.score.call_count, uncached_rows)
                self.assertEqual(tokenizer.encode_as_pieces.call_count, uncached_rows)


if __name__ == '__main__':
    unittest.main()
