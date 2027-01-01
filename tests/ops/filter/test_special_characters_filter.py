import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.common import SPECIAL_CHARACTERS
from data_juicer.ops.filter.special_characters_filter import (
    _CHUNK_CHARS,
    SpecialCharactersFilter,
)
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class SpecialCharactersFilterTest(DataJuicerTestCaseBase):

    def test_ascii_translation_boundaries(self):
        class CustomText(str):
            def translate(self, table):
                raise AssertionError("Keep the original path for str subclasses")

        ascii_chars = ''.join(map(chr, range(128)))
        texts = [CustomText('a!' * 128), 'a' * 256, '!' * 256, '中，😀' * 100]
        texts.extend((ascii_chars * 3)[:n] for n in (128, 255, 256, 257))
        samples = {'text': texts, Fields.stats: [{} for _ in texts]}
        op = SpecialCharactersFilter()
        op.compute_stats_batched(samples)
        ratios = [sum(c in SPECIAL_CHARACTERS for c in text) / len(text) for text in texts]
        self.assertEqual([s[StatsKeys.special_char_ratio] for s in samples[Fields.stats]], ratios)
        self.assertEqual(list(op.process_batched(samples)), [r <= op.max_ratio for r in ratios])

    def test_long_documents(self):
        ascii_chunk = ''.join(map(chr, range(128))) * (_CHUNK_CHARS // 128)
        texts = ['', ascii_chunk[:-1], ascii_chunk, ascii_chunk + '!',
                 ascii_chunk + '中，😀' * _CHUNK_CHARS + 'a',
                 '，' * (_CHUNK_CHARS + 1)]
        key = StatsKeys.special_char_ratio
        samples = {'text': texts + ['!'],
                   Fields.stats: [{} for _ in texts] + [{key: 0.125}]}
        op = SpecialCharactersFilter(max_ratio=0.5)
        op.compute_stats_batched(samples)
        expected = [sum(c in SPECIAL_CHARACTERS for c in text) / len(text)
                    if text else 0.0 for text in texts] + [0.125]
        self.assertEqual([s[key] for s in samples[Fields.stats]], expected)
        self.assertEqual(list(op.process_batched(samples)),
                         [ratio <= 0.5 for ratio in expected])

    def _run_special_characters_filter(self, dataset: Dataset, target_list,
                                       op):
        if Fields.stats not in dataset.features:
            # TODO:
            # this is a temp solution,
            # only add stats when calling filter op
            dataset = dataset.add_column(name=Fields.stats,
                                         column=[{}] * dataset.num_rows)
        dataset = dataset.map(op.compute_stats, batch_size=op.batch_size)
        dataset = dataset.filter(op.process, batch_size=op.batch_size)
        dataset = dataset.select_columns(column_names=['text'])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)

    def test_case(self):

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
            'text':
            "Today is Sund Sund Sund Sund Sunda and it's a happy day!"
        }, {
            'text': 'Do you need a cup of coffee?'
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecialCharactersFilter(min_ratio=0.0, max_ratio=0.25, batch_size=2)
        self._run_special_characters_filter(dataset, tgt_list, op)

    def test_letters_of_other_scripts(self):
        ds_list = [{
            'text': 'هذه هي المدينة التي ولد فيها والده وعاش فيها حتى نهاية حياته'
        }, {
            'text': 'भारत एक विशाल देश है और इसकी संस्कृति बहुत पुरानी है'
        }]
        dataset = Dataset.from_list(ds_list)
        op = SpecialCharactersFilter(min_ratio=0.0, max_ratio=0.25, batch_size=2)
        self._run_special_characters_filter(dataset, ds_list, op)

    def test_no_break_space_counts_like_a_space(self):
        text = 'Il a dit\u00a0: «\u00a0oui\u00a0». Pourquoi\u00a0?'
        samples = {'text': [text, text.replace('\u00a0', ' ')],
                   Fields.stats: [{}, {}]}
        SpecialCharactersFilter().compute_stats_batched(samples)
        ratios = [s[StatsKeys.special_char_ratio] for s in samples[Fields.stats]]
        self.assertEqual(ratios[0], ratios[1])


if __name__ == '__main__':
    unittest.main()
