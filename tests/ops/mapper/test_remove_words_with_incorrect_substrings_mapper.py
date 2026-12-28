import unittest
from unittest.mock import Mock, patch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.remove_words_with_incorrect_substrings_mapper import \
    RemoveWordsWithIncorrectSubstringsMapper  # noqa: E501
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RemoveWordsWithIncorrectSubstringsMapperTest(DataJuicerTestCaseBase):

    def _run_remove_words_with_incorrect_sbstrings(self, samples, op):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_en_case(self):

        samples = [
            {
                'text':
                'This paper proposed a novel https://whiugc.com method on LLM',
                'target': 'This paper proposed a novel method on LLM'
            },
            {
                'text':
                "plusieurs èrdash@hqbchd.ckd d'accéder à ces wwwasdasd fonc",
                'target': "plusieurs èrdash@hqbchd.ckd d'accéder à ces fonc"
            },
        ]

        op = RemoveWordsWithIncorrectSubstringsMapper(
            substrings=['http', 'www', '.com', 'href', '//'])
        self._run_remove_words_with_incorrect_sbstrings(samples, op)

    def test_candidate_scan_preserves_stripping_and_whitespace(self):
        cases = [
            ([".com", "//"], "keep  //word\t.com\n\tplain!\n\n", "keep //word\t.com\nplain!"),
            ([".com"], "a.com/path aXcom/path\n  keep\twords  ", "aXcom/path\nkeep\twords"),
            ([""], "one two\nthree", ""),
            ([], " one  two\tthree\n\n", "one two\tthree"),
        ]
        for substrings, text, target in cases:
            with self.subTest(substrings=substrings):
                op = RemoveWordsWithIncorrectSubstringsMapper(substrings=substrings)
                self._run_remove_words_with_incorrect_sbstrings([{"text": text, "target": target}], op)

    def test_zh_case(self):

        samples = [{
            'text': '你好，请问你是谁',
            'target': '你好，请问你是谁'
        }, {
            'text': '欢迎来到阿里巴巴！',
            'target': '欢迎来到阿里巴巴！'
        }, {
            'text': '根据算子使用情况增量安装方案确定',
            'target': '根据使用情况增量安装方案确定'
        }, {
            'text': '请用百度www.baidu.com进行搜索',
            'target': '请用百度www.baidu.进行搜索'
        }]

        op = RemoveWordsWithIncorrectSubstringsMapper(lang='zh',
                                                      tokenization=True,
                                                      substrings=['com', '算子'])
        self._run_remove_words_with_incorrect_sbstrings(samples, op)

    def test_tokenization_keeps_spaces_between_words(self):
        # sentencepiece marks the space before a token with "▁"
        cases = [
            (['▁see', '▁http', 's', '▁for', '▁the', '▁data'], 'see s for the data'),
            (['▁the', '▁', 'http', '▁data', '▁set', 's'], 'the data sets'),
            (['▁http', '▁data', '▁http'], 'data'),
            (['▁使用', 'http', '算子'], '使用算子'),
        ]
        module = 'data_juicer.ops.mapper.remove_words_with_incorrect_substrings_mapper'
        with patch(f'{module}.prepare_model'), patch(f'{module}.get_model') as get_model:
            op = RemoveWordsWithIncorrectSubstringsMapper(tokenization=True)
            for pieces, target in cases:
                with self.subTest(pieces=pieces):
                    get_model.return_value = Mock(encode_as_pieces=Mock(return_value=pieces))
                    text = ''.join(pieces).replace('▁', ' ').strip()
                    self.assertEqual(op.process_batched({'text': [text]})['text'], [target])


if __name__ == '__main__':
    unittest.main()
