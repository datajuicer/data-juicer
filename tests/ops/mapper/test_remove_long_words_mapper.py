import random
import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.common import (SPECIAL_CHARACTERS,
                                    merge_on_whitespace_tab_newline,
                                    split_on_newline_tab_whitespace)
from data_juicer.ops.mapper import remove_long_words_mapper
from data_juicer.ops.mapper.remove_long_words_mapper import \
    RemoveLongWordsMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def _eager_result(op, text):
    sentences = split_on_newline_tab_whitespace(text)
    filtered = [
        [[word for word in sub if op.should_keep_long_word(word)] for sub in sentence]
        for sentence in sentences
    ]
    return merge_on_whitespace_tab_newline(filtered)


class RemoveLongWordsMapperTest(DataJuicerTestCaseBase):

    def _run_remove_long_words(self, samples, op):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def _process_with_spans(self, op, text):
        with patch.object(remove_long_words_mapper, 'split_on_newline_tab_whitespace',
                          wraps=split_on_newline_tab_whitespace) as split:
            result = op.process_batched({'text': [text]})['text'][0]
        return result, [call.args[0] for call in split.call_args_list]

    def test_bounded_spans(self):
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        result, spans = self._process_with_spans(op, 'ok a\tbeta go\n' * 100_000)
        self.assertLessEqual(max(map(len, spans)), 65_536)
        self.assertGreater(len(spans), 1)
        self.assertEqual(result, '\n'.join(['ok\tbeta go'] * 100_000))

    def test_randomized_multiline_batch(self):
        rng = random.Random(1031)
        tokens = ['a', 'beta', 'overlongword', '!!!abcdefghij😊', '😠😃',
                  'a\u00a0b', ' ', '   ', '\t', '\t\t', '\n', '\r\n']
        tokens.extend(rng.sample(sorted(SPECIAL_CHARACTERS), 4))
        long_text = ''.join(rng.choices(tokens, k=100_000))
        self.assertGreater(len(long_text), 200_000)
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        texts = ['', long_text, '\n\t  \n', 'ok a\tgo', long_text[:90_000]]
        samples = [{'text': text, 'target': _eager_result(op, text)} for text in texts]
        self._run_remove_long_words(samples, op)

    def test_newline_boundaries(self):
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        cases = ['\n' + 'ok ' * 30_000, 'ok' + '\n' * 70_000 + 'go\n\n']
        for offset in (65_535, 65_536, 65_537):
            for prefix in ('', 'ok\ngo\n'):
                line = ('ok ' * 22_000)[:offset - len(prefix)]
                cases.append(prefix + line + '\nbeta\n\n')
        for idx, text in enumerate(cases):
            with self.subTest(case=idx):
                result = op.process_batched({'text': [text]})['text'][0]
                self.assertEqual(result, _eager_result(op, text))

    def test_dropped_spans(self):
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        dropped = 'a\n' * 70_000
        text = dropped + 'ok\n' + dropped + 'go\n' + dropped
        result = op.process_batched({'text': [text, dropped]})
        self.assertEqual(result['text'], ['ok\ngo', ''])
        self.assertEqual(result['text'][0], _eager_result(op, text))

    def test_oversized_line_isolated(self):
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        line = 'abc ' * 25_000
        short = 'ok\ngo'
        for first, second in ((short, line), (line, short)):
            with self.subTest(long_first=first == line):
                text = first + '\n' + second
                result, spans = self._process_with_spans(op, text)
                self.assertEqual([len(span) for span in spans], [len(first), len(second)])
                self.assertEqual(spans, [first, second])
                self.assertEqual(result, _eager_result(op, text))

    def test_single_span(self):
        op = RemoveLongWordsMapper(min_len=2, max_len=10)
        for text in ('', 'ok a\tgo\n', 'abc\n' * 16_384, 'ok a beta go ' * 161_319):
            with self.subTest(length=len(text)):
                result, spans = self._process_with_spans(op, text)
                self.assertEqual(spans, [text])
                self.assertEqual(result, _eager_result(op, text))

    def test_normal_case(self):

        samples = [{
            'text':
            'This paper proposed novel method LLM pretraining.',
            'target':
            'This paper proposed novel method LLM pretraining.'
        }]
        op = RemoveLongWordsMapper(min_len=3, max_len=15)
        self._run_remove_long_words(samples, op)

    def test_long_short_words_case(self):

        samples = [{
            'text':
            'This paper a novel eqeqweqwewqeqwe121e1 method on LLM pretrain.',
            'target': 'This paper novel method LLM pretrain.'
        }, {
            'text':
            'Sur la plateforme MT4, manières à ces fonctionnalités sont conçu',
            'target':
            'Sur plateforme MT4, manières ces fonctionnalités sont conçu'
        }]
        op = RemoveLongWordsMapper(min_len=3, max_len=15)
        self._run_remove_long_words(samples, op)

    def test_special_words_case(self):

        samples = [{
            'text':
            'This paper proposed a novel eqeqweqwewqenhq😊😠 method on LLM.',
            'target':
            'This paper proposed novel eqeqweqwewqenhq😊😠 method LLM.'
        }, {
            'text':
            "Sur la plateforme MT4, plusieurs manières d'accéder0123813976125",
            'target':
            "Sur plateforme MT4, plusieurs manières d'accéder0123813976125"
        }, {
            'text': 'The Mona Lisa doesnÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢t have eyebrows.',
            'target': 'The Mona Lisa have eyebrows.'
        }]
        op = RemoveLongWordsMapper(min_len=3, max_len=15)
        self._run_remove_long_words(samples, op)


if __name__ == '__main__':
    unittest.main()
