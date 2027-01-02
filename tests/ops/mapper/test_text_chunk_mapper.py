import sys
import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.text_chunk_mapper import TextChunkMapper
from data_juicer.utils.constant import DEFAULT_API_MODEL
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TextChunkMapperTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, target):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, batch_size=2)

        for d, t in zip(dataset, target):
            self.assertEqual(d['text'], t['text'])

    def test_naive_text_chunk(self):

        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
            },
            {
                'text':
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(split_pattern='\n')
        self._run_helper(op, ds_list, tgt_list)

    def test_split_pattern_drops_visible_delimiters(self):
        ds_list = [
            {
                'text': 'a_@@@_b_@@@_c'
            },
        ]
        tgt_list = [
            {
                'text': 'a'
            },
            {
                'text': 'b'
            },
            {
                'text': 'c'
            },
        ]
        op = TextChunkMapper(split_pattern='_@@@_')
        self._run_helper(op, ds_list, tgt_list)
    
    def test_max_len_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and "
            },
            {
                'text': "it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT"
            },
            {
                'text':
                '4, plusieurs manière'
            },
            {
                'text':
                "s d'accéder à ces fo"
            },
            {
                'text':
                'nctionnalités sont c'
            },
            {
                'text':
                'onçues simultanément'
            },
            {
                'text':
                '.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(max_len=20, split_pattern=None)
        self._run_helper(op, ds_list, tgt_list)
    
    def test_max_len_text_chunk_overlap_len(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and "
            },
            {
                'text': "d it's a happy day!"
            },
            {
                'text': "Sur la plateforme MT"
            },
            {
                'text': 'MT4, plusieurs maniè'
            },
            {
                'text': "ières d'accéder à ce"
            },
            {
                'text': 'ces fonctionnalités '
            },
            {
                'text': 's sont conçues simul'
            },
            {
                'text': 'ultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(max_len=20, overlap_len=2)
        self._run_helper(op, ds_list, tgt_list)
    
    def test_max_len_and_split_pattern_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and "
            },
            {
                'text': "d it's a happy day!"
            },
            {
                'text': "Sur la plateforme MT"
            },
            {
                'text': 'MT4, plusieurs maniè'
            },
            {
                'text': "ières d'accéder à "
            },
            {
                'text': 'ces fonctionnalités '
            },
            {
                'text': 's sont conçues simul'
            },
            {
                'text': 'ultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(
            max_len=20,
            overlap_len=2,
            split_pattern='\n'
        )
        self._run_helper(op, ds_list, tgt_list)

    def test_tokenizer_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': "Sur la plateforme MT4, plusieurs manières"
            },
            {
                'text': "ières d'accéder à ces fonctionnalités"
            },
            {
                'text': "ités sont conçues simultanément."
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(
            max_len=10,
            overlap_len=1,
            split_pattern=None,
            tokenizer='Qwen/Qwen-7B-Chat',
            trust_remote_code=True
        )
        self._run_helper(op, ds_list, tgt_list)

    def test_tiktoken_tokenizer_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(
            max_len=10,
            overlap_len=1,
            split_pattern=None,
            tokenizer='gpt-4o',
            trust_remote_code=True
        )
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, batch_size=2)
        
        # Verify each chunk's token length does not exceed max_len.
        # The exact chunk count and content may vary across tiktoken versions,
        # but the core contract is that no chunk exceeds max_len tokens.
        results = list(dataset)
        self.assertGreater(len(results), 1)  # Should produce multiple chunks
        
        for row in results:
            text = row['text']
            # Get tokenizer and check token count
            from data_juicer.utils.model_utils import get_model
            _, tokenizer = get_model(op.model_key)
            tokens = tokenizer.encode(text)
            self.assertLessEqual(len(tokens), op.max_len, 
                f"Chunk exceeds max_len: {text!r} has {len(tokens)} tokens")

    def test_dashscope_tokenizer_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': "Sur la plateforme MT4, plusieurs manières"
            },
            {
                'text': "ières d'accéder à ces fonctionnalités"
            },
            {
                'text': "ités sont conçues simultanément."
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(
            max_len=10,
            overlap_len=1,
            split_pattern=None,
            tokenizer=DEFAULT_API_MODEL,
            trust_remote_code=True
        )
        self._run_helper(op, ds_list, tgt_list)

    def test_all_text_chunk(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': "Sur la plateforme MT4, plusieurs manières"
            },
            {
                'text': "ières d'accéder à "
            },
            {
                'text': "ces fonctionnalités sont conçues simultan"
            },
            {
                'text': "anément."
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]
        op = TextChunkMapper(
            max_len=10,
            overlap_len=1,
            split_pattern='\n',
            tokenizer='Qwen/Qwen-7B-Chat',
            trust_remote_code=True
        )
        self._run_helper(op, ds_list, tgt_list)


    def test_recursive_chunk_no_empty_fragments(self):
        """Regression: recursively_chunk must not produce empty strings when
        split_pattern matches at the start of a chunk boundary."""
        ds_list = [
            {'text': '\n\nHello world is a long sentence\n\nFoo bar baz qux'},
        ]
        op = TextChunkMapper(max_len=20, split_pattern='\n\n')
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, batch_size=1)
        texts = [d['text'] for d in dataset]
        for t in texts:
            self.assertTrue(t.strip(), f"Got empty/whitespace fragment: {repr(t)}")

    def test_max_len_overlap_no_tail_chunk(self):
        """With overlap_len, the last chunk must not repeat the end of the
        previous one on its own."""
        text = "Today is Sunday and it's a happy day!"
        op = TextChunkMapper(max_len=20, overlap_len=2, split_pattern=None)
        self.assertEqual(
            op.get_text_chunks(text),
            ['Today is Sunday and ', "d it's a happy day!"])
        op = TextChunkMapper(max_len=10, overlap_len=5, split_pattern=None)
        self.assertEqual(
            op.get_text_chunks(text),
            ['Today is S', ' is Sunday', 'unday and ', " and it's ",
             "it's a hap", 'a happy da', 'py day!'])

    def test_recursive_chunk_consecutive_delimiters(self):
        """Consecutive delimiters should not produce empty fragments."""
        ds_list = [
            {'text': 'aaa\n\n\n\nbbb'},
        ]
        op = TextChunkMapper(max_len=20, split_pattern='\n\n')
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.process, batch_size=1)
        texts = [d['text'] for d in dataset]
        for t in texts:
            self.assertTrue(t.strip(), f"Got empty/whitespace fragment: {repr(t)}")

    def test_split_pattern_long_text_more_chunks_than_recursion_limit(self):
        """A text that needs more chunks than the recursion limit is still
        chunked."""
        num_chunks = sys.getrecursionlimit() + 100
        text = 'abcdefghi ' * num_chunks
        op = TextChunkMapper(max_len=10, split_pattern='\n\n')
        chunks = op.get_text_chunks(text)
        self.assertEqual(len(chunks), num_chunks)
        self.assertEqual(''.join(chunks), text)

    def test_character_windows_preserve_regex_boundaries_and_overlap(self):
        cases = [
            (r'(?<=a)b|c$', 'abcc|abcdef', ['a', 'cc|ab', 'def']),
            (r'^#|(?<=#)x', 'a!x #xBB  Z!', ['a!x #', 'BB  Z!']),
            (r'\|', 'abcd|efghij', ['abcd', 'efghij']),
            (r'\|', '  | \t|abcdefg', ['  | \t', 'abcdef', 'efg']),
        ]
        for pattern, value, chunks in cases:
            with self.subTest(pattern=pattern, value=value):
                op = TextChunkMapper(max_len=6, overlap_len=2, split_pattern=pattern)
                self.assertEqual(op.get_text_chunks(value), chunks)

    def test_tokenizer_keeps_pattern_windows_and_decoded_overlap(self):
        class CharacterTokenizer:
            def encode(self, value):
                return list(value)

            def decode(self, tokens):
                return ''.join(tokens)

        module = 'data_juicer.ops.mapper.text_chunk_mapper'
        with patch(f'{module}.prepare_model'), patch(f'{module}.get_model', return_value=(None, CharacterTokenizer())):
            op = TextChunkMapper(max_len=5, overlap_len=2, split_pattern=r'\|', tokenizer='test')
            self.assertEqual(op.get_text_chunks('abcd|efghijkl'), ['abcd', 'efghi', 'hijkl'])

    def test_byte_level_tokenizer_does_not_split_characters(self):
        # Byte-level BPE tokenizers spend several tokens on a character that
        # has no token of its own; a chunk must not end or start between them.
        class ByteTokenizer:
            def encode(self, value):
                return list(value.encode('utf-8'))

            def decode(self, tokens):
                return bytes(tokens).decode('utf-8', errors='replace')

        text = 'بسم الله الرحمن الرحيم'
        module = 'data_juicer.ops.mapper.text_chunk_mapper'
        cases = [
            (dict(split_pattern=None), ['بسم ', 'الل', 'ه ال', 'رحم', 'ن ال', 'رحي', 'م']),
            (dict(split_pattern=None, overlap_len=2),
             ['بسم ', 'م ال', 'لله ', 'ه ال', 'لرح', 'حمن ', 'ن ال', 'لرح', 'حيم']),
            (dict(split_pattern=r'\n\n'), ['بسم ', 'الل', 'ه ال', 'رحم', 'ن ال', 'رحي', 'م']),
        ]
        with patch(f'{module}.prepare_model'), patch(f'{module}.get_model', return_value=(None, ByteTokenizer())):
            for kwargs, chunks in cases:
                with self.subTest(**kwargs):
                    op = TextChunkMapper(max_len=7, tokenizer='test', **kwargs)
                    self.assertEqual(op.get_text_chunks(text), chunks)

    def test_split_pattern_empty_match_at_start_raises(self):
        """A split_pattern whose only match is an empty string at the start
        raises instead of looping forever on the same text."""
        op = TextChunkMapper(max_len=8, split_pattern=r'(?=Chapter)')
        with self.assertRaisesRegex(ValueError, 'does not shrink'):
            op.get_text_chunks('Chapter One')


if __name__ == '__main__':
    unittest.main()
