# flake8: noqa: E501

import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.remove_repeat_sentences_mapper import \
    RemoveRepeatSentencesMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RemoveRepeatSentencesMapperTest(DataJuicerTestCaseBase):

    def _run_helper(self, samples, op):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_long_multiline_input_preserves_lines_and_deduplicates_across_chunks(self):
        op = RemoveRepeatSentencesMapper(tokenizer=lambda line: [line])
        long_line = '长' * (256 * 1024 + 1)
        text = 'repeat\n\n' + long_line + '\nrepeat\nunique\r\n\n'
        result = op.process_batched({'text': [text]})
        self.assertEqual(result['text'], ['repeat\n\n' + long_line + '\n\nunique\r\n\n'])

    def test_text(self):

        samples = [{
            'text':
            '今天天气真不错，阳光明媚，适合出去散步。小明说：“今天天气真不错，我们去海边吧。” 小红回答说：“好主意！” 但是，小李觉得：“今天天气真不错，我们去爬山吧。” 今天天气真不错，阳光明媚，适合出去散步。昨天下了一整天的雨，今天终于放晴了。昨天下了一整天的雨，今天终于放晴了。',
            'target':
            '今天天气真不错，阳光明媚，适合出去散步。小明说：“今天天气真不错，我们去海边吧。” 小红回答说：“好主意！” 但是，小李觉得：“今天天气真不错，我们去爬山吧。”昨天下了一整天的雨，今天终于放晴了。',
        }, {
            'text':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? The quick brown fox jumps over the lazy dog. Speaking of weather, yesterday was quite dreary; however, today is absolutely delightful. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? "Let\'s seize the day," Tom exclaimed, full of enthusiasm. "Let\'s seize the day," Tom exclaimed, full of enthusiasm.',
            'target':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? Speaking of weather, yesterday was quite dreary; however, today is absolutely delightful. "Let\'s seize the day," Tom exclaimed, full of enthusiasm.'
        }, {
            'text': '''我很开心 。但是你不开心  。我很开心 。\n你好呀！我很开心 。我好的。你好呀！''',
            'target': '''我很开心 。但是你不开心  。\n你好呀！我好的。'''
        }, {
            'text':
            '默认配置下，长度低于2的句子不会被去重。去重？去重。去重！重。重...... 重! 1234？3215. 1234. 3. 3. 3',
            'target':
            '默认配置下，长度低于2的句子不会被去重。去重？重。重...... 重! 1234？3215. 3. 3. 3'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_text2(self):

        samples = [{
            'text':
            'Life is what happens when you\'re busy making other plans. John Lennon once said. Life is what happens when you\'re busy making other plans. This phrase has resonated with many people over the years. 人生就是当你忙于制定其他计划时发生的事情。对很多人来说，这句话引起了共鸣。',
            'target':
            'Life is what happens when you\'re busy making other plans. John Lennon once said. This phrase has resonated with many people over the years. 人生就是当你忙于制定其他计划时发生的事情。对很多人来说，这句话引起了共鸣。',
        }, {
            'text':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? The quick brown fox jumps over the lazy dog. Speaking of weather, yesterday was quite dreary; however, today is absolutely delightful. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? "Let\'s seize the day," Tom exclaimed, full of enthusiasm. "Let\'s seize the day," Tom exclaimed, full of enthusiasm.',
            'target':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing how a simple sentence can contain every letter of the alphabet? Speaking of weather, yesterday was quite dreary; however, today is absolutely delightful. "Let\'s seize the day," Tom exclaimed, full of enthusiasm.'
        }, {
            'text': '''我很开心 。但是你不开心  。我很开心 。\n你好呀！我很开心 。我好的。你好呀！''',
            'target': '''我很开心 。但是你不开心  。\n你好呀！我好的。你好呀！'''
        }, {
            'text': '去重？去重。去重！重。重...... 重! 1234？3215. 1234. 3. 3. 3',
            'target': '去重？去重。去重！重。重...... 重! 1234？3215. 1234. 3. 3. 3'
        }]

        op = RemoveRepeatSentencesMapper(lowercase=True,
                                         ignore_special_character=False,
                                         min_repeat_sentence_length=5)
        self._run_helper(samples, op)

    def test_digit_before_closing_quote(self):

        samples = [{
            'text': 'The board is 6’ long. The rope is 6’ long.',
            'target': 'The board is 6’ long. The rope is 6’ long.'
        }, {
            'text': 'Use a 2” pipe here. Use a 2” pipe there.',
            'target': 'Use a 2” pipe here. Use a 2” pipe there.'
        }, {
            'text': 'He said “Stop.” He said “Stop.”',
            'target': 'He said “Stop.”'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_dot_inside_a_word_is_not_a_sentence_boundary(self):

        samples = [{
            'text': 'Docs are at example.com for you. Mirrors live at test.com for you.',
            'target': 'Docs are at example.com for you. Mirrors live at test.com for you.'
        }, {
            'text': 'See https://github.com/org/repo for code. The demo is at https://gitlab.com/org/repo for code.',
            'target': 'See https://github.com/org/repo for code. The demo is at https://gitlab.com/org/repo for code.'
        }, {
            'text': 'Open config.yaml and save. Open config.yaml and save.',
            'target': 'Open config.yaml and save.'
        }, {
            'text': '今天很好.明天也好.今天很好.',
            'target': '今天很好.明天也好.'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_dot_between_non_ascii_digits_is_not_a_sentence_boundary(self):

        samples = [{
            'text': 'Price rose to ١.٥ dollars. It fell to ٢.٥ dollars.',
            'target': 'Price rose to ١.٥ dollars. It fell to ٢.٥ dollars.'
        }, {
            'text': 'Price rose to ١.٥ dollars. Price rose to ١.٥ dollars.',
            'target': 'Price rose to ١.٥ dollars.'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_decimal_point_is_not_a_sentence_boundary(self):

        samples = [{
            'text': 'Item A costs 19.99. Item B costs 20.99.',
            'target': 'Item A costs 19.99. Item B costs 20.99.'
        }, {
            'text': 'Read section 1.25. Read section 2.25.',
            'target': 'Read section 1.25. Read section 2.25.'
        }, {
            'text': 'v1.2.3 is out. v1.2.4 is out.',
            'target': 'v1.2.3 is out. v1.2.4 is out.'
        }, {
            'text': 'The price is 3.14. The price is 3.14.',
            'target': 'The price is 3.14.'
        }, {
            'text': 'It ends with 5. It ends with 5.',
            'target': 'It ends with 5.'
        }, {
            'text': 'It is done. 2 more remain. It is done. 3 remain.',
            'target': 'It is done. 2 more remain. 3 remain.'
        }, {
            'text': '已完成步骤1。2人继续。已完成步骤1。3人离开。',
            'target': '已完成步骤1。2人继续。3人离开。'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_punctuation_run_ends_one_sentence(self):
        # A repeated sentence that ends with "?!", "!!" or "......" is removed
        # whole; no stray punctuation is left on the previous sentence.
        samples = [
            {'text': 'What?! First. What?! Second.',
             'target': 'What?! First. Second.'},
            {'text': 'Really!! Yes. Really!! No.',
             'target': 'Really!! Yes. No.'},
            {'text': 'Hi?? A. Hi?? B.',
             'target': 'Hi?? A. B.'},
            {'text': '真的吗？！好的。真的吗？！不行。',
             'target': '真的吗？！好的。不行。'},
            {'text': 'Wait......really? Wait......really?',
             'target': 'Wait......really?'},
            # dots between letters stay inside the sentence, like a single dot
            {'text': 'One...two. Three...two.',
             'target': 'One...two. Three...two.'},
        ]
        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_letters_of_other_scripts_are_not_special_characters(self):

        samples = [{
            'text': 'Я люблю тебя. Он пошёл домой. Я люблю тебя.',
            'target': 'Я люблю тебя. Он пошёл домой.'
        }, {
            'text': '나는 학생 입니다. 그는 의사 입니다.',
            'target': '나는 학생 입니다. 그는 의사 입니다.'
        }, {
            'text': 'Ελπίζω να είσαι καλά. Θα τα πούμε αύριο.',
            'target': 'Ελπίζω να είσαι καλά. Θα τα πούμε αύριο.'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_emoji_variation_selector_and_keycap_are_special_characters(self):

        samples = [{
            'text': 'Daily forecast\u2600\ufe0f. Daily forecast.',
            'target': 'Daily forecast\u2600\ufe0f.'
        }, {
            'text': 'Press 1\ufe0f\u20e3 now. Press 1 now.',
            'target': 'Press 1\ufe0f\u20e3 now.'
        }]

        op = RemoveRepeatSentencesMapper()
        self._run_helper(samples, op)

    def test_custom_tokenizer_callable(self):

        from nltk.tokenize import sent_tokenize

        samples = [{
            'text':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing? The quick brown fox jumps over the lazy dog. Speaking of weather, today is delightful.',
            'target':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing? Speaking of weather, today is delightful.'
        }]

        op = RemoveRepeatSentencesMapper(tokenizer=sent_tokenize)
        self._run_helper(samples, op)

    def test_custom_tokenizer_lambda_str(self):

        samples = [{
            'text':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing? The quick brown fox jumps over the lazy dog. Speaking of weather, today is delightful.',
            'target':
            'The quick brown fox jumps over the lazy dog. Isn\'t it amazing? Speaking of weather, today is delightful.'
        }]

        op = RemoveRepeatSentencesMapper(
            tokenizer="lambda text: __import__('nltk').sent_tokenize(text)")
        self._run_helper(samples, op)

    def test_custom_tokenizer_preserves_decimals(self):

        from nltk.tokenize import sent_tokenize

        samples = [{
            'text':
            'The package weighs 2.5 kg and ships tomorrow. Delivery takes 3 days. The package weighs 2.5 kg and ships tomorrow. Please confirm the order.',
            'target':
            'The package weighs 2.5 kg and ships tomorrow. Delivery takes 3 days. Please confirm the order.'
        }]

        op = RemoveRepeatSentencesMapper(tokenizer=sent_tokenize)
        self._run_helper(samples, op)

    def test_custom_tokenizer_invalid_type(self):

        with self.assertRaises(ValueError):
            RemoveRepeatSentencesMapper(tokenizer=123)

    def test_custom_tokenizer_invalid_lambda_str(self):

        with self.assertRaises(ValueError):
            RemoveRepeatSentencesMapper(tokenizer="not a lambda")

    def test_custom_tokenizer_lambda_wrong_arity(self):

        with self.assertRaises(ValueError):
            RemoveRepeatSentencesMapper(tokenizer="lambda a, b: a")


if __name__ == '__main__':
    unittest.main()
