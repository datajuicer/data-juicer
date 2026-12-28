import unicodedata
import unittest

from data_juicer.ops.common import SPECIAL_CHARACTERS, words_refinement
from data_juicer.ops.common.special_characters import OTHER_SPECIAL_CHARACTERS
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class SpecialCharactersTest(DataJuicerTestCaseBase):

    def test_sentence_punctuation_is_stripped(self):
        self.assertEqual(
            words_refinement(['है।', 'हैं॥', 'ہے۔', 'کیا؟', 'هو؛'],
                             strip_chars=SPECIAL_CHARACTERS),
            ['है', 'हैं', 'ہے', 'کیا', 'هو'])

    def test_no_letters_or_vowel_signs(self):
        # ordinal indicators and modifier letters used as apostrophes or
        # stress marks are symbols here, not letters of a word
        allowed = set("ªºʺʻʼˈˌː")
        letters = sorted(
            c for c in set(OTHER_SPECIAL_CHARACTERS) if c not in allowed
            and unicodedata.category(c)[0] in "LM"
        )
        self.assertEqual(letters, [])

    def test_words_keep_their_letters(self):
        words = ["هذا", "كتابه", "الله", "altı", "sø", "一个", "コーヒー", "है"]
        self.assertEqual(
            words_refinement(words, strip_chars=SPECIAL_CHARACTERS), words)
        self.assertEqual(
            words_refinement(["«هذا»،", "(altı)."], strip_chars=SPECIAL_CHARACTERS),
            ["هذا", "altı"])

    def test_no_break_space(self):
        self.assertEqual(
            words_refinement(['pourquoi\u00a0?', '«\u00a0oui\u00a0»', '\u00a0'],
                             strip_chars=SPECIAL_CHARACTERS),
            ['pourquoi', 'oui'])


if __name__ == '__main__':
    unittest.main()
