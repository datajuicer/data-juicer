import unicodedata
import unittest

from data_juicer.ops.common import SPECIAL_CHARACTERS, words_refinement
from data_juicer.ops.common.special_characters import OTHER_SPECIAL_CHARACTERS
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class SpecialCharactersTest(DataJuicerTestCaseBase):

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


if __name__ == '__main__':
    unittest.main()
