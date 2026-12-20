import unittest
from unittest.mock import patch

from data_juicer.ops.common import helper_func
from data_juicer.ops.common.helper_func import split_on_whitespace
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class HelperFuncTest(DataJuicerTestCaseBase):

    def test_split_on_whitespace_literal_separators(self):
        text = "  a\nb\tc\rd\u00a0e\u2003f\vg  h  "
        cases = {
            (False, False): ["a\nb\tc\rd\u00a0e\u2003f\vg", "h"],
            (True, False): ["a", "b\tc\rd\u00a0e\u2003f\vg", "h"],
            (False, True): ["a\nb", "c\rd\u00a0e\u2003f\vg", "h"],
            (True, True): ["a", "b", "c\rd\u00a0e\u2003f\vg", "h"],
        }
        for (new_line, tab), expected in cases.items():
            with self.subTest(new_line=new_line, tab=tab):
                self.assertEqual(split_on_whitespace(text, new_line, tab), expected)
                self.assertEqual(split_on_whitespace("", new_line, tab), [])
        self.assertEqual(split_on_whitespace(" \t\n\t \n ", True, True), [])

    def test_long_literal_split_uses_regex_only_for_enabled_separators(self):
        large = "x" * 32
        cases = [
            ("short\ntext", True, True, ["short", "text"], False),
            (large + "\ntail", True, False, [large, "tail"], True),
            (large + "\ttail", False, True, [large, "tail"], True),
            (large + "\t\r\u00a0tail\nlast", True, True, [large, "\r\u00a0tail", "last"], True),
            (large + "\n", False, True, [large + "\n"], False),
            (large + " tail", True, True, [large, "tail"], False),
        ]
        with patch.object(helper_func, "_MAX_NATIVE_SPLIT_NORMALIZATION_CHARS", len(large)):
            for text, newline, tab, expected, uses_regex in cases:
                with self.subTest(text=text, newline=newline, tab=tab):
                    with patch.object(helper_func.re, "split", wraps=helper_func.re.split) as regex_split:
                        self.assertEqual(split_on_whitespace(text, newline, tab), expected)
                    self.assertEqual(regex_split.call_count, int(uses_regex))


if __name__ == '__main__':
    unittest.main()
