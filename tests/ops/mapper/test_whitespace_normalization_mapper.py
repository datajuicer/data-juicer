import random
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.common.special_characters import VARIOUS_WHITESPACES
from data_juicer.ops.mapper.whitespace_normalization_mapper import (
    WhitespaceNormalizationMapper,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class WhitespaceNormalizationMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.op = WhitespaceNormalizationMapper()

    def _run_whitespace_normalization(self, samples):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(self.op.process, batch_size=2)

        for data in dataset:
            self.assertEqual(data["text"], data["target"])

    def test_case(self):

        samples = [
            {"text": "x \t              　\u200b\u200c\u200d\u2060￼\u0084y", "target": "x                       y"}
        ]

        self._run_whitespace_normalization(samples)

    def test_each_configured_character(self):
        for character in sorted(VARIOUS_WHITESPACES):
            with self.subTest(character=character):
                text = "left" + character * 3 + "right"
                self.assertEqual(self.op.process_batched({"text": [text]})["text"], ["left   right"])

    def test_preserve_normalization_boundaries(self):
        op = WhitespaceNormalizationMapper(text_key="content")
        cases = (
            ("", ""),
            (" \t\n\r", ""),
            ("  a  b  ", "a  b"),
            ("\nline1\nline2\r\nline3\vline4\fline5\n", "line1\nline2\r\nline3\vline4\fline5"),
            ("\u200bword\u200b", " word "),
            ("x\ufeffy\u0085z", "x\ufeffy\u0085z"),
            ("中文🙂e\u0301", "中文🙂e\u0301"),
        )
        for text, expected in cases:
            with self.subTest(text=text):
                samples = {"content": [text], "id": [7]}
                result = op.process_batched(samples)
                self.assertIs(result, samples)
                self.assertEqual(result, {"content": [expected], "id": [7]})

    def test_mixed_unicode_batch_matches_character_reference(self):
        rng = random.Random(42)
        alphabet = sorted(VARIOUS_WHITESPACES) + list("abc 中文🙂\n\r\v\f\ufeff\u0085e\u0301")
        texts = ["".join(rng.choices(alphabet, k=size)) for size in range(0, 2048, 17)]
        targets = ["".join(" " if c in VARIOUS_WHITESPACES else c for c in text.strip()) for text in texts]
        self._run_whitespace_normalization(
            [{"text": text, "target": target} for text, target in zip(texts, targets, strict=True)]
        )

    def test_empty_batch(self):
        self.assertEqual(self.op.process_batched({"text": []}), {"text": []})


if __name__ == "__main__":
    unittest.main()
