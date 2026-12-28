import json
import tempfile

from data_juicer.core.data import NestedDataset
from data_juicer.ops.common import (
    SPECIAL_CHARACTERS,
    get_words_from_document,
    words_refinement,
)
from data_juicer.ops.filter.flagged_words_filter import FlaggedWordFilter
from data_juicer.ops.filter.stopwords_filter import StopWordsFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class WordListRatioStreamingTest(DataJuicerTestCaseBase):
    def test_long_documents_match_whole_document_refinement(self):
        texts = [
            "",
            "😸 !\t\n",
            ("The café! \t😀 THAT\n abc\rdef a\u00a0b İ THAT " * 5000) + "The",
            "work " * 13107 + "THAT café",
            "a" * (3 * 65536) + " The",
            "the\rthat the\u00a0that",
        ]
        vocabulary = ["the", "that", "café", "i\u0307", "the\rthat", "the\u00a0that"]
        with tempfile.TemporaryDirectory() as word_dir:
            for name in ("stopwords", "flagged_words"):
                with open(f"{word_dir}/{name}.json", "w", encoding="ascii") as stream:
                    json.dump({"en": vocabulary}, stream)
            operators = [
                (StopWordsFilter(stopwords_dir=word_dir), StatsKeys.stopwords_ratio),
                (FlaggedWordFilter(flagged_words_dir=word_dir), StatsKeys.flagged_words_ratio),
            ]
            data = NestedDataset.from_list([{"text": text, Fields.stats: {}} for text in texts])
            for op, key in operators:
                with self.subTest(op=op._name):
                    scored = data.map(op.compute_stats, batched=op.is_batched_op())
                    actual = [row[Fields.stats][key] for row in scored]
                    expected = []
                    for text in texts:
                        refined = words_refinement(
                            get_words_from_document(text), lower_case=True, strip_chars=SPECIAL_CHARACTERS
                        )
                        expected.append(
                            len([word for word in refined if word in vocabulary]) / len(refined) if refined else 0.0
                        )
                    self.assertEqual(actual, expected)
