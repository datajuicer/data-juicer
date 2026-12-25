import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sentencepiece as spm

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.flagged_words_filter import FlaggedWordFilter
from data_juicer.ops.filter.stopwords_filter import StopWordsFilter
from data_juicer.ops.filter.word_repetition_filter import WordRepetitionFilter
from data_juicer.ops.filter.words_num_filter import WordsNumFilter
from data_juicer.ops.load import load_ops
from data_juicer.ops.op_fusion import FusedFilter, fuse_operators
from data_juicer.utils import model_utils
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_TEST_LANG = "offline_sp_test"


class SentencePieceWordFiltersTest(DataJuicerTestCaseBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._tmp_dir_obj = tempfile.TemporaryDirectory()
        cls.tmp_dir = cls._tmp_dir_obj.name

        corpus_path = os.path.join(cls.tmp_dir, "corpus.txt")
        model_prefix = os.path.join(cls.tmp_dir, f"{_TEST_LANG}.sp")
        corpus_lines = [
            "Today is Sunday and it is a happy day!",
            "Do you need a cup of coffee in the morning?",
            "badword toxicword cleanword anotherword",
            '(open source) "open" (source) open source',
            "đây là có vẻ của tôi trong thành phố",
            "在 实验中 如果 失败 虽然 罕见",
        ]
        with open(corpus_path, "w", encoding="utf-8") as handle:
            for _ in range(10):
                for line in corpus_lines:
                    handle.write(line + "\n")

        spm.SentencePieceTrainer.train(
            input=corpus_path,
            model_prefix=model_prefix,
            vocab_size=300,
            model_type="bpe",
            hard_vocab_limit=False,
            minloglevel=2,
        )

        stopwords = {
            _TEST_LANG: [
                "is",
                "and",
                "it",
                "a",
                "do",
                "you",
                "of",
                "in",
                "the",
                "có vẻ",
                "của tôi",
                "在",
                "如果",
            ]
        }
        flagged_words = {_TEST_LANG: ["badword", "toxicword"]}
        with open(os.path.join(cls.tmp_dir, "stopwords.json"), "w", encoding="utf-8") as handle:
            json.dump(stopwords, handle, ensure_ascii=False)
        with open(os.path.join(cls.tmp_dir, "flagged_words.json"), "w", encoding="utf-8") as handle:
            json.dump(flagged_words, handle, ensure_ascii=False)

    @classmethod
    def tearDownClass(cls):
        cls._tmp_dir_obj.cleanup()
        super().tearDownClass()

    def setUp(self):
        super().setUp()
        self._keys_before = set(model_utils.MODEL_ZOO.keys())
        self._djmc_patcher = patch.object(model_utils, "DJMC", self.tmp_dir)
        self._djmc_patcher.start()

    def tearDown(self):
        self._djmc_patcher.stop()
        for key in list(model_utils.MODEL_ZOO.keys()):
            if key not in self._keys_before:
                model_utils.MODEL_ZOO.pop(key, None)
        super().tearDown()

    def test_stopwords_filter_matches_sentencepiece_words_and_augmented_phrases(self):
        dataset = self.generate_dataset(
            [
                {"text": "Today is Sunday and it is a happy day!"},
                {"text": "cleanword anotherword cleanword"},
                {"text": "在实验中\n如果失败"},
            ]
        )
        op = StopWordsFilter(
            lang=_TEST_LANG,
            tokenization=True,
            min_ratio=0.3,
            stopwords_dir=self.tmp_dir,
            num_proc=1,
        )
        result = self.run_single_op(dataset, op, ["text"])
        self.assertDatasetEqual(
            result,
            [
                {"text": "Today is Sunday and it is a happy day!"},
                {"text": "在实验中\n如果失败"},
            ],
        )

        vi_dataset = self.generate_dataset([{"text": "đây là có vẻ của tôi"}])
        vi_op = StopWordsFilter(
            lang=_TEST_LANG,
            tokenization=True,
            min_ratio=0.15,
            stopwords_dir=self.tmp_dir,
            use_words_aug=True,
            words_aug_group_sizes=[2],
            words_aug_join_char=" ",
            num_proc=1,
        )
        vi_result = self.run_single_op(vi_dataset, vi_op, ["text"])
        self.assertDatasetEqual(vi_result, [{"text": "đây là có vẻ của tôi"}])

    def test_fused_stats_match_standalone_regardless_of_filter_order(self):
        stop = StopWordsFilter(lang=_TEST_LANG, tokenization=True, stopwords_dir=self.tmp_dir, num_proc=1)
        flagged = FlaggedWordFilter(lang=_TEST_LANG, tokenization=True, flagged_words_dir=self.tmp_dir, num_proc=1)
        repeat = WordRepetitionFilter(lang=_TEST_LANG, tokenization=True, rep_len=2, num_proc=1)
        text = "badword in the morning!"

        def compute(ops, context):
            stats, cache = {}, {}
            for op in ops:
                if op is stop:
                    sample = {"text": text, Fields.stats: stats, Fields.context: cache}
                    op.compute_stats_single(sample, context=context)
                else:
                    samples = {"text": [text], Fields.stats: [stats], Fields.context: [cache]}
                    op.compute_stats_batched(samples, context=context)
            return stats

        standalone = compute([stop, flagged, repeat], False)
        self.assertGreater(standalone[StatsKeys.stopwords_ratio], 0)
        for ops in ([stop, flagged, repeat], [flagged, repeat, stop], [repeat, stop, flagged]):
            self.assertEqual(compute(ops, True), standalone)

    def test_words_num_filter_excludes_sentencepiece_whitespace_markers(self):
        dataset = self.generate_dataset(
            [
                {"text": "!\n!\n!\n!"},
                {"text": '"open" (source)'},
                {"text": "open source happy day"},
            ]
        )
        op = WordsNumFilter(
            lang=_TEST_LANG,
            tokenization=True,
            min_num=3,
            max_num=10,
            num_proc=1,
        )
        result = self.run_single_op(dataset, op, ["text"])
        self.assertDatasetEqual(result, [{"text": "open source happy day"}])

    def test_word_repetition_filter_normalizes_sentencepiece_boundary_markers(self):
        dataset = self.generate_dataset(
            [
                {"text": "(open source) open source"},
                {"text": "!\n!\n!\n!"},
                {"text": "Today is a happy day"},
            ]
        )
        op = WordRepetitionFilter(
            lang=_TEST_LANG,
            tokenization=True,
            rep_len=2,
            min_ratio=0.0,
            max_ratio=0.2,
            num_proc=1,
        )
        result = self.run_single_op(dataset, op, ["text"])
        self.assertDatasetEqual(
            result,
            [
                {"text": "!\n!\n!\n!"},
                {"text": "Today is a happy day"},
            ],
        )

    def test_op_fusion_preserves_raw_pieces_for_perplexity_and_strips_for_word_filters(self):
        scored_lines = []
        fake_kenlm = SimpleNamespace(score=lambda line: (scored_lines.append(line), -1.0)[1])

        with patch.dict(model_utils.MODEL_FUNCTION_MAPPING, {"kenlm": lambda *args, **kwargs: fake_kenlm}):
            ops = load_ops(
                [
                    {
                        "stopwords_filter": {
                            "lang": _TEST_LANG,
                            "tokenization": True,
                            "min_ratio": 0.3,
                            "stopwords_dir": self.tmp_dir,
                            "num_proc": 1,
                        }
                    },
                    {
                        "perplexity_filter": {
                            "lang": _TEST_LANG,
                            "max_ppl": 1000.0,
                            "num_proc": 1,
                        }
                    },
                    {
                        "flagged_words_filter": {
                            "lang": _TEST_LANG,
                            "tokenization": True,
                            "max_ratio": 0.045,
                            "flagged_words_dir": self.tmp_dir,
                            "num_proc": 1,
                        }
                    },
                    {
                        "words_num_filter": {
                            "lang": _TEST_LANG,
                            "tokenization": True,
                            "min_num": 4,
                            "num_proc": 1,
                        }
                    },
                    {
                        "word_repetition_filter": {
                            "lang": _TEST_LANG,
                            "tokenization": True,
                            "rep_len": 2,
                            "max_ratio": 0.5,
                            "num_proc": 1,
                        }
                    },
                ]
            )
            fused = fuse_operators(ops)
            self.assertEqual(len(fused), 1)
            self.assertIsInstance(fused[0], FusedFilter)

            dataset = NestedDataset.from_list(
                [
                    {"text": "Today is Sunday and it is a happy day!"},
                    {"text": "badword in the morning!"},
                ]
            )
            kept = fused[0].run(dataset)

        # Normalizing word counts must not make the flagged filter match extra subwords.
        self.assertEqual([row["text"] for row in kept], ["Today is Sunday and it is a happy day!", "badword in the morning!"])
        self.assertEqual(kept[1][Fields.stats][StatsKeys.flagged_words_ratio], 0.0)
        self.assertTrue(any("\u2581" in line for line in scored_lines))
        kept_stats = kept[0][Fields.stats]
        self.assertGreater(kept_stats[StatsKeys.stopwords_ratio], 0.3)
        self.assertEqual(kept_stats[StatsKeys.flagged_words_ratio], 0.0)
        self.assertEqual(kept_stats[StatsKeys.num_words], 9)

    def test_untokenized_mode_preserves_existing_character_semantics(self):
        samples_no_ctx = {"text": ["\u2581 alpha beta"], Fields.stats: [{}]}
        samples_ctx = {"text": ["\u2581 alpha beta"], Fields.stats: [{}], Fields.context: [{}]}
        op = WordsNumFilter(tokenization=False, num_proc=1)
        op.compute_stats_batched(samples_no_ctx, context=False)
        op.compute_stats_batched(samples_ctx, context=True)
        self.assertEqual(samples_no_ctx[Fields.stats][0][StatsKeys.num_words], 3)
        self.assertEqual(
            samples_no_ctx[Fields.stats][0][StatsKeys.num_words],
            samples_ctx[Fields.stats][0][StatsKeys.num_words],
        )


if __name__ == "__main__":
    unittest.main()
