# Some code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

import re

from pydantic import PositiveInt

from data_juicer.utils.constant import Fields, InterVars, StatsKeys
from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, Filter
from ..common import SPECIAL_CHARACTERS, get_words_from_document, words_refinement
from ..common.special_characters import SENTENCEPIECE_STRIP_CHARS
from ..op_fusion import INTER_WORDS

OP_NAME = "word_repetition_filter"
_PLAIN_WORD_CHUNK_CHARS = 256 * 1024
_STREAM_PLAIN_TEXT_AT = 1024 * 1024
_WORD_SEPARATOR = re.compile(r"[ \n\t]")


def _plain_word_chunks(text):
    start = 0
    while start < len(text):
        end = min(start + _PLAIN_WORD_CHUNK_CHARS, len(text))
        if end < len(text) and text[end - 1] not in " \n\t" and text[end] not in " \n\t":
            separator = _WORD_SEPARATOR.search(text, end)
            end = separator.start() if separator else len(text)
        words = get_words_from_document(text[start:end])
        yield words_refinement(words, lower_case=True, strip_chars=SPECIAL_CHARACTERS)
        start = end


def _repetition_ratio(word_chunks, n):
    frequencies = {}
    total = 0
    tail = []
    for words in word_chunks:
        if tail:
            words = tail + words
        count = len(words) - n + 1
        for index in range(count):
            ngram = " ".join(words[index : index + n])
            frequencies[ngram] = frequencies.get(ngram, 0) + 1
        total += max(0, count)
        # These words can begin an n-gram completed in the next chunk.
        tail = words[count:] if count > 0 else words
    if total == 0:
        return 0.0
    return sum(count for count in frequencies.values() if count > 1) / total


@OPERATORS.register_module(OP_NAME)
@INTER_WORDS.register_module(OP_NAME)
class WordRepetitionFilter(Filter):
    """Filter to keep samples with word-level n-gram repetition ratio within a specific range.

    This operator calculates the word-level n-gram repetition ratio for each sample and
    filters out those that do not fall within the specified range. The n-gram length and the
    min/max ratio thresholds are configurable. If tokenization is enabled, a Hugging Face
    tokenizer is used to tokenize the text. The key metric, `word_rep_ratio`, is computed as
    the ratio of repeated n-grams to the total number of n-grams. This ratio is then
    compared against the min and max ratio thresholds to decide whether to keep or filter
    the sample. If the ratio is outside the specified range, the sample is filtered out."""

    _batched_op = True

    def __init__(
        self,
        lang: str = "en",
        tokenization: bool = False,
        rep_len: PositiveInt = 10,
        min_ratio: float = 0.0,
        max_ratio: float = 0.5,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param lang: sample in which language.
        :param tokenization: whether to use model to tokenize documents
        :param rep_len: Repetition length for word-level n-gram.
        :param min_ratio: The min filter ratio in this op, samples will
            be filtered if their word-level n-gram repetition ratio is
            below this parameter.
        :param max_ratio: The max filter ratio in this op, samples will
            be filtered if their word-level n-gram repetition ratio
            exceeds this parameter.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.n = rep_len
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self.model_key = None
        self.lang = lang

        if tokenization:
            self.model_key = prepare_model(model_type="sentencepiece", lang=lang)

    def compute_stats_batched(self, samples, context=False):
        samples_list = samples[self.text_key]
        samples_stats = samples[Fields.stats]
        words_key = f"{InterVars.words}-{self.model_key}-{self.text_key}"

        for idx, stat in enumerate(samples_stats):
            # check if it's computed already
            if StatsKeys.word_rep_ratio in stat:
                continue
            text = samples_list[idx]
            if not context and self.model_key is None and len(text) >= _STREAM_PLAIN_TEXT_AT:
                stat[StatsKeys.word_rep_ratio] = _repetition_ratio(_plain_word_chunks(text), self.n)
                continue
            # try to get words from context
            if context and words_key in samples[Fields.context][idx]:
                words = samples[Fields.context][idx][words_key]
            else:
                tokenizer = get_model(self.model_key)
                words = get_words_from_document(text, token_func=tokenizer.encode_as_pieces if tokenizer else None)
                if context:
                    samples[Fields.context][idx][words_key] = words

            # try to get refined words from context
            refined_words_key = (
                f"{InterVars.refined_words}-{self.model_key}-{self.text_key}-" f"True-SPECIAL_CHARS-False-[2]-"
            )
            if self.model_key is not None:
                refined_words_key += "-sentencepiece"
            if context and refined_words_key in samples[Fields.context][idx]:
                words = samples[Fields.context][idx][refined_words_key]
            else:
                words = words_refinement(
                    words,
                    lower_case=True,
                    strip_chars=SENTENCEPIECE_STRIP_CHARS if self.model_key is not None else SPECIAL_CHARACTERS,
                )
                if context:
                    samples[Fields.context][idx][refined_words_key] = words
            stat[StatsKeys.word_rep_ratio] = _repetition_ratio((words,), self.n)

        return samples

    def process_batched(self, samples):
        assert isinstance(samples[Fields.stats], list)
        return map(
            lambda stat: self.get_keep_boolean(stat[StatsKeys.word_rep_ratio], self.min_ratio, self.max_ratio),
            samples[Fields.stats],
        )
