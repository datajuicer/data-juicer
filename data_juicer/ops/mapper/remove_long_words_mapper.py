# Some code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

import sys

from ..base_op import OPERATORS, Mapper
from ..common import (
    SPECIAL_CHARACTERS,
    merge_on_whitespace_tab_newline,
    split_on_newline_tab_whitespace,
    strip,
)

_CHUNK_CHAR_LIMIT = 65536


@OPERATORS.register_module("remove_long_words_mapper")
class RemoveLongWordsMapper(Mapper):
    """Mapper to remove long words within a specific range.

    This operator filters out words in the text that are either shorter than the specified
    minimum length or longer than the specified maximum length. Words are first checked with
    their original length, and if they do not meet the criteria, they are stripped of
    special characters and re-evaluated. The key metric used is the character-based length
    of each word. The processed text retains only the words that fall within the defined
    length range. This operator processes text in batches for efficiency."""

    _batched_op = True

    def __init__(self, min_len: int = 1, max_len: int = sys.maxsize, *args, **kwargs):
        """
        Initialization method.

        :param min_len: The min mapper word length in this op, words
            will be filtered if their length is below this parameter.
        :param max_len: The max mapper word length in this op, words
            will be filtered if their length exceeds this parameter.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_len = min_len
        self.max_len = max_len

    def should_keep_long_word(self, word):
        word_len = len(word)
        if self.min_len <= word_len <= self.max_len:
            return True
        # Only strip when word is too long; if too short, stripping won't help
        if word_len > self.max_len:
            return self.min_len <= len(strip(word, SPECIAL_CHARACTERS)) <= self.max_len
        return False

    def _process_span(self, text: str) -> str:
        sentences = split_on_newline_tab_whitespace(text)
        sentences = [
            [[word for word in subsentence if self.should_keep_long_word(word)] for subsentence in sentence]
            for sentence in sentences
        ]
        return merge_on_whitespace_tab_newline(sentences)

    def _process_text(self, text: str) -> str:
        text_len = len(text)
        if text_len <= _CHUNK_CHAR_LIMIT:
            return self._process_span(text)

        # Keep complete lines together so the nested lists only span a chunk or one oversized line.
        parts = []
        start = 0
        while start < text_len:
            target = start + _CHUNK_CHAR_LIMIT
            end = text_len
            if target < text_len:
                newline_idx = text.rfind("\n", start, target + 1)
                if newline_idx == -1:
                    newline_idx = text.find("\n", target + 1)
                if newline_idx != -1:
                    end = newline_idx

            if start == 0 and end == text_len:
                return self._process_span(text)
            if end > start:
                span_result = self._process_span(text[start:end])
                if span_result:
                    parts.append(span_result)
            start = end + 1

        # The merge helper drops empty lines, including chunks with no surviving words.
        if not parts:
            return ""
        if len(parts) == 1:
            return parts[0]
        return "\n".join(parts)

    def process_batched(self, samples):
        for idx, text in enumerate(samples[self.text_key]):
            samples[self.text_key][idx] = self._process_text(text)
        return samples
