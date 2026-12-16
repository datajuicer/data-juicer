import re
from itertools import chain
from typing import Union

from pydantic import NonNegativeInt, PositiveInt

from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, Mapper

OP_NAME = "text_chunk_mapper"

# Longest UTF-8 sequence, i.e. the most tokens a byte-level tokenizer can spend
# on a single character.
_MAX_CHAR_TOKENS = 4


def _is_clean_cut(tokenizer, tokens, idx):
    """Whether cutting ``tokens`` before ``idx`` keeps every character whole.

    Byte-level BPE tokenizers (GPT-2, Qwen, Llama 3, tiktoken...) encode a
    character they have no token for as several byte tokens; decoding only
    part of them yields U+FFFD instead of the character.
    """
    if idx <= 0 or idx >= len(tokens):
        return True
    lo, hi = max(0, idx - _MAX_CHAR_TOKENS), idx + _MAX_CHAR_TOKENS
    left = tokenizer.decode(tokens[lo:idx])
    right = tokenizer.decode(tokens[idx:hi])
    return left.count("\ufffd") + right.count("\ufffd") == tokenizer.decode(tokens[lo:hi]).count("\ufffd")


def _clean_cut(tokenizer, tokens, idx, lower):
    """Move the cut ``idx`` back, but not to ``lower``, so that it does not split a character."""
    for cut in range(idx, max(lower, idx - _MAX_CHAR_TOKENS), -1):
        if _is_clean_cut(tokenizer, tokens, cut):
            return cut
    return idx


@OPERATORS.register_module(OP_NAME)
class TextChunkMapper(Mapper):
    """Split input text into chunks based on specified criteria.

    - Splits the input text into multiple chunks using a specified maximum length and a
      split pattern.
    - If `max_len` is provided, the text is split into chunks with a maximum length of
      `max_len`.
    - If `split_pattern` is provided, the text is split at occurrences of the pattern. If
      the length exceeds `max_len`, it will force a cut.
    - The `overlap_len` parameter specifies the overlap length between consecutive chunks if
      the split does not occur at the pattern.
    - Uses a Hugging Face tokenizer to calculate the text length in tokens if a tokenizer
      name is provided; otherwise, it uses the string length.
    - Caches the following stats: 'chunk_count' (number of chunks generated for each
      sample).
    - Raises a `ValueError` if both `max_len` and `split_pattern` are `None` or if
      `overlap_len` is greater than or equal to `max_len`."""

    _batched_op = True

    def __init__(
        self,
        max_len: Union[PositiveInt, None] = None,
        split_pattern: Union[str, None] = r"\n\n",
        overlap_len: NonNegativeInt = 0,
        tokenizer: Union[str, None] = None,
        trust_remote_code: bool = False,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param max_len: Split text into multi texts with this max len if not
            None.
        :param split_pattern: Make sure split in this pattern if it is not None
            and force cut if the length exceeds max_len.
        :param overlap_len: Overlap length of the split texts if not split in
            the split pattern.
        :param tokenizer: The tokenizer name of Hugging Face tokenizers.
            The text length will be calculate as the token num if it is
            offered. Otherwise, the text length equals to string length.
            Support tiktoken tokenizer (such as gpt-4o), dashscope tokenizer (
            such as qwen3.7-max) and huggingface tokenizer.
        :param trust_remote_code: whether to trust the remote code of HF models.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)

        if max_len is None and split_pattern is None:
            raise ValueError("max_len and split_pattern cannot be both None")

        if max_len is not None and overlap_len >= max_len:
            raise ValueError("overlap_len must be less than max_len")

        self.max_len = max_len
        self.overlap_len = overlap_len
        self.split_pattern = split_pattern
        self.tokenizer_name = tokenizer
        if tokenizer is not None:
            self.model_key = prepare_model(
                model_type="api",
                model=tokenizer,
                return_processor=True,
                processor_config={"trust_remote_code": trust_remote_code},
            )

    def _last_split_match(self, window):
        last_match = None
        for match in re.finditer(self.split_pattern, window):
            last_match = match
        if last_match is not None and last_match.end() == 0:
            raise ValueError(
                f"split_pattern {self.split_pattern!r} matches only an "
                "empty string at the start of the remaining text, so "
                "the text does not shrink and cannot be chunked."
            )
        return last_match

    def _chunk_characters_at_pattern(self, text):
        chunks = []
        start = 0
        text_len = len(text)
        while text_len - start > self.max_len:
            # Match against the window itself so anchors and lookarounds see
            # the same boundaries as they do on an isolated string.
            window = text[start : start + self.max_len]
            last_match = self._last_split_match(window)
            if last_match is None:
                chunk = window
                start += self.max_len - self.overlap_len
            else:
                chunk = window[: last_match.start()]
                start += last_match.end()
            if chunk.strip():
                chunks.append(chunk)
        chunks.append(text[start:])
        return chunks

    def recursively_chunk(self, text):
        if self.tokenizer_name is None:
            return self._chunk_characters_at_pattern(text)

        chunks = []
        while True:
            _, tokenizer = get_model(self.model_key)
            tokens = tokenizer.encode(text)
            if len(tokens) <= self.max_len:
                chunks.append(text)
                return chunks

            end = _clean_cut(tokenizer, tokens, self.max_len, 0)
            sub_text = tokenizer.decode(tokens[:end])
            last_match = self._last_split_match(sub_text)
            if last_match is None:
                cur_text = sub_text
                left_start = _clean_cut(tokenizer, tokens, max(end - self.overlap_len, 1), 0)
                left_text = tokenizer.decode(tokens[left_start:])
            else:
                cur_text = sub_text[: last_match.start()]
                left_text = text[last_match.end() :]

            if cur_text.strip():
                chunks.append(cur_text)
            text = left_text

    def get_text_chunks(self, text, rank=None):
        if self.split_pattern is not None and self.max_len is None:
            chunks = re.split(self.split_pattern, text)
            chunks = [t for t in chunks if t is not None and t.strip()]
        elif self.split_pattern is None and self.max_len is not None:
            tokens = text
            total_len = len(text)
            if self.tokenizer_name is not None:
                _, tokenizer = get_model(self.model_key, rank=rank)
                tokens = tokenizer.encode(text)
                total_len = len(tokens)
            if total_len <= self.max_len:
                return [text]
            chunks = []
            start = 0
            while True:
                end = min(start + self.max_len, total_len)
                if self.tokenizer_name is None:
                    chunks.append(tokens[start:end])
                else:
                    end = _clean_cut(tokenizer, tokens, end, start)
                    chunks.append(tokenizer.decode(tokens[start:end]))
                # The rest of the text is already in this chunk
                if end >= total_len:
                    break
                next_start = max(end - self.overlap_len, start + 1)
                if self.tokenizer_name is not None:
                    next_start = _clean_cut(tokenizer, tokens, next_start, start)
                start = next_start
        else:
            chunks = self.recursively_chunk(text)

        return chunks

    def process_batched(self, samples, rank=None):
        sample_num = len(samples[self.text_key])

        samples[self.text_key] = [self.get_text_chunks(text, rank=rank) for text in samples[self.text_key]]

        for key in samples:
            if key != self.text_key:
                samples[key] = [[samples[key][i]] * len(samples[self.text_key][i]) for i in range(sample_num)]

        for key in samples:
            samples[key] = list(chain(*samples[key]))

        return samples
