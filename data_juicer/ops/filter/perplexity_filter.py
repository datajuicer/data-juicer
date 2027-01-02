# Some code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

import re

from data_juicer.utils.constant import Fields, InterVars, StatsKeys
from data_juicer.utils.model_utils import get_model, prepare_model

from ..base_op import OPERATORS, Filter
from ..common import get_words_from_document
from ..op_fusion import INTER_WORDS

OP_NAME = "perplexity_filter"
_BLOCK_SIZE = 64 * 1024
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"
_LINE_END = re.compile(r"\r\n|[" + _LINE_BREAKS + "]")


def _line_blocks(text: str):
    """End each block at a line boundary so KenLM sees complete sentences."""
    # Joined SentencePiece tokens usually form one long line.
    if len(text) > _BLOCK_SIZE and not any(c in text for c in _LINE_BREAKS):
        yield text
        return
    start = 0
    while start + _BLOCK_SIZE < len(text):
        boundary = _LINE_END.search(text, start + _BLOCK_SIZE)
        if boundary is None:
            break
        yield text[start : boundary.end()]
        start = boundary.end()
    yield text[start:]


def _long_line_word_count(line: str) -> int:
    """Count str.split() words without retaining a second full token list."""
    count = 0
    for start in range(0, len(line), _BLOCK_SIZE):
        count += len(line[start : start + _BLOCK_SIZE].split())
        # A word spanning a boundary appears in both adjacent blocks.
        if start and not line[start - 1].isspace() and not line[start].isspace():
            count -= 1
    return count


def _perplexity(text: str, model) -> float:
    logits, length = 0, 0
    for block in _line_blocks(text):
        for line in block.splitlines():
            logits += model.score(line)
            count = len(line.split()) if len(line) <= _BLOCK_SIZE else _long_line_word_count(line)
            length += count + 1
    return 10.0 ** (-logits / length) if length else 0.0


@OPERATORS.register_module(OP_NAME)
@INTER_WORDS.register_module(OP_NAME)
class PerplexityFilter(Filter):
    """Filter to keep samples with perplexity score in a specified range.

    This operator computes the perplexity of text samples using a Hugging Face tokenizer and
    a KenLM language model. It keeps samples with perplexity scores within the specified
    minimum and maximum values. The perplexity is calculated character-based by default. If
    the perplexity is already computed, it will be reused from the 'perplexity' field in the
    sample's stats. The operator supports batched operations for efficiency."""

    _batched_op = True

    def __init__(self, lang: str = "en", min_ppl: float = 0, max_ppl: float = 1500, *args, **kwargs):
        """
        Initialization method.

        :param lang: Compute perplexity for samples in which language.
        :param min_ppl: The min filter perplexity in this op.
        :param max_ppl: The max filter perplexity in this op.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_ppl = min_ppl
        self.max_ppl = max_ppl
        self.lang = lang
        self.sp_model_key = prepare_model(model_type="sentencepiece", lang=lang)
        self.kl_model_key = prepare_model(model_type="kenlm", lang=lang)

    def compute_stats_batched(self, samples, context=False):
        samples_list = samples[self.text_key]
        samples_stats = samples[Fields.stats]
        words_key = f"{InterVars.words}-{self.sp_model_key}-{self.text_key}"
        tokenizer = get_model(self.sp_model_key)

        for idx, stat in enumerate(samples_stats):
            # check if it's computed already
            if StatsKeys.perplexity in stat:
                continue
            # tokenization
            if context and words_key in samples[Fields.context][idx]:
                words = samples[Fields.context][idx][words_key]
            else:
                words = get_words_from_document(
                    samples_list[idx], token_func=tokenizer.encode_as_pieces if tokenizer else None
                )
                if context:
                    samples[Fields.context][idx][words_key] = words
            text = " ".join(words)
            del words  # Fused runs retain their copy in the shared context.
            ppl = _perplexity(text, get_model(self.kl_model_key))
            del text
            samples_stats[idx][StatsKeys.perplexity] = round(ppl, 1)

        return samples

    def process_batched(self, samples):
        assert isinstance(samples[Fields.stats], list)
        return map(
            lambda stat: self.get_keep_boolean(stat[StatsKeys.perplexity], self.min_ppl, self.max_ppl),
            samples[Fields.stats],
        )
