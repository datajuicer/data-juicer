# Some code here has been modified from:
# https://huggingface.co/spaces/huggingface/text-data-filtering
# --------------------------------------------------------

from data_juicer.utils.constant import Fields, StatsKeys

from ..base_op import OPERATORS, Filter
from ..common import SPECIAL_CHARACTERS

_CHUNK_CHARS = 64 * 1024
_ASCII_TRANSLATE_MIN = 256
_ASCII_DELETE = {ord(c): None for c in SPECIAL_CHARACTERS if len(c) == 1 and c.isascii()}


def _count_special_characters(text):
    if type(text) is str and _ASCII_TRANSLATE_MIN <= len(text) <= _CHUNK_CHARS and text.isascii():
        return len(text) - len(text.translate(_ASCII_DELETE))
    if type(text) is not str or len(text) <= _CHUNK_CHARS:
        return len([c for c in text if c in SPECIAL_CHARACTERS])

    # Limit the lifetime of matched characters to one chunk. For ASCII
    # chunks, translate can remove matches without building a Python list.
    count = 0
    for start in range(0, len(text), _CHUNK_CHARS):
        chunk = text[start : start + _CHUNK_CHARS]
        if chunk.isascii():
            count += len(chunk) - len(chunk.translate(_ASCII_DELETE))
        else:
            count += len([c for c in chunk if c in SPECIAL_CHARACTERS])
    return count


@OPERATORS.register_module("special_characters_filter")
class SpecialCharactersFilter(Filter):
    """Filter to keep samples with special-character ratio within a specific range.

    This operator filters out samples based on the ratio of special characters in the text.
    It keeps samples where the special-character ratio is within the specified minimum and
    maximum thresholds. The special-character ratio is computed as the number of special
    characters divided by the total number of characters in the text. If the
    'special_char_ratio' is already cached in the stats, it will be reused. Otherwise, it
    will be computed and stored in the 'special_char_ratio' field."""

    _batched_op = True

    def __init__(self, min_ratio: float = 0.0, max_ratio: float = 0.25, *args, **kwargs):
        """
        Initialization method.

        :param min_ratio: The min filter ratio in this op, samples will
            be filtered if their special-char ratio is below this
            parameter.
        :param max_ratio: The max filter ratio in this op, samples will
            be filtered if their special-char ratio exceeds this
            parameter.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_ratio = min_ratio
        self.max_ratio = max_ratio
        self._stat_source = (StatsKeys.special_char_ratio, self.text_key)

    def compute_stats_batched(self, samples):
        self._invalidate_stale_stat(samples)
        samples_list = samples[self.text_key]
        samples_stats = samples[Fields.stats]

        for idx, stat in enumerate(samples_stats):
            # check if it's computed already
            if StatsKeys.special_char_ratio in stat:
                continue
            cur_text = samples_list[idx]
            # get ratio of special characters
            samples_stats[idx][StatsKeys.special_char_ratio] = (
                _count_special_characters(cur_text) / len(cur_text) if len(cur_text) != 0 else 0.0
            )

        return samples

    def process_batched(self, samples):
        assert isinstance(samples[Fields.stats], list)
        return map(
            lambda stat: self.get_keep_boolean(stat[StatsKeys.special_char_ratio], self.min_ratio, self.max_ratio),
            samples[Fields.stats],
        )
