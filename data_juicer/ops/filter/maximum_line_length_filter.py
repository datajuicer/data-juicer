import sys

from data_juicer.utils.constant import Fields, InterVars, StatsKeys

from ..base_op import OPERATORS, Filter
from ..op_fusion import INTER_LINES

OP_NAME = "maximum_line_length_filter"

_LINE_CHUNK_SIZE = 256 * 1024
_ASCII_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e"
_LINE_BREAKS = _ASCII_LINE_BREAKS + "\x85\u2028\u2029"


def _maximum_line_length(text: str) -> int:
    if type(text) is not str or len(text) <= _LINE_CHUNK_SIZE:
        return max(map(len, text.splitlines()), default=0)

    if text.isascii() and not any(separator in text for separator in _ASCII_LINE_BREAKS):
        return len(text)

    longest = 0
    continued_length = 0
    for start in range(0, len(text), _LINE_CHUNK_SIZE):
        chunk = text[start : start + _LINE_CHUNK_SIZE]
        lines = chunk.splitlines()
        first_length = continued_length + len(lines[0])
        longest = max(longest, first_length, max(map(len, lines)))

        # Only the final line can continue into the next chunk. Splitting a
        # CRLF across chunks can add an empty line, which cannot raise the max.
        if chunk[-1] in _LINE_BREAKS:
            continued_length = 0
        elif len(lines) == 1:
            continued_length = first_length
        else:
            continued_length = len(lines[-1])

    return longest


@OPERATORS.register_module(OP_NAME)
@INTER_LINES.register_module(OP_NAME)
class MaximumLineLengthFilter(Filter):
    """Filter to keep samples with a maximum line length within a specified range.

    This operator filters out samples based on the length of their longest line. It retains
    samples where the maximum line length is within the specified `min_len` and `max_len`
    range. The maximum line length is computed by splitting the text into lines and
    measuring the length of each line. If the context is provided, it uses precomputed lines
    stored under the key 'lines' in the context. The maximum line length is cached in the
    'max_line_length' field of the stats."""

    _batched_op = True

    def __init__(self, min_len: int = 10, max_len: int = sys.maxsize, *args, **kwargs):
        """
        Initialization method.

        :param min_len: The min filter length in this op, samples will
            be filtered if their maximum line length is below this
            parameter.
        :param max_len: The max filter length in this op, samples will
            be filtered if their maximum line length exceeds this
            parameter.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_len = min_len
        self.max_len = max_len

    def compute_stats_batched(self, samples, context=False):
        samples_list = samples[self.text_key]
        samples_stats = samples[Fields.stats]
        context_key = f"{InterVars.lines}-{self.text_key}"

        for idx, stat in enumerate(samples_stats):
            # check if it's computed already
            if StatsKeys.max_line_length in stat:
                continue

            if not context:
                stat[StatsKeys.max_line_length] = _maximum_line_length(samples_list[idx])
                continue

            row_context = samples[Fields.context][idx]
            if context_key not in row_context:
                row_context[context_key] = samples_list[idx].splitlines()
            stat[StatsKeys.max_line_length] = max(map(len, row_context[context_key]), default=0)

        return samples

    def process_batched(self, samples):
        assert isinstance(samples[Fields.stats], list)
        return map(
            lambda stat: self.get_keep_boolean(stat[StatsKeys.max_line_length], self.min_len, self.max_len),
            samples[Fields.stats],
        )
