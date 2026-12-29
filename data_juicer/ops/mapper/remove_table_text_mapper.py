import regex as re
from pydantic import Field
from typing_extensions import Annotated

from ..base_op import OPERATORS, Mapper

# An opening or closing line of a Markdown (CommonMark) fenced code block.
_FENCE_LINE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)")


def _fenced_code_spans(text):
    """Return the ``(start, end)`` spans of the fenced code blocks in text.

    A span covers the opening and closing fence lines. A block that is not
    closed runs to the end of the text, as in CommonMark.
    """
    spans = []
    fence = start = None
    pos = 0
    for line in text.split("\n"):
        end = min(pos + len(line) + 1, len(text))
        match = _FENCE_LINE.match(line)
        if fence is None:
            # the info string of a backtick fence cannot contain backticks
            if match and not (match.group(1)[0] == "`" and "`" in match.group(2)):
                fence, start = match.group(1), pos
        elif match and match.group(1)[0] == fence[0] and len(match.group(1)) >= len(fence):
            if not match.group(2).strip():
                spans.append((start, end))
                fence = None
        pos = end
    if fence is not None:
        spans.append((start, len(text)))
    return spans


@OPERATORS.register_module("remove_table_text_mapper")
class RemoveTableTextMapper(Mapper):
    """Mapper to remove table texts from text samples.

    This operator uses regular expressions to identify and remove tables from the text. It
    targets tables with a specified range of columns, defined by the minimum and maximum
    number of columns. The operator iterates over each sample, applying the regex pattern to
    remove tables that match the column criteria. Lines in Markdown fenced code blocks,
    which open with three or more backticks or tildes, are code rather than tables and are
    kept. The processed text, with tables removed, is then stored back in the sample. This
    operation is batched for efficiency."""

    _batched_op = True

    def __init__(
        self,
        min_col: Annotated[int, Field(ge=2, le=20)] = 2,
        max_col: Annotated[int, Field(ge=2, le=20)] = 20,
        remove_boundary_tables: bool = False,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param min_col: The min number of columns of table to remove.
        :param max_col: The max number of columns of table to remove.
        :param remove_boundary_tables: Whether to also remove tables at the
            very start or end of the text. Off by default, because prose
            lines with the same word count at the text boundary look the
            same as a table and would be removed too.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.min_col = min_col
        self.max_col = max_col
        self.remove_boundary_tables = remove_boundary_tables
        if remove_boundary_tables:
            self.pattern = r"(?:^|(?<=\n))((\S+?)([ |\t](\S+?)){%d}(?:\n+|$)){2,}"
        else:
            self.pattern = r"(?<=\n)((\S+?)([ |\t](\S+?)){%d}\n+){2,}"
        # The compiled regexes only depend on the configured column range,
        # so precompile them once instead of recompiling per sample in the
        # hot path.
        self._compiled_patterns = [re.compile(self.pattern % i) for i in range(self.min_col - 1, self.max_col)]

    def _remove_tables(self, text):
        for pattern in self._compiled_patterns:
            text = pattern.sub("", text)
        return text

    def process_batched(self, samples):
        for idx, text in enumerate(samples[self.text_key]):
            spans = _fenced_code_spans(text) if "```" in text or "~~~" in text else []
            if not spans:
                samples[self.text_key][idx] = self._remove_tables(text)
                continue
            # Remove tables only outside the code blocks. A part after a code
            # block starts on a new line, so it is cleaned behind a "\n" to
            # keep its first line from counting as the start of the text.
            pieces = []
            pos = 0
            for start, end in spans + [(len(text), len(text))]:
                if pos:
                    pieces.append(self._remove_tables("\n" + text[pos:start])[1:])
                else:
                    pieces.append(self._remove_tables(text[:start]))
                pieces.append(text[start:end])
                pos = end
            samples[self.text_key][idx] = "".join(pieces)

        return samples
