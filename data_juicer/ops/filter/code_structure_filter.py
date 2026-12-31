import ast
from typing import Optional, Tuple

from data_juicer.utils.constant import Fields, StatsKeys

from ..base_op import OPERATORS, Filter

OP_NAME = "code_structure_filter"

SUPPORTED_LANGUAGES = ("python",)

_LINE_CHUNK_SIZE = 256 * 1024
_LINE_BREAKS = "\n\r\v\f\x1c\x1d\x1e\x85\u2028\u2029"

_STATS_KEYS = (
    StatsKeys.code_parse_ok,
    StatsKeys.code_comment_ratio,
    StatsKeys.code_avg_function_length,
    StatsKeys.code_docstring_ratio,
)


def _line_chunk_end(text: str, start: int) -> int:
    # Extend to a complete line. Search disjoint windows for long lines.
    for offset in range(start + _LINE_CHUNK_SIZE - 1, len(text), _LINE_CHUNK_SIZE):
        for sep in _LINE_BREAKS:
            pos = text.find(sep, offset, offset + _LINE_CHUNK_SIZE)
            if pos >= 0:
                if sep == "\r" and text.startswith("\n", pos + 1):
                    return pos + 2
                return pos + 1
    return len(text)


def _comment_ratio(text: str) -> float:
    """Count complete lines in chunks and release them before parsing the AST."""
    total_lines = comment_lines = start = 0
    while start < len(text):
        end = _line_chunk_end(text, start) if start + _LINE_CHUNK_SIZE < len(text) else len(text)
        lines = text[start:end].splitlines()
        total_lines += len(lines)
        comment_lines += sum(1 for line in lines if line.lstrip().startswith("#"))
        start = end
    return comment_lines / total_lines if total_lines else 0.0


def _compute_code_stats(text: str) -> Tuple[bool, float, float, float]:
    """Compute the structural statistics of one code sample.

    :param text: the code text.
    :return: a tuple of (parse_ok, comment_ratio, avg_function_length,
        docstring_ratio). On a parse failure, the comment ratio is still
        available and both function statistics are 0.0.
    """
    comment_ratio = _comment_ratio(text.removeprefix("\ufeff"))

    try:
        # The bytes parser checks that a coding declaration agrees with the signature.
        tree = ast.parse(text.encode("utf-8") if text.startswith("\ufeff") else text)
    except (SyntaxError, ValueError, TypeError):
        return False, comment_ratio, 0.0, 0.0

    functions = [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not functions:
        # A module without functions has nothing to document, so the docstring
        # ratio is vacuously satisfied and the average function length is 0.
        return True, comment_ratio, 0.0, 1.0

    lengths = [max(0, (node.end_lineno or node.lineno) - node.lineno + 1) for node in functions]
    avg_function_length = sum(lengths) / len(lengths)
    documented = sum(1 for node in functions if ast.get_docstring(node, clean=False))
    docstring_ratio = documented / len(functions)
    return True, comment_ratio, avg_function_length, docstring_ratio


@OPERATORS.register_module(OP_NAME)
class CodeStructureFilter(Filter):
    """Filter code samples by deterministic structural statistics.

    A leading UTF-8 signature is ignored when counting comments. Python checks
    any source encoding declaration against the signature during parsing.
    The operator preserves the original text and writes four statistics to
    ``Fields.stats``:

    - ``code_parse_ok``: whether the sample parses as Python;
    - ``code_comment_ratio``: the share of lines whose stripped form starts
      with ``#`` (blank lines count in the denominator);
    - ``code_avg_function_length``: the average length in lines of all
      ``def``/``async def`` bodies, counted from the ``def`` line to the last
      line of the body; 0 when there are no functions;
    - ``code_docstring_ratio``: the share of functions that carry a docstring;
      1.0 when there are no functions.

    The filter keeps a sample when the parse requirement is met and every
    configured bound holds: the comment ratio is at least
    ``min_comment_ratio``, the docstring ratio is at least
    ``min_docstring_ratio``, and the average function length is at most
    ``max_avg_function_length`` (when set).

    Only Python is supported in v1. Any other ``language`` value raises a
    ``ValueError`` instead of silently passing samples through, so users do
    not mistake an unchecked sample for a checked one.
    """

    def __init__(
        self,
        min_comment_ratio: float = 0.0,
        max_avg_function_length: Optional[int] = None,
        min_docstring_ratio: float = 0.0,
        require_parse: bool = True,
        language: str = "python",
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param min_comment_ratio: the minimum share of comment lines a sample
            must contain to be kept, in [0, 1]. Default: 0.0.
        :param max_avg_function_length: the maximum average function length
            in lines, or None to disable the check. Default: None.
        :param min_docstring_ratio: the minimum share of functions that must
            carry a docstring, in [0, 1]. Default: 0.0.
        :param require_parse: whether samples that do not parse as Python are
            dropped. When False, unparsable samples are kept unchanged.
            Default: True.
        :param language: the language of the code samples. v1 supports only
            ``"python"``; any other value raises a ``ValueError``.
            Default: "python".
        :param args: extra args.
        :param kwargs: extra args.
        """
        super().__init__(*args, **kwargs)
        normalized_language = language.lower() if isinstance(language, str) else language
        if normalized_language not in SUPPORTED_LANGUAGES:
            raise ValueError(
                f"Unsupported language {language!r} for {OP_NAME}; "
                f"supported values: {', '.join(SUPPORTED_LANGUAGES)}"
            )
        if not 0.0 <= min_comment_ratio <= 1.0:
            raise ValueError(f"min_comment_ratio must be in [0, 1], got {min_comment_ratio!r}")
        if not 0.0 <= min_docstring_ratio <= 1.0:
            raise ValueError(f"min_docstring_ratio must be in [0, 1], got {min_docstring_ratio!r}")
        if max_avg_function_length is not None and max_avg_function_length < 0:
            raise ValueError(
                f"max_avg_function_length must be non-negative or None, " f"got {max_avg_function_length!r}"
            )
        self.language = normalized_language
        self.min_comment_ratio = float(min_comment_ratio)
        self.max_avg_function_length = max_avg_function_length
        self.min_docstring_ratio = float(min_docstring_ratio)
        self.require_parse = require_parse

    def compute_stats_single(self, sample, context=False):
        stats = sample.get(Fields.stats)
        if not isinstance(stats, dict):
            stats = {}
            sample[Fields.stats] = stats
        # A sample can arrive with a partially cached stats dict (for example
        # code_parse_ok from an earlier op); recompute unless all four values
        # are present and non-null, otherwise process_single would read missing
        # or None-filled keys (Arrow fills absent fields with None).
        if all(stats.get(key) is not None for key in _STATS_KEYS):
            return sample

        text = sample.get(self.text_key, "")
        if not isinstance(text, str):
            text = ""
        parse_ok, comment_ratio, avg_function_length, docstring_ratio = _compute_code_stats(text)
        stats[StatsKeys.code_parse_ok] = parse_ok
        stats[StatsKeys.code_comment_ratio] = comment_ratio
        stats[StatsKeys.code_avg_function_length] = avg_function_length
        stats[StatsKeys.code_docstring_ratio] = docstring_ratio
        return sample

    def process_single(self, sample) -> bool:
        stats = sample.get(Fields.stats)
        if not isinstance(stats, dict):
            stats = {}
        if self.require_parse and not stats.get(StatsKeys.code_parse_ok, False):
            return False
        if not stats.get(StatsKeys.code_parse_ok, False):
            # Without a parse the structural stats are not meaningful; keep the
            # sample because the user explicitly disabled the parse requirement.
            return True
        if not self.get_keep_boolean(stats.get(StatsKeys.code_comment_ratio, 0.0), min_val=self.min_comment_ratio):
            return False
        if self.max_avg_function_length is not None and not self.get_keep_boolean(
            stats.get(StatsKeys.code_avg_function_length, 0.0), max_val=self.max_avg_function_length
        ):
            return False
        if not self.get_keep_boolean(stats.get(StatsKeys.code_docstring_ratio, 0.0), min_val=self.min_docstring_ratio):
            return False
        return True
