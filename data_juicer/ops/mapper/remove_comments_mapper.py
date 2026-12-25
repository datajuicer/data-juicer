# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

from typing import List, Union

import regex as re

from ..base_op import OPERATORS, Mapper

# Spans whose '%' signs are text, not comments: verbatim-like environments,
# inline verbatim and URL arguments. TeX skips the spaces after a command
# name, so `\begin {verbatim}` and `\url {...}` are accepted, while the
# environments only end at the exact `\end{...}` that they look for.
_VERBATIM_START = re.compile(
    r"\\(?:begin[ \t]*\{(?:verbatim|Verbatim|BVerbatim|LVerbatim|lstlisting|minted)"
    r"|verb|lstinline|mintinline|url|nolinkurl|path|href)"
)
# a braced argument on one line with balanced braces, nested up to three
# levels deep; the repeats never need to give anything back, so they are
# possessive and an unclosed argument fails in linear time
_ARG = r"\{[^{}\n]*+\}"
for _ in range(2):
    _ARG = r"\{(?:[^{}\n]++|" + _ARG + r")*+\}"
_VERBATIM_SPAN = re.compile(
    r"\\(?:"
    # verbatim also prints the rest of its \begin line
    r"begin[ \t]*\{(?P<env>verbatim\*?)\}(?s:(?:(?!\\begin[ \t]*\{(?P=env)\}).)*?)\\end\{(?P=env)\}"
    # these read their options on the \begin line and drop the rest of it,
    # so a comment there is a TeX comment; only the lines below are code
    r"|begin[ \t]*\{(?P<opt_env>Verbatim\*?|BVerbatim\*?|LVerbatim\*?|lstlisting|minted)\}[^\n]*\n"
    r"(?P<body>(?s:(?:(?!\\begin[ \t]*\{(?P=opt_env)\}).)*?))\\end\{(?P=opt_env)\}"
    r"|verb\*?(?P<vd>[^a-zA-Z*\s\\])[^\n]*?(?P=vd)"
    r"|lstinline[ \t]*(?:\[[^\]\n]*\])?(?:" + _ARG + r"|(?P<ld>[^a-zA-Z\s\\\[{])[^\n]*?(?P=ld))"
    r"|mintinline[ \t]*(?:\[[^\]\n]*\])?\{[^{}\n]*\}(?:" + _ARG + r"|(?P<md>[^a-zA-Z\s\\{])[^\n]*?(?P=md))"
    r"|(?:url|nolinkurl|path)[ \t]*(?:" + _ARG + r"|(?P<ud>[^a-zA-Z\s\\{])[^\n]*?(?P=ud))"
    r"|href[ \t]*" + _ARG + r")"
)
# a '%' after an even number of backslashes starts a comment
_COMMENT_START = re.compile(r"(?<=(?:^|[^\\])(?:\\\\){0,32})%", flags=re.MULTILINE)
# Unicode noncharacters, used as placeholders for the protected spans.
_PLACEHOLDERS = tuple(chr(code) for code in range(0xFDD0, 0xFDF0))


def _find_verbatim_spans(text):
    """Return the (start, end) of every span whose '%' signs are text.

    The text is read from left to right like LaTeX does: a span inside a
    comment or after an escaping backslash is not a span, and a '%' inside
    a span does not start a comment.
    """
    spans, pos, last_end = [], 0, 0
    while (start_match := _VERBATIM_START.search(text, pos)) is not None:
        start = start_match.start()
        match = _VERBATIM_SPAN.match(text, start)
        escape = start
        while escape and text[escape - 1] == "\\":
            escape -= 1
        if match is None or (start - escape) % 2:
            pos = start + 1
            continue
        comment = _COMMENT_START.search(text, max(text.rfind("\n", 0, start) + 1, last_end), start)
        if comment is not None:
            # the rest of this line is a comment
            pos = text.find("\n", comment.end())
            if pos == -1:
                break
            continue
        spans.append(match.span("body") if match.group("body") is not None else match.span())
        pos = last_end = match.end()
    return spans


def _protect_verbatim(text):
    """Replace every span whose '%' signs are text with a placeholder.

    :return: (text with placeholders, placeholder, spans), or (text, None,
        []) if the text has no such span or no unused placeholder.
    """
    spans = _find_verbatim_spans(text)
    placeholder = next((char for char in _PLACEHOLDERS if char not in text), None) if spans else None
    if placeholder is None:
        return text, None, []
    parts, end = [], 0
    for start, stop in spans:
        parts.append(text[end:start])
        end = stop
    parts.append(text[end:])
    return placeholder.join(parts), placeholder, [text[start:stop] for start, stop in spans]


@OPERATORS.register_module("remove_comments_mapper")
class RemoveCommentsMapper(Mapper):
    """Removes comments from documents, currently supporting only 'tex' format.

    This operator removes inline and multiline comments from text samples. It supports both
    inline and multiline comment removal, controlled by the `inline` and `multiline`
    parameters. Currently, it is designed to work with 'tex' documents. The operator
    processes each sample in the batch and applies regular expressions to remove comments.
    The processed text is then updated in the original samples.

    - Inline comments are removed without consuming the preceding text or line break.
    - Multiline comments are removed using the pattern `^%.*\n?`.
    - A '%' that LaTeX reads as text is kept: inside verbatim-like environments
      (`verbatim`, `Verbatim`, `lstlisting`, `minted`, ...), inline verbatim
      (`\\verb`, `\\lstinline`, `\\mintinline`) and URL arguments (`\\url`,
      `\\nolinkurl`, `\\path` and the first argument of `\\href`). A comment on the
      `\\begin` line of an environment that reads options there (all but
      `verbatim`) is still removed, and `alltt` is ordinary LaTeX, where '%'
      starts a comment.

    Important notes:
    - Only 'tex' document type is supported at present.
    - The operator processes the text in place and updates the original samples."""

    _batched_op = True

    def __init__(
        self, doc_type: Union[str, List[str]] = "tex", inline: bool = True, multiline: bool = True, *args, **kwargs
    ):
        """
        Initialization method.

        :param doc_type: Type of document to remove comments.
        :param inline: Whether to remove inline comments.
        :param multiline: Whether to remove multiline comments.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.doc_type = doc_type
        self.inline = inline
        self.multiline = multiline

    def process_batched(self, samples):
        if not self.inline and not self.multiline:
            return samples

        # TODO: remove different comments by sample type

        for idx, text in enumerate(samples[self.text_key]):
            # Both comment patterns require a literal '%', so a text without
            # one cannot lose anything and both scans can be skipped.
            if "%" not in text:
                continue
            # A placeholder has no '%', backslash or line break, so the
            # patterns below see the same comments as in the original text.
            text, placeholder, protected = _protect_verbatim(text)
            if self.inline:
                # remove all in comments within a line; a '%' after an even
                # number of backslashes (e.g. the line break '\\') is a comment; the
                # repeat is capped so long backslash runs stay linear
                text = re.sub(
                    pattern=r"(?<=(?:^|[^\\\r\n])(?:\\\\){0,32})(?<!^)%.+$", repl=r"", string=text, flags=re.MULTILINE
                )

            if self.multiline:
                text = re.sub(pattern=r"(?m)^%.*\n?", repl=r"", string=text, flags=re.MULTILINE)

            if placeholder is not None:
                # no protected span starts inside a comment, so removing a
                # comment never removes a placeholder
                parts = text.split(placeholder)
                text = "".join(part + span for part, span in zip(parts, protected)) + parts[-1]

            samples[self.text_key][idx] = text

        return samples
