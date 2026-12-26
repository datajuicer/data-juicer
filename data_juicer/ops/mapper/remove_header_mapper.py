# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

from bisect import bisect_right

import regex as re

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("remove_header_mapper")
class RemoveHeaderMapper(Mapper):
    """Removes headers at the beginning of documents in LaTeX samples.

    This operator identifies and removes headers such as chapter, part, section, subsection,
    subsubsection, paragraph, and subparagraph. It uses a regular expression to match these
    headers. If a sample does not contain any headers and `drop_no_head` is set to True, the
    sample text will be removed. Otherwise, the sample remains unchanged. The operator
    processes samples in batches for efficiency."""

    _batched_op = True

    def __init__(self, drop_no_head: bool = True, *args, **kwargs):
        """
        Initialization method.

        :param drop_no_head: whether to drop sample texts without
            headers.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        # LaTeX skips spaces and a single line break before the star, the
        # optional argument and the title, so `\section {Intro}` and
        # `\section*\n{Intro}` are headers too.
        ws = r"[ \t]*(?:(?:\r\n|\r|\n)[ \t]*)?"
        names = ("chapter", "part", "section", "subsection", "subsubsection", "paragraph", "subparagraph")
        headers = "|".join(rf"\\\b{name}\b(?:{ws}\*)?{ws}(?:\[(.*?)\]{ws})?\{{(.*?)\}}" for name in names)
        # `^(.*?)(...)` anchors the match to the start, so the engine has to
        # retry from every offset and cannot use its literal-prefix fast
        # search. Searching the headers on their own and slicing the text
        # gives the same result with a cheaper scan.
        # Keep the plain-string attribute that existed before this change;
        # subclass code and callers may read it.
        self.pattern = headers
        self.header_pattern = re.compile(headers, re.DOTALL)
        # The headers without spaces were found before this change and are
        # kept as they are, so no text loses more than before. A header with
        # spaces is only taken if it is a real header, see `_is_header`.
        self.unspaced_header_pattern = re.compile(
            "|".join(rf"\\\b{name}\b\*?(?:\[.*?\])?\{{.*?\}}" for name in names), re.DOTALL
        )
        # a percent sign after an even number of backslashes starts a comment
        self.comment_pattern = re.compile(r"(?<!\\)(?:\\\\)*%")
        # a header that is (re)defined instead of used, e.g.
        # `\renewcommand \section {...}`
        self.definition_pattern = re.compile(
            r"\\(?:(?:re|provide)?newcommand|DeclareRobustCommand|[gex]?def|let)\*?[ \t]*$"
        )
        # a macro parameter, which only occurs in a definition
        self.parameter_pattern = re.compile(r"(?<!\\)#")
        # environments whose content is not LaTeX code
        self.verbatim_pattern = re.compile(
            r"\\begin\{(?P<env>verbatim\*?|Verbatim\*?|lstlisting|minted|comment)\}"
            r"(?:(?!\\begin\{(?P=env)\}).)*?\\end\{(?P=env)\}",
            re.DOTALL,
        )

        self.drop_no_head = drop_no_head

    def _is_header(self, text, match, line_start, verbatim_spans):
        """
        Check whether a header match with spaces is a real header.

        :param text: text of the sample
        :param match: match of `header_pattern`
        :param line_start: start of the line where the match starts
        :param verbatim_spans: sorted spans of the verbatim environments of
            the text
        :return: False if the command is escaped, e.g. `\\\\part {...}`, where
            `\\\\` is a line break, commented out, defined instead of used,
            part of a macro definition or inside a verbatim environment
        """
        start = match.start()
        backslashes = start
        while backslashes and text[backslashes - 1] == "\\":
            backslashes -= 1
        if (start - backslashes) % 2:
            return False
        if self.comment_pattern.search(text, line_start, start):
            return False
        if self.definition_pattern.search(text[max(line_start, start - 40) : start]):
            return False
        if self.parameter_pattern.search(match.group()):
            return False
        last = bisect_right(verbatim_spans, (start,)) - 1
        return last < 0 or verbatim_spans[last][1] <= start

    def process_batched(self, samples):
        for idx, text in enumerate(samples[self.text_key]):
            # Every alternative starts with a literal backslash, so text without
            # one cannot contain a header. This is a C-level scan and skips the
            # regex entirely on plain text.
            if "\\" not in text:
                if self.drop_no_head:
                    samples[self.text_key][idx] = ""
                continue
            match = self.header_pattern.search(text)
            verbatim_spans, line_start = None, 0
            while match is not None and not self.unspaced_header_pattern.match(text, match.start()):
                if verbatim_spans is None:
                    verbatim_spans = [span.span() for span in self.verbatim_pattern.finditer(text)]
                # the matches only move forward, so the line of the previous
                # one bounds the search for the start of this line
                start = match.start()
                line_start = (
                    max(text.rfind("\n", line_start, start), text.rfind("\r", line_start, start), line_start - 1) + 1
                )
                if self._is_header(text, match, line_start, verbatim_spans):
                    break
                match = self.header_pattern.search(text, start + 1)
            if match is None:
                if self.drop_no_head:
                    samples[self.text_key][idx] = ""
                continue
            samples[self.text_key][idx] = text[match.start() :]

        return samples
