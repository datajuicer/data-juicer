# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

import regex as re

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("remove_bibliography_mapper")
class RemoveBibliographyMapper(Mapper):
    """Removes bibliography sections at the end of LaTeX documents.

    This operator identifies and removes bibliography sections in LaTeX documents. It uses a
    regular expression to match common bibliography commands such as \\appendix,
    \\begin{references}, \\begin{thebibliography}, and \\bibliography. The matched sections are
    removed from the text. The operator processes samples in batch mode for efficiency."""

    _batched_op = True

    def __init__(self, *args, **kwargs):
        """
        Initialization method.

        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        # \appendix, \appendices (IEEEtran) or \appendixpage (the appendix package), each as a
        # whole command: \appendixname and other longer commands must not remove the rest of the text
        self.pattern = r"(\\(?:appendix|appendices|appendixpage)(?![a-zA-Z])|"
        self.pattern += r"\\begin\{references\}|"
        self.pattern += r"\\begin\{REFERENCES\}|"
        self.pattern += r"\\begin\{thebibliography\}|"
        self.pattern += r"\\bibliography\{.*\}"
        self.pattern += r").*$"
        self.bibliography_pattern = re.compile(self.pattern, re.DOTALL)
        self.comment_pattern = re.compile(r"(?<!\\)(?:\\\\)*%")

    def _remove_bibliography(self, text):
        pos = 0
        while match := self.bibliography_pattern.search(text, pos):
            start = match.start()
            line_start = max(pos, text.rfind("\n", pos, start) + 1, text.rfind("\r", pos, start) + 1)
            # A percent after an even number of backslashes starts a TeX comment.
            if not self.comment_pattern.search(text, line_start, start):
                # An even run of backslashes represents only TeX line breaks.
                slash_start = start
                while slash_start > line_start and text[slash_start - 1] == "\\":
                    slash_start -= 1
                if (start - slash_start + 1) % 2 == 1:
                    return text[:start]
                pos = start + 1
                continue
            newline = re.search(r"[\r\n]", text, pos=start)
            if newline is None:
                break
            pos = newline.end()
        return text

    def process_batched(self, samples):
        samples[self.text_key] = [self._remove_bibliography(text) for text in samples[self.text_key]]
        return samples
