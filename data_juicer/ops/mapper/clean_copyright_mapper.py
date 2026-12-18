# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

import regex as re

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("clean_copyright_mapper")
class CleanCopyrightMapper(Mapper):
    """Cleans copyright comments at the beginning of text samples.

    This operator removes copyright comments from the start of text samples. It identifies
    and strips multiline comments that contain the word "copyright" using a regular
    expression. It also greedily removes lines starting with comment markers like `//`, `#`,
    or `--` at the beginning of the text, as these are often part of copyright headers. The
    operator processes each sample individually but can handle batches for efficiency."""

    _batched_op = True

    def __init__(self, *args, **kwargs):
        """
        Initialization method.

        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.pat = re.compile("/\\*[^*]*\\*+(?:[^/*][^*]*\\*+)*/")
        self.cpat = re.compile("copyright", re.IGNORECASE)

    def _process_single_sample(self, sample):
        matches = list(self.pat.finditer(sample))
        if matches:
            # Strip every block comment that contains "copyright", not
            # just the first one: a sample built from several files can
            # carry a header per file, and a non-copyright block in
            # front of one must not shield it. Other block comments
            # stay exactly as they are.
            parts = []
            start = 0
            for match in matches:
                if self.cpat.search(match.group()):
                    parts.append(sample[start : match.start()])
                    start = match.end()
            parts.append(sample[start:])
            return "".join(parts)

        # Skip leading empty or comment lines without splitting the file body.
        start = 0
        while start < len(sample):
            if sample[start] == "\n":
                start += 1
            elif sample.startswith(("//", "#", "--"), start):
                newline = sample.find("\n", start)
                if newline == -1:
                    return ""
                start = newline + 1
            else:
                break
        return sample[start:]

    def process_batched(self, samples):
        samples[self.text_key] = [self._process_single_sample(text) for text in samples[self.text_key]]
        return samples
