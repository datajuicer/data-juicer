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
        r = self.pat.search(sample)
        if r and self.cpat.search(r.group()):
            # the block comment contains "copyright", cut it
            return sample[: r.start()] + sample[r.end() :]

        # Skip leading empty or comment lines without splitting the file body.
        start = 0
        while start < len(sample):
            if sample[start] == "\n":
                start += 1
            elif sample.startswith(("//", "#", "--"), start):
                newline = sample.find("\n", start)
                start = len(sample) if newline == -1 else newline + 1
            else:
                break

        # With another block comment in the text, only cut the leading lines
        # if they are a copyright header.
        if r and not self.cpat.search(sample, 0, start):
            return sample
        return sample[start:]

    def process_batched(self, samples):
        samples[self.text_key] = [self._process_single_sample(text) for text in samples[self.text_key]]
        return samples
