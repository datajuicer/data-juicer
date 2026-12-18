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

    @staticmethod
    def _would_merge(before, after):
        # Identifier characters on both sides would fuse into one token
        # once the comment between them is gone, and so would a pair of
        # identical + or - signs turning into ++ or --.
        word = "_$"
        if (before.isalnum() or before in word) and (after.isalnum() or after in word):
            return True
        return before == after and before in "+-"

    @staticmethod
    def _string_end(sample, start):
        # If a string or char literal starts at start, return the index
        # just past its end, otherwise None. Double-quoted and backtick
        # literals are recognised as-is; single quotes only in char
        # literal form, so apostrophes in prose do not start a literal.
        quote = sample[start]
        if sample.startswith(quote * 3, start) and quote in "\"'":
            end = sample.find(quote * 3, start + 3)
            return len(sample) if end == -1 else end + 3
        if quote == "'":
            match = re.match(r"'(?:\\.|[^'\\\n])'", sample[start:])
            return start + match.end() if match else None
        i = start + 1
        while i < len(sample):
            char = sample[i]
            if char == "\\":
                i += 2
                continue
            if char == quote:
                return i + 1
            if char == "\n" and quote == '"':
                return i
            i += 1
        return len(sample)

    def _process_single_sample(self, sample):
        # Strip every block comment that contains "copyright", not just
        # the first one: a sample built from several files can carry a
        # header per file, and a non-copyright block in front of one
        # must not shield it. Other block comments stay exactly as they
        # are, and so does anything inside a string literal. Removing a
        # block must not join the tokens around it either, so a space
        # takes its place when both neighbours would merge into one
        # token, as in int/* copyright */x.
        parts = []
        found_block = False
        i = 0
        while i < len(sample):
            if sample.startswith("/*", i):
                end = sample.find("*/", i + 2)
                if end == -1:
                    break
                found_block = True
                block = sample[i : end + 2]
                if self.cpat.search(block):
                    before = parts[-1][-1] if parts and parts[-1] else ""
                    after = sample[end + 2] if end + 2 < len(sample) else ""
                    if before and after and self._would_merge(before, after):
                        parts.append(" ")
                else:
                    parts.append(block)
                i = end + 2
            elif sample[i] in "\"'`":
                end = self._string_end(sample, i)
                if end is None:
                    parts.append(sample[i])
                    i += 1
                else:
                    parts.append(sample[i:end])
                    i = end
            else:
                parts.append(sample[i])
                i += 1
        if found_block:
            parts.append(sample[i:])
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
