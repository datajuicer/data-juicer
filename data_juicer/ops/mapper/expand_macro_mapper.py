# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/blob/rp_v1/data_prep/arxiv/arxiv_cleaner.py
# --------------------------------------------------------

import regex as re

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("expand_macro_mapper")
class ExpandMacroMapper(Mapper):
    """Expands macro definitions in the document body of LaTeX samples.

    This operator processes LaTeX documents to expand user-defined macros in the text. It
    supports \\newcommand and \\def macros without arguments. The macro value is the
    balanced braced group of the definition, so definitions that end with a CRLF line
    break, spaces or a comment, share a line or span several lines are found too.
    Comments, \\iffalse blocks, verbatim or comment environments, escaped characters
    such as \\% or \\{ and definitions inside a braced group, such as a \\def in the
    value of another macro, define nothing, and the comments in a macro value are not
    inserted into the text. Macros are identified and expanded in the text, ensuring
    they are not part of longer alphanumeric words. The operator currently does not
    support macros with arguments. The processed text is updated in the samples."""

    _batched_op = True

    # pattern for the start of a \newcommand or \def macro without arguments
    # up to the '{' that opens its value, where macro_name is only allowed to
    # contain letters and numbers:
    # \newcommand{\macro_name}{, \newcommand*{\macro_name}{ or \def\macro_name{
    _head_pattern = r"\\\bnewcommand\b\*?\{(?P<newcommand>\\[a-zA-Z0-9]+?)\}\{|\\def\s*(?P<def>\\[a-zA-Z0-9]+?)\s*\{"
    _head_reg = re.compile(_head_pattern)

    # regex for the tokens that decide which definitions count and where
    # their values end, from left to right:
    # - the start of a definition
    # - a verbatim, lstlisting, minted or comment environment, or a line that
    #   starts with \iffalse up to the next \fi; their text is skipped. Neither
    #   reaches into the next one of the same kind.
    # - a control symbol such as \\, \{, \} or \%, so an escaped backslash,
    #   brace or percent sign neither starts a definition or comment nor opens
    #   or closes a group
    # - a comment, which runs to the end of its line
    # - a brace
    _token_reg = re.compile(
        _head_pattern + r"|\\begin\{(?P<env>verbatim\*?|lstlisting|minted|comment)\}"
        r"(?:(?!\\begin\{(?P=env)\}).)*?\\end\{(?P=env)\}"
        r"|^[ \t]*\\iffalse\b(?:(?!^[ \t]*\\iffalse\b).)*?\\fi\b"
        r"|\\[^a-zA-Z]|%[^\r\n]*|[{}]",
        flags=re.DOTALL | re.MULTILINE,
    )

    # regex for a control symbol, kept as it is, or a comment in a macro
    # value. TeX drops a comment together with the line break that ends it
    # and the spaces that start the next line.
    _value_comment_reg = re.compile(r"(\\[^a-zA-Z])|%[^\r\n]*(?:(?:\r\n|\r|\n)[ \t]*)?")

    # regex for splitting a text into the spans that macro expansion can
    # change: a span starts at a backslash and covers all directly following
    # letters, numbers and backslashes. A macro match never reaches out of
    # its span, so every span is expanded on its own.
    _macro_span_reg = re.compile(r"(\\[a-zA-Z0-9\\]*)")

    # regex for splitting a text around its control words. A control word
    # covers the whole alphanumeric run, so a macro that equals a control
    # word is never a part of a longer alphanumeric word; macros at the end
    # of the text or directly followed by another macro are found too.
    _control_word_reg = re.compile(r"(\\[a-zA-Z0-9]+)")

    # regex for the empty match at the start of a text. An escaped macro
    # value is a re.sub template; a substitution of this match in an empty
    # text gives the text that the macro inserts.
    _text_start_reg = re.compile("^")

    def __init__(self, *args, **kwargs):
        """
        Initialization method.

        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)

    def _build_non_arg_macros_dict(self, file_content):
        """
        Extract all user-defined LaTeX macros without arguments.

        :param file_content: text of the LaTeX document
        :return: a dict from each macro name to its value, both escaped for
            re.sub, and the (start, end) spans of the definitions that are
            kept as written
        """
        # A macro value is a balanced braced group, so the definition may end
        # with a line break of any style, spaces or a comment, be followed by
        # other code on the same line or span several lines. A definition
        # inside a group that is closed again, such as a \def in the value of
        # another macro, is local to that group and defines nothing here.
        last_head = -1
        for last_head_match in self._head_reg.finditer(file_content):
            last_head = last_head_match.start()
        if last_head == -1:
            return {}, []
        open_braces, group_ends, definitions = [], {}, []
        for token in self._token_reg.finditer(file_content):
            # once all groups around and in the definitions are closed,
            # the rest of the text changes nothing
            if token.start() > last_head and not open_braces:
                break
            if token.lastgroup in ("newcommand", "def"):
                parent = open_braces[-1] if open_braces else None
                definitions.append((token, parent))
                open_braces.append(token.end() - 1)
            elif token.group() == "{":
                open_braces.append(token.start())
            elif token.group() == "}" and open_braces:
                group_ends[open_braces.pop()] = token.start()

        # \newcommand macros come first and \def macros overwrite them, as
        # before
        macros = {"newcommand": {}, "def": {}}
        kept = []
        for token, parent in definitions:
            end = group_ends.get(token.end() - 1)
            if end is None or parent in group_ends:
                continue
            value = self._value_comment_reg.sub(r"\1", file_content[token.end() : end])
            # convert the macro name and value to a raw string that can be
            # used in re.sub
            macro_name = token.group(token.lastgroup).encode("unicode-escape").decode("utf-8")
            macros[token.lastgroup][macro_name] = value.encode("unicode-escape").decode("utf-8")
            # A definition on a single line that ends the line was already
            # found before and is rewritten together with the rest of the
            # text as before. Other definitions are kept as written.
            definition = file_content[token.start() : end + 1]
            if "\n" in definition or "\r" in definition or file_content[end + 1 : end + 2] not in ("", "\n", "\r"):
                kept.append((token.start(), end + 1))
        return {**macros["newcommand"], **macros["def"]}, kept

    def _expand_non_arg_macros(self, text, macros, positions):
        """
        Inline-expand the macros in the text one after another in
        definition order.

        :param text: text to expand
        :param macros: list of (control word, replacement text) in
            definition order
        :param positions: position in `macros` of each control word
        :return: expanded text
        """
        next_pos = 0
        while True:
            # the control words are the odd items of the split result
            parts = self._control_word_reg.split(text)
            # only the macros that occur in the text need a substitution;
            # macros before `next_pos` had their turn already
            pending = [positions[word] for word in parts[1::2] if positions.get(word, -1) >= next_pos]
            if not pending:
                return text
            pos = min(pending)
            control_word, replacement = macros[pos]
            parts[1::2] = [replacement if word == control_word else word for word in parts[1::2]]
            text = "".join(parts)
            next_pos = pos + 1

    def process_batched(self, samples):
        for idx, text in enumerate(samples[self.text_key]):
            non_arg_macros, kept = self._build_non_arg_macros_dict(text)

            # TODO: macros that take arguments are not supported yet
            arg_macros = {}

            # inline-expand all non-arg macros
            if non_arg_macros:
                # the escaped macro name only adds a second leading backslash
                # to the control word; the escaped value is a re.sub
                # template, so let re.sub make the text that it inserts
                macros = [
                    (macro_name[1:], self._text_start_reg.sub(repl=macro_value, string="", count=1))
                    for macro_name, macro_value in non_arg_macros.items()
                ]
                positions = {control_word: pos for pos, (control_word, _) in enumerate(macros)}
                # expand each distinct span once and reuse the result, but
                # keep the definitions that are kept as written
                bounds = [0] + [pos for span in kept for pos in span] + [len(text)]
                pieces = [text[start:end] for start, end in zip(bounds, bounds[1:])]
                parts = [self._macro_span_reg.split(piece) for piece in pieces[::2]]
                spans = {span for piece_parts in parts for span in piece_parts[1::2]}
                expanded = {span: self._expand_non_arg_macros(span, macros, positions) for span in spans}
                for piece_parts in parts:
                    piece_parts[1::2] = map(expanded.__getitem__, piece_parts[1::2])
                pieces[::2] = ["".join(piece_parts) for piece_parts in parts]
                text = "".join(pieces)

            # inline-expand all macros that use args
            # TODO: inline-expand macros with args
            for macro_name, macro_value in arg_macros.items():
                pass

            samples[self.text_key][idx] = text

        return samples
