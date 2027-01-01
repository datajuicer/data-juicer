# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

from loguru import logger

from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Mapper

selectolax = LazyLoader("selectolax")

OP_NAME = "clean_html_mapper"

# Elements that start a new line in the formatted text.
_BLOCK_TAGS = frozenset(
    "address article aside blockquote caption dd details dialog div dl dt fieldset figcaption figure footer "
    "form h1 h2 h3 h4 h5 h6 header hgroup hr li listing main nav ol p plaintext pre section summary table "
    "tbody textarea tfoot thead tr ul xmp".split()
)
_PREFORMATTED_TAGS = frozenset({"listing", "plaintext", "pre", "textarea", "xmp"})
_BLOCK_END, _LIST_END, _CELL_END = object(), object(), object()


def _list_start(node):
    try:
        return int(node.attributes.get("start") or 1)
    except ValueError:
        return 1


def _formatted_text(root):
    """Return the text of ``root`` and keep its line structure.

    Block elements and ``<br>`` start a new line, list items start with
    ``* `` or their number, and table cells are separated by a space.
    Whitespace around block elements is dropped as source formatting. Other
    text is kept as it is, so preformatted code keeps its indentation and
    text without block elements is unchanged.
    """
    out = []
    # out[:keep] ends with preformatted text, which is never stripped
    keep = 0
    # a block boundary was passed, or a table cell ended, since the last text
    need_break = need_space = False
    # the list marker of an item that has no text yet
    prefix = ""
    # the next item number of each enclosing <ol>, or None for a <ul>
    lists = []

    def at_line_start():
        return not out or out[-1].endswith("\n")

    def strip_end(chars):
        while len(out) > keep:
            stripped = out[-1].rstrip(chars)
            if stripped:
                out[-1] = stripped
                return
            out.pop()

    def new_line():
        strip_end(" \t")
        if not at_line_start():
            out.append("\n")

    def write(text, pre):
        nonlocal keep, need_break, need_space, prefix
        if not pre:
            if need_break or prefix:
                text = text.lstrip()
            # whitespace around block elements is source formatting
            if (need_break or prefix or not out) and not text.strip():
                return
        if need_break or prefix:
            new_line()
            text = prefix + text
        elif need_space and not at_line_start() and not out[-1][-1:].isspace() and not text[:1].isspace():
            text = " " + text
        need_break = need_space = False
        prefix = ""
        out.append(text)
        if pre:
            keep = len(out)

    stack = [(child, False) for child in reversed(list(root.iter(include_text=True)))]
    while stack:
        node, pre = stack.pop()
        if node is _BLOCK_END or node is _LIST_END:
            # whitespace and <br> at the end of a block are not rendered
            strip_end(" \t\n\r\f")
            need_break = True
            if node is _LIST_END:
                lists.pop()
            continue
        if node is _CELL_END:
            need_space = True
            continue
        tag = node.tag
        if tag == "-text":
            text = node.text_content
            if text:
                write(text, pre)
            continue
        if tag == "br":
            if need_break:
                new_line()
            strip_end(" \t")
            out.append("\n")
            need_break = True
            continue
        if tag.startswith("-"):
            # comments and other non-element nodes
            continue
        if tag in ("ol", "ul"):
            lists.append(_list_start(node) if tag == "ol" else None)
            stack.append((_LIST_END, pre))
        elif tag in _BLOCK_TAGS:
            stack.append((_BLOCK_END, pre))
        elif tag in ("td", "th"):
            stack.append((_CELL_END, pre))
        if tag in _BLOCK_TAGS:
            need_break = True
            if tag == "li":
                number = lists[-1] if lists else None
                prefix = "* " if number is None else f"{number}. "
                if number is not None:
                    lists[-1] += 1
        pre = pre or tag in _PREFORMATTED_TAGS
        stack.extend((child, pre) for child in reversed(list(node.iter(include_text=True))))
    return "".join(out)


@OPERATORS.register_module(OP_NAME)
class CleanHtmlMapper(Mapper):
    """Cleans HTML code from text samples, converting HTML to plain text.

    This operator processes text samples by removing HTML tags and converting HTML elements
    to a more readable format. Specifically, it replaces `<li>` and `<ol>` tags with newline
    and bullet points. The Selectolax HTML parser is used to extract the text content from
    the HTML. With `preserve_formatting` enabled, paragraphs, headings, list items, table
    rows, code blocks and `<br>` are put on separate lines instead of being joined, while
    the text itself, such as the indentation of `<pre>` code, is kept. This operation is
    performed in a batched manner, making it efficient for large datasets."""

    _batched_op = True

    def __init__(self, preserve_formatting: bool = False, *args, **kwargs):
        """
        Initialization method.

        :param preserve_formatting: If True, keep the line structure of the
            page: block elements (such as paragraphs, headings, code blocks,
            list items and table rows) and `<br>` start a new line, list
            items start with `* ` or their number, and table cells are
            separated by a space. Whitespace between block elements is
            dropped; other text, including the content of `<pre>`, is kept
            as it is. If False (default), the text of adjacent elements is
            joined without a separator.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.preserve_formatting = preserve_formatting

    def process_batched(self, samples):
        def _clean_html(raw_html):
            if not isinstance(raw_html, str):
                logger.warning("Invalid input text! Expected a string.")
                return raw_html
            if not self.preserve_formatting:
                raw_html = raw_html.replace("<li>", "\n*")
                raw_html = raw_html.replace("</li>", "")
                raw_html = raw_html.replace("<ol>", "\n*")
                raw_html = raw_html.replace("</ol>", "")
            parser = selectolax.lexbor.LexborHTMLParser(raw_html)
            # the content of these tags is code, not text of the page
            parser.strip_tags(["script", "style"])
            if not self.preserve_formatting:
                return parser.text()
            return "" if parser.body is None else _formatted_text(parser.body)

        samples[self.text_key] = [_clean_html(text) for text in samples[self.text_key]]
        return samples
