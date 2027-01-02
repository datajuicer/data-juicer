# Some code here has been modified from:
# https://github.com/togethercomputer/RedPajama-Data/tree/rp_v1/
# --------------------------------------------------------

import re

from loguru import logger

from data_juicer.utils.lazy_loader import LazyLoader

from ..base_op import OPERATORS, Mapper

selectolax = LazyLoader("selectolax")

OP_NAME = "clean_html_mapper"

# <li> and <ol> tags in any letter case and with any attributes, but not
# other tags that start with the same letters, such as <link>. Stopping at the
# next "<" or ">" keeps the search linear on broken markup
LIST_START_TAG = re.compile(r"""<(?:li|ol)(?:[\s/](?:[^<>"']|"[^<>"]*"|'[^<>']*')*)?>""", re.IGNORECASE)
LIST_END_TAG = re.compile(r"</(?:li|ol)\s*>", re.IGNORECASE)


@OPERATORS.register_module(OP_NAME)
class CleanHtmlMapper(Mapper):
    """Cleans HTML code from text samples, converting HTML to plain text.

    This operator processes text samples by removing HTML tags and converting HTML elements
    to a more readable format. Specifically, it replaces `<li>` and `<ol>` tags with newline
    and bullet points. The Selectolax HTML parser is used to extract the text content from
    the HTML. This operation is performed in a batched manner, making it efficient for large
    datasets."""

    _batched_op = True

    def __init__(self, *args, **kwargs):
        """
        Initialization method.

        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)

    def process_batched(self, samples):
        def _clean_html(raw_html):
            if not isinstance(raw_html, str):
                logger.warning("Invalid input text! Expected a string.")
                return raw_html
            raw_html = LIST_START_TAG.sub("\n*", raw_html)
            raw_html = LIST_END_TAG.sub("", raw_html)
            parser = selectolax.lexbor.LexborHTMLParser(raw_html)
            # the content of these tags is code, not text of the page
            parser.strip_tags(["script", "style"])
            return parser.text()

        samples[self.text_key] = [_clean_html(text) for text in samples[self.text_key]]
        return samples
