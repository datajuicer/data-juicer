import re

import bs4
from datasets import List, Value

from data_juicer.utils.constant import Fields, MetaKeys

from ..base_op import OPERATORS, TAGGING_OPS, Mapper

OP_NAME = "extract_tables_from_html_mapper"

# Elements that start a new line in the rendered text of a cell.
_BLOCK_TAGS = frozenset(
    "address article aside blockquote caption dd details dialog div dl dt fieldset figcaption figure footer "
    "form h1 h2 h3 h4 h5 h6 header hgroup hr li main nav ol p pre section summary table tbody tfoot thead tr "
    "ul".split()
)
_PREFORMATTED_TAGS = frozenset({"listing", "plaintext", "pre", "textarea", "xmp"})
# The text of comments, scripts, styles and templates is not part of a cell.
_TEXT_TYPES = (bs4.NavigableString, bs4.CData)
_LINE_BREAK, _CELL_GAP = object(), object()
_HTML_WHITESPACE = re.compile(r"[ \t\n\r\f]+")
_SPAN_VALUE = re.compile(r"\s*\+?([0-9]+)")
# Upper bounds that the HTML table model applies to colspan and rowspan.
_MAX_COLSPAN, _MAX_ROWSPAN = 1000, 65534


def _cell_text(cell):
    """Return the text of a cell as it is rendered.

    Whitespace between inline elements is kept as one space, ``<br>`` and
    block elements start a new line, and the indentation of preformatted
    text is kept.
    """
    lines, parts = [], []
    verbatim = False

    def end_line():
        nonlocal verbatim
        line = "".join(parts)
        line = line.rstrip() if verbatim else _HTML_WHITESPACE.sub(" ", line).strip()
        if line:
            lines.append(line)
        parts.clear()
        verbatim = False

    stack = [(child, False) for child in reversed(cell.contents)]
    while stack:
        node, pre = stack.pop()
        if node is _LINE_BREAK:
            end_line()
        elif node is _CELL_GAP:
            parts.append(" ")
        elif isinstance(node, bs4.NavigableString):
            if type(node) not in _TEXT_TYPES:
                continue
            if not pre:
                parts.append(str(node))
                continue
            first, *rest = str(node).replace("\r\n", "\n").split("\n")
            parts.append(first)
            verbatim = True
            for line in rest:
                end_line()
                parts.append(line)
                verbatim = True
        elif node.name == "br":
            end_line()
        else:
            if node.name in _BLOCK_TAGS:
                end_line()
                stack.append((_LINE_BREAK, pre))
            elif node.name in ("td", "th"):
                # cells of a nested table
                stack.append((_CELL_GAP, pre))
            pre = pre or node.name in _PREFORMATTED_TAGS
            stack.extend((child, pre) for child in reversed(node.contents))
    end_line()
    return "\n".join(lines)


def _span(cell, name, limit):
    match = _SPAN_VALUE.match(cell.get(name) or "")
    if match is None:
        return 1
    digits = match.group(1).lstrip("0")
    if len(digits) > len(str(limit)):
        return limit
    value = int(digits or "0")
    # rowspan="0" spans the rest of the row group
    if value == 0:
        return limit if name == "rowspan" else 1
    return min(value, limit)


def _grid_row(cells, pending):
    """Place the cells of a row on the table grid.

    A value that spans several rows or columns is repeated in each of them, so
    that every value stays in the column of its header. ``pending`` maps a
    column to a ``(text, rows_left)`` pair spanning down from earlier rows.
    Return the row and the pairs that span down into the next row.
    """
    row, below = [], {}

    def take_pending(until):
        while len(row) < until or len(row) in pending:
            text, rows_left = pending.pop(len(row), ("", 1))
            if rows_left > 1:
                below[len(row)] = (text, rows_left - 1)
            row.append(text)

    for cell in cells:
        take_pending(len(row))
        text = _cell_text(cell)
        rowspan = _span(cell, "rowspan", _MAX_ROWSPAN)
        for _ in range(_span(cell, "colspan", _MAX_COLSPAN)):
            # a cell overlapping a cell from an earlier row hides it
            pending.pop(len(row), None)
            if rowspan > 1:
                below[len(row)] = (text, rowspan - 1)
            row.append(text)
    if pending:
        take_pending(max(pending) + 1)
    return row, below


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
class ExtractTablesFromHtmlMapper(Mapper):
    """Extracts tables from HTML content and stores them in a specified field.

    This operator processes HTML content to extract tables. It can either retain or remove
    HTML tags based on the `retain_html_tags` parameter. If `retain_html_tags` is False, it
    can also include or exclude table headers based on the `include_header` parameter.
    Without HTML tags, each table is a list of rows of cell texts. A cell spanning several
    rows or columns (`rowspan`, `colspan`) is repeated in each of them, so that the values
    of a column stay under its header. Inline elements keep the spaces around them, and
    `<br>` and block elements such as `<p>` start a new line in the cell text. The
    extracted tables are stored in the `tables_field_name` field within the sample's
    metadata. If no tables are found, an empty list is stored. If the tables have already
    been extracted, the operator will not reprocess the sample."""

    def __init__(
        self,
        tables_field_name: str = MetaKeys.html_tables,
        retain_html_tags: bool = False,
        include_header: bool = True,
        *args,
        **kwargs,
    ):
        """
        Initialization method.
        :param tables_field_name: Field name to store the extracted tables.
        :param retain_html_tags: If True, retains HTML tags in the tables;
                                 otherwise, removes them.
        :param include_header: If True, includes the table header;
                                otherwise, excludes it.
                This parameter is effective
                            only when `retain_html_tags` is False
                and applies solely to the extracted table content.
        """
        super().__init__(*args, **kwargs)
        self._init_parameters = self.remove_extra_parameters(locals())
        self.tables_field_name = tables_field_name
        self.retain_html_tags = retain_html_tags
        self.include_header = include_header

    def _get_output_features(self, input_features):
        meta = input_features.get(Fields.meta)
        if meta is None or meta == Value("null"):
            meta = {}
        if not isinstance(meta, dict):
            return {}
        # A table-free first batch only contains empty lists in either mode.
        cell = Value("string")
        tables = List(cell) if self.retain_html_tags else List(List(List(cell)))
        # Refine nulls from empty lists, but do not cast a cache produced in the other mode.
        cached = meta.get(self.tables_field_name)
        expected = tables
        while isinstance(cached, List) and isinstance(expected, List):
            cached, expected = cached.feature, expected.feature
        if cached is not None and cached != Value("null") and cached != expected:
            return {}
        return {Fields.meta: {**meta, self.tables_field_name: tables}}

    def process_single(self, sample):
        if sample.get(Fields.meta) is None:
            sample[Fields.meta] = {}
        # Arrow fills missing keys with null. An empty list is a cached result.
        if sample[Fields.meta].get(self.tables_field_name) is not None:
            return sample

        # parse the HTML content using BeautifulSoup
        soup = bs4.BeautifulSoup(sample[self.text_key], "html.parser")
        tables = soup.find_all("table")

        # if no tables are found, return an empty list
        if not tables:
            sample[Fields.meta][self.tables_field_name] = []
            return sample

        # if retaining HTML tags, store the raw table elements
        if self.retain_html_tags:
            sample[Fields.meta][self.tables_field_name] = [str(table) for table in tables]
            return sample

        # extract table data without HTML tags
        extracted_tables = []
        for table in tables:
            extracted_rows = []
            # cells spanning down from earlier rows, by column index
            pending = {}
            group = None
            # rows of a table nested in a cell belong to that inner table, which
            # find_all("table") already returns on its own
            for row in (tr for tr in table.find_all("tr") if tr.find_parent("table") is table):
                cells = row.find_all(["td", "th"], recursive=False)
                # a rowspan does not reach into the next thead, tbody or tfoot
                if row.parent is not group:
                    group, pending = row.parent, {}
                # rows in <thead> are header rows; elsewhere a header row has
                # <th> cells and no <td> with text (an empty corner cell is
                # allowed), and a <th> next to <td> values is a row header in a
                # body row
                is_header_row = row.parent.name == "thead" or (
                    any(cell.name == "th" for cell in cells)
                    and not any(cell.name == "td" and cell.get_text(strip=True) for cell in cells)
                )

                row_data, pending = _grid_row(cells, pending)

                # skip rows based on the include_header flag
                if not self.include_header and is_header_row:
                    continue

                if row_data:
                    extracted_rows.append(row_data)

            if extracted_rows:
                extracted_tables.append(extracted_rows)

        sample[Fields.meta][self.tables_field_name] = extracted_tables
        return sample
