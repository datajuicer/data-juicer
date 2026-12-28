import bs4
from datasets import List, Value

from data_juicer.utils.constant import Fields, MetaKeys

from ..base_op import OPERATORS, TAGGING_OPS, Mapper

OP_NAME = "extract_tables_from_html_mapper"


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
class ExtractTablesFromHtmlMapper(Mapper):
    """Extracts tables from HTML content and stores them in a specified field.

    This operator processes HTML content to extract tables. It can either retain or remove
    HTML tags based on the `retain_html_tags` parameter. If `retain_html_tags` is False, it
    can also include or exclude table headers based on the `include_header` parameter. The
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
            # rows of a table nested in a cell belong to that inner table, which
            # find_all("table") already returns on its own
            for row in (tr for tr in table.find_all("tr") if tr.find_parent("table") is table):
                cells = row.find_all(["td", "th"], recursive=False)
                # rows in <thead> are header rows; elsewhere a header row has
                # <th> cells and no <td> with text (an empty corner cell is
                # allowed), and a <th> next to <td> values is a row header in a
                # body row
                is_header_row = row.parent.name == "thead" or (
                    any(cell.name == "th" for cell in cells)
                    and not any(cell.name == "td" and cell.get_text(strip=True) for cell in cells)
                )

                # skip rows based on the include_header flag
                if not self.include_header and is_header_row:
                    continue

                # extract text content from cells
                row_data = [cell.get_text(strip=True) for cell in cells]
                if row_data:
                    extracted_rows.append(row_data)

            if extracted_rows:
                extracted_tables.append(extracted_rows)

        sample[Fields.meta][self.tables_field_name] = extracted_tables
        return sample
