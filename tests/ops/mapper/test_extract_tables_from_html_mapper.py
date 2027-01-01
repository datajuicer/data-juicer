import unittest

from data_juicer.ops.mapper.extract_tables_from_html_mapper import ExtractTablesFromHtmlMapper
from data_juicer.utils.constant import Fields, MetaKeys

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from loguru import logger


class ExtractTablesFromHtmlMapperTest(DataJuicerTestCaseBase):
    raw_html = """
    <!DOCTYPE html>
            <html lang="zh">
            <head>
                <meta charset="UTF-8">
                <meta name="viewport" content="width=device-width, initial-scale=1.0">
                <title>表格示例</title>
            </head>
            <body>
                <h1>表格示例</h1>
                <table border="1">
                    <thead>
                        <tr>
                            <th>姓名</th>
                            <th>年龄</th>
                            <th>城市</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr>
                            <td>张三</td>
                            <td>25</td>
                            <td>北京</td>
                        </tr>
                        <tr>
                            <td>李四</td>
                            <td>30</td>
                            <td>上海</td>
                        </tr>
                        <tr>
                            <td>王五</td>
                            <td>28</td>
                            <td>广州</td>
                        </tr>
                    </tbody>
                </table>
            </body>
            </html>
    """

    def _run_mapper(self, op, source_list):
        dataset = Dataset.from_list(source_list)
        dataset = op.run(dataset)
        sample = dataset[0]
        self.assertIn(MetaKeys.html_tables, sample[Fields.meta])
        self.assertNotEqual(len(sample[Fields.meta][MetaKeys.html_tables]), 0)
        logger.info(f"Tables: {sample[Fields.meta][MetaKeys.html_tables]}")

    def test_retain_html_tags(self):
        ds_list = [{
            'text': self.raw_html
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=True)
        self._run_mapper(op, ds_list)

    def test_extract_tables_include_header(self):
        ds_list = [{
            'text': self.raw_html
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        self._run_mapper(op, ds_list)

    def test_extract_tables_without_header(self):
        ds_list = [{
            'text': self.raw_html
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=False)
        self._run_mapper(op, ds_list)

    def test_without_header_keeps_rows_with_row_headers(self):
        html = ("<table>"
                "<tr><th>Country</th><th>Capital</th></tr>"
                "<tr><th>France</th><td>Paris</td></tr>"
                "<tr><th>Japan</th><td>Tokyo</td></tr>"
                "</table>")
        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=False)
        sample = op.process_single({'text': html, Fields.meta: {}})
        self.assertEqual(sample[Fields.meta][MetaKeys.html_tables],
                         [[['France', 'Paris'], ['Japan', 'Tokyo']]])

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        sample = op.process_single({'text': html, Fields.meta: {}})
        self.assertEqual(sample[Fields.meta][MetaKeys.html_tables],
                         [[['Country', 'Capital'], ['France', 'Paris'], ['Japan', 'Tokyo']]])

    def test_without_header_skips_header_row_with_empty_corner_cell(self):
        html = ("<table>"
                "<tr><td></td><th>2020</th><th>2021</th></tr>"
                "<tr><th>Sales</th><td>1</td><td>2</td></tr>"
                "</table>")
        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=False)
        sample = op.process_single({'text': html, Fields.meta: {}})
        self.assertEqual(sample[Fields.meta][MetaKeys.html_tables], [[['Sales', '1', '2']]])

    def test_without_header_skips_thead_rows_and_keeps_row_headers(self):
        html = ("<table>"
                "<thead><tr><td>Metric</td><th>2024</th></tr></thead>"
                "<tbody><tr><th>Revenue</th><td>10</td></tr></tbody>"
                "</table>")
        for include_header, expected in [(False, [[['Revenue', '10']]]),
                                         (True, [[['Metric', '2024'], ['Revenue', '10']]])]:
            op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=include_header)
            dataset = op.run(Dataset.from_list([{'text': html}]))
            self.assertEqual(dataset[0][Fields.meta][MetaKeys.html_tables], expected)

    def test_nested_table_rows_stay_in_their_own_table(self):
        html = ("<table>"
                "<tr><td>Region</td><td>Detail</td></tr>"
                "<tr><td>North</td><td><table>"
                "<tr><td>Q1</td><td>5</td></tr>"
                "<tr><td>Q2</td><td>7</td></tr>"
                "</table></td></tr>"
                "</table>")
        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        sample = op.process_single({'text': html, Fields.meta: {}})
        self.assertEqual(sample[Fields.meta][MetaKeys.html_tables], [
            [['Region', 'Detail'], ['North', 'Q1 5\nQ2 7']],
            [['Q1', '5'], ['Q2', '7']],
        ])

    def _tables(self, html, include_header=True):
        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=include_header)
        return op.process_single({'text': html, Fields.meta: {}})[Fields.meta][MetaKeys.html_tables]

    def test_spanned_cells_keep_values_under_their_headers(self):
        html = ("<table>"
                "<tr><th>Region</th><th>Q1</th><th>Q2</th></tr>"
                "<tr><td rowspan='2'>North</td><td>1</td><td>2</td></tr>"
                "<tr><td>3</td><td>4</td></tr>"
                "<tr><td colspan='2'>Total</td><td>10</td></tr>"
                "</table>")
        self.assertEqual(self._tables(html), [[
            ['Region', 'Q1', 'Q2'],
            ['North', '1', '2'],
            ['North', '3', '4'],
            ['Total', 'Total', '10'],
        ]])

    def test_two_level_header_with_spans(self):
        html = ("<table>"
                "<tr><th rowspan='2'>Name</th><th colspan='2'>Score</th></tr>"
                "<tr><th>Math</th><th>Art</th></tr>"
                "<tr><td>Ann</td><td>90</td><td>80</td></tr>"
                "</table>")
        self.assertEqual(self._tables(html), [[
            ['Name', 'Score', 'Score'],
            ['Name', 'Math', 'Art'],
            ['Ann', '90', '80'],
        ]])
        self.assertEqual(self._tables(html, include_header=False), [[['Ann', '90', '80']]])

    def test_rowspan_keeps_its_column_and_row_group(self):
        # a missing cell before a spanned column is left empty, and a span
        # does not continue past its row group
        html = ("<table>"
                "<thead><tr><th rowspan='3'>Key</th><th>Value</th></tr></thead>"
                "<tbody>"
                "<tr><td>a</td><td>b</td><td rowspan='0'>note</td></tr>"
                "<tr><td>c</td></tr>"
                "<tr><td>d</td><td>e</td></tr>"
                "</tbody>"
                "</table>")
        self.assertEqual(self._tables(html), [[
            ['Key', 'Value'],
            ['a', 'b', 'note'],
            ['c', '', 'note'],
            ['d', 'e', 'note'],
        ]])

    def test_invalid_and_oversized_spans(self):
        html = ("<table>"
                "<tr><td colspan='x'>A</td><td colspan=' 2px'>B</td><td rowspan='-1'>C</td></tr>"
                "<tr><td colspan='0'>D</td><td colspan='99999'>E</td></tr>"
                "</table>")
        rows = self._tables(html)[0]
        self.assertEqual(rows[0], ['A', 'B', 'B', 'C'])
        self.assertEqual(rows[1], ['D'] + ['E'] * 1000)
        long_span = "<table><tr><td colspan='" + '9' * 5000 + "'>x</td></tr></table>"
        self.assertEqual(self._tables(long_span), [[['x'] * 1000]])

    def test_cell_text_keeps_spaces_and_line_breaks(self):
        html = ("<table><tr>"
                "<td>Use <code>pip install</code> to <b>install</b></td>"
                "<td>H<sub>2</sub>O and x<sup>2</sup></td>"
                "<td>first<br>second<p>third</p></td>"
                "<td>&nbsp;</td>"
                "<td>10&nbsp;kg<!-- note --><script>var x = 1;</script></td>"
                "<td><pre>\ndef f():\n    return 1\n</pre></td>"
                "</tr></table>")
        self.assertEqual(self._tables(html), [[[
            'Use pip install to install',
            'H2O and x2',
            'first\nsecond\nthird',
            '',
            '10\xa0kg',
            'def f():\n    return 1',
        ]]])

    def test_resume_only_extracts_tables_for_missing_rows(self):
        html = "<table><tr><td>A</td></tr></table>"
        for raw in (True, False):
            with self.subTest(retain_html_tags=raw):
                cached = ["cached"] if raw else [[["cached"]]]
                expected = [html] if raw else [[["A"]]]
                rows = [
                    {"text": html, Fields.meta: {"tables": cached, "id": 1}},
                    {"text": html, Fields.meta: {"id": 2}},
                    {"text": html, Fields.meta: {"tables": [], "id": 3}},
                ]
                op = ExtractTablesFromHtmlMapper(tables_field_name="tables", retain_html_tags=raw, num_proc=1)
                results = op.run(Dataset.from_list(rows)).to_list()
                self.assertEqual([row[Fields.meta]["tables"] for row in results], [cached, expected, []])
                self.assertEqual([row[Fields.meta]["id"] for row in results], [1, 2, 3])

    def test_first_batch_without_tables_does_not_fix_the_cell_type_to_null(self):
        html = "<table><tr><td>A</td></tr></table>"
        dataset = Dataset.from_list(
            [{"text": "no table", Fields.meta: {"id": 1}}, {"text": html, Fields.meta: {"id": 2}}]
        )
        for raw in (True, False):
            with self.subTest(retain_html_tags=raw):
                op = ExtractTablesFromHtmlMapper(retain_html_tags=raw, batch_size=1, num_proc=1)
                results = op.run(dataset)
                self.assertEqual(results[0][Fields.meta][MetaKeys.html_tables], [])
                self.assertEqual(results[1][Fields.meta][MetaKeys.html_tables], [html] if raw else [[["A"]]])

    def test_does_not_recast_existing_tables_from_another_mode(self):
        for raw, cached in ((False, ["<table/>"]), (True, [[["A"]]]), (False, "source")):
            with self.subTest(cached=cached):
                rows = [{"text": "", Fields.meta: {"tables": cached}}]
                dataset = Dataset.from_list(rows)
                op = ExtractTablesFromHtmlMapper(tables_field_name="tables", retain_html_tags=raw, num_proc=1)
                self.assertEqual(op.run(dataset).to_list(), rows)
                batch = op(dataset.data.table)
                if not isinstance(batch, dict):
                    batch = batch.to_pydict()
                self.assertEqual(batch[Fields.meta][0], {"tables": cached})

    def test_all_null_metadata_and_cached_empty_lists(self):
        html = "<table><tr><td>x</td></tr></table>"
        op = ExtractTablesFromHtmlMapper(tables_field_name="tables", batch_size=1, num_proc=1)
        for meta in (None, {"tables": []}):
            with self.subTest(first=meta):
                rows = [{"text": "no tables", Fields.meta: meta}, {"text": html, Fields.meta: None}]
                out = op.run(Dataset.from_list(rows)).to_list()
                self.assertEqual([row[Fields.meta]["tables"] for row in out], [[], [[["x"]]]])

    def test_multiple_tables(self):
        ds_list = [{
            'text': self.raw_html + self.raw_html
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        self._run_mapper(op, ds_list)

    def test_large_html_content(self):
        large_html = "<html>" + "".join(
            f"<table><tr><td>Row {i}</td></tr></table>" for i in range(1000)
        ) + "</html>"

        ds_list = [{
            'text': large_html
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        self._run_mapper(op, ds_list)

    def test_no_tables(self):
        ds_list = [{
            'text': "<html><body>New testCase - No tables here!</body></html>"
        }]

        op = ExtractTablesFromHtmlMapper(retain_html_tags=False, include_header=True)
        dataset = Dataset.from_list(ds_list)
        dataset = op.run(dataset)
        sample = dataset[0]
        self.assertIn(MetaKeys.html_tables, sample[Fields.meta])
        self.assertEqual(len(sample[Fields.meta][MetaKeys.html_tables]), 0)
        logger.info(f"Tables: {sample[Fields.meta][MetaKeys.html_tables]}")


if __name__ == '__main__':
    unittest.main()
