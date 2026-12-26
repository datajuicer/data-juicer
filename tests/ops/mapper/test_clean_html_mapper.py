import math
import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.clean_html_mapper import CleanHtmlMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class CleanHtmlMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self.op = CleanHtmlMapper()

    def _run_helper(self, samples):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(self.op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_complete_html_text(self):

        samples = [
            {
                'text':
                '<header><nav><ul>'
                '<tile>测试</title>'
                '<li><a href="#">Home</a></li>'
                '<li><a href="#">About</a></li>'
                '<li><a href="#">Services</a></li>'
                '<li><a href="#">Contact</a></li></ul></nav></header>'
                '<main><h1>Welcome to My Website</h1>'
                '<p>Lorem ipsum dolor sit amet, consectetur adipiscing elit.'
                '<button>Learn More</button></main>'
                '<footer><p>&copy; '
                '2021 My Website. All Rights Reserved.</p></footer>',
                'target':
                '测试\n*Home\n*About\n*Services\n*Contact'
                'Welcome to My WebsiteLorem ipsum dolor sit amet, '
                'consectetur adipiscing elit.'
                'Learn More© 2021 My Website. All Rights Reserved.'
            },
        ]
        self._run_helper(samples)

    def test_html_en_text(self):

        samples = [
            {
                'text': '<p>This is a test</p>',
                'target': 'This is a test'
            },
            {
                'text':
                '<a href=\'https://www.example.com/file.html?;name=Test\''
                ' rel=\'noopener noreferrer\' target=\'_blank\'>Test</a>',
                'target': 'Test'
            },
            {
                'text':
                '<p>This is a test</p>'
                '<div class=\"article-content\"><div><p>This is a test</p>'
                '<p>This is a test</p>'
                '<p><span>Test</span>：This is a test</p>'
                '<p><span>Test</span>：This is a test</p></div></div>'
                '<p></p><div></div>',
                'target':
                'This is a test'
                'This is a test'
                'This is a test'
                'Test：This is a test'
                'Test：This is a test'
            },
        ]

        self._run_helper(samples)

    def test_html_zh_text(self):

        samples = [
            {
                'text': '<p>这是个测试</p>',
                'target': '这是个测试'
            },
            {
                'text':
                '<a href=\'https://www.example.com/file.html?;name=Test\''
                ' rel=\'noopener noreferrer\' target=\'_blank\'>测试</a>',
                'target': '测试'
            },
            {
                'text':
                '<p>这是1个测试。</p>'
                '<div class=\"article-content\"><div><p>这是2个测试。</p>'
                '<p>这是3个测试。</p>'
                '<p><span>测试</span>：这是4个测试。</p>'
                '<p><span>测试</span>：这是5个测试。</p></div></div>'
                '<p></p><div></div>',
                'target':
                '这是1个测试。'
                '这是2个测试。'
                '这是3个测试。'
                '测试：这是4个测试。'
                '测试：这是5个测试。'
            },
        ]
        self._run_helper(samples)

    def test_no_html_text(self):

        samples = [
            {
                'text': 'This is a test',
                'target': 'This is a test'
            },
            {
                'text': '这是个测试',
                'target': '这是个测试'
            },
            {
                'text': '12345678',
                'target': '12345678'
            },
        ]
        self._run_helper(samples)

    def test_non_string_text(self):
        # Non-string inputs (e.g. None, nan, int) should be left untouched
        # so that the user's original data is not silently modified.
        for invalid_text in [None, 12345]:
            with self.subTest(invalid_text=invalid_text):
                result = self.op.process_batched({'text': [invalid_text]})
                self.assertEqual(result['text'], [invalid_text])
        # nan needs a dedicated check since nan != nan.
        result = self.op.process_batched({'text': [float('nan')]})
        self.assertTrue(math.isnan(result['text'][0]))

    def test_fake_html_text(self):

        samples = [
            {
                'text': 'This is a test</p>',
                'target': 'This is a test'
            },
            {
                'text': '<p>这是个测试',
                'target': '这是个测试'
            },
            {
                'text': '<kkkeabcd>hello</kkkeabcd>',
                'target': 'hello'
            },
            {
                'text': '<a1bcd>这是个测试</a1bcd>',
                'target': '这是个测试'
            },
            {
                'text': '<测试>这是个测试</测试>',
                'target': '<测试>这是个测试'
            },
            {
                'text':
                'abc="https://www.example.com/file.html?name=Test\" 测试',
                'target':
                'abc="https://www.example.com/file.html?name=Test" 测试'
            },
            {
                'text':
                'href="https://www.example.com/file.html;name=Test">测试',
                'target':
                'href="https://www.example.com/file.html;name=Test">测试'
            },
            {
                'text':
                '<abc="https://www.example.com/file.html?name=Test">测试',
                'target': '测试'
            },
        ]
        self._run_helper(samples)

    def test_whitespace_text(self):

        samples = [
            {
                'text': '    ',
                'target': ''
            },
            {
                'text': '',
                'target': ''
            },
            {
                'text': '    This is a test',
                'target': 'This is a test'
            },
            {
                'text': '    This is a test  ',
                'target': 'This is a test  '
            },
        ]
        self._run_helper(samples)

    def test_script_and_style_text(self):

        samples = [
            {
                'text':
                '<html><head>'
                '<style>body { color: red; }</style>'
                '<script>var a = "<p>1</p>";</script></head>'
                '<body><p>This is a test</p>'
                '<script type="text/javascript">track();</script></body></html>',
                'target': 'This is a test'
            },
            {
                'text': '<style>p { margin: 0; }</style>这是个测试',
                'target': '这是个测试'
            },
            {
                'text': '<script>track();</script>',
                'target': ''
            },
            {
                'text': '<p>Use &lt;script&gt; tags</p>',
                'target': 'Use <script> tags'
            },
        ]
        self._run_helper(samples)

    def test_only_list_text(self):

        samples = [
            {
                'text': '<li>Apple</li>',
                'target': '*Apple'
            },
            {
                'text': '<li>苹果</li>',
                'target': '*苹果'
            },
            {
                'text': '<ol>Apple</ol>',
                'target': '*Apple'
            },
            {
                'text': '<ol>苹果</ol>',
                'target': '*苹果'
            },
        ]

        self._run_helper(samples)


    def _clean(self, texts, **kwargs):
        return CleanHtmlMapper(**kwargs).process_batched({'text': list(texts)})['text']

    def test_preserve_formatting_separates_blocks_and_keeps_code(self):
        html = (
            '<html><head><title>Guide</title></head><body>\n'
            '  <h1>Install</h1>\n'
            '  <p>Run the following\n  command:</p><pre><code class="language-bash">pip install data-juicer\n'
            '</code></pre><p>Then <b>import</b> it:</p>'
            '<pre><code><span class="k">import</span> data_juicer\n\n\n'
            '<span class="k">def</span> <span class="nf">main</span>():\n'
            '    <span class="k">return</span> 1\n</code></pre>\n'
            '  <p>Done.</p>\n'
            '</body></html>')
        self.assertEqual(self._clean([html], preserve_formatting=True), [
            'Install\n'
            'Run the following\n  command:\n'
            'pip install data-juicer\n'
            'Then import it:\n'
            'import data_juicer\n\n\n'
            'def main():\n'
            '    return 1\n'
            'Done.'
        ])
        # the default output joins the code with the surrounding sentences
        self.assertIn('command:pip install data-juicer\nThen import it:import data_juicer',
                      self._clean([html])[0])

    def test_preserve_formatting_lists_tables_and_line_breaks(self):
        samples = [
            ('<ul>\n  <li>\n    Home\n  </li>\n  <li>About <a href="#">us</a></li>\n</ul>',
             '* Home\n* About us'),
            ('<ol start="3"><li>First</li><li>Second<ul><li>Nested</li></ul></li></ol><p>After</p>',
             '3. First\n4. Second\n* Nested\nAfter'),
            ('<li>Apple</li>', '* Apple'),
            ('<table><tr><th>Key</th><th>Value</th></tr><tr><td>a</td><td>1</td></tr></table>',
             'Key Value\na 1'),
            ('<p>Line<br>break<br></p><br><p>x<sup>2</sup> &amp; H<sub>2</sub>O</p>',
             'Line\nbreak\n\nx2 & H2O'),
            ('<div>Title</div><div><p>Para <!-- note -->one</p><script>var a = 1;</script></div>',
             'Title\nPara one'),
        ]
        inputs, targets = zip(*samples)
        self.assertEqual(self._clean(inputs, preserve_formatting=True), list(targets))

    def test_preserve_formatting_keeps_text_without_blocks(self):
        texts = [
            '',
            '    ',
            'This is a test  ',
            '这是个测试',
            '<a href="#">Test</a> and <b>bold</b>',
            '# Title\n\nSome <b>bold</b> text.\n\n```python\ndef f():\n    return 1\n```\n',
            'Use &lt;script&gt; tags',
        ]
        self.assertEqual(self._clean(texts, preserve_formatting=True), self._clean(texts))
        self.assertEqual(self._clean([None, 12345], preserve_formatting=True), [None, 12345])

    def test_preserve_formatting_in_dataset_is_idempotent(self):
        op = CleanHtmlMapper(preserve_formatting=True)
        dataset = Dataset.from_list([
            {'text': '<h2>A</h2><p>b</p><pre>  c\n    d</pre>'},
            {'text': '<frameset><frame></frameset>'},
            {'text': 'plain\n  text'},
        ])
        once = dataset.map(op.process, batch_size=2)
        self.assertEqual(once['text'], ['A\nb\n  c\n    d', '', 'plain\n  text'])
        twice = once.map(op.process, batch_size=2)
        self.assertEqual(twice['text'], once['text'])

if __name__ == '__main__':
    unittest.main()
