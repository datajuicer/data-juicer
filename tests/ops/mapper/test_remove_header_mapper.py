import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.remove_header_mapper import RemoveHeaderMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RemoveHeaderMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.op = RemoveHeaderMapper()

    def _run_remove_header(self, samples):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(self.op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_case(self):

        samples = [{
            'text':
            "%%\n%% This is file `sample-sigconf.tex',\n%% The first command in your LaTeX source must be the \\documentclass command.\n\\documentclass[sigconf,review,anonymous]{acmart}\n%% NOTE that a single column version is required for \n%% submission and peer review. This can be done by changing\n\\input{math_commands.tex}\n%% end of the preamble, start of the body of the document source.\n\\begin{document}\n%% The \"title\" command has an optional parameter,\n\\title{Hierarchical Cross Contrastive Learning of Visual Representations}\n%%\n%% The \"author\" command and its associated commands are used to define\n%% the authors and their affiliations.\n\\author{Hesen Chen}\n\\affiliation{%\n  \\institution{Alibaba Group}\n  \\city{Beijing}\n  \\country{China}}\n\\email{hesen.chs@alibaba-inc.com}\n%% By default, the full list of authors will be used in the page\n\\begin{abstract}The rapid\n\\end{abstract}\n\\begin{CCSXML}\n\\ccsdesc[500]{Computing methodologies~Image representations}\n%% Keywords. The author(s) should pick words that accurately describe\n\\keywords{self-supervised,  ontrastive Learning, hierarchical projection, cross-level}\n%% page.\n\\begin{teaserfigure}\n\\end{teaserfigure}\n%% This command processes the author and affiliation and title\n\\maketitle\n\\section{Introduction}\n\\begin{itemize}\n\\end{itemize}\n\\section{Related Work}\n\\label{gen_inst} Self-supervised\n\\section{Method}\n\\label{method}In this section,\n\\subsection{Framework} kkk\n\\subsection{Cross Contrastive Loss}\nSince $\\sZ^n$ are extracted\n\\subsection{Implementation details}\n\\textbf{Image augmentations} We use\n\\textbf{Architecture} We use\n\\textbf{Optimization} We adapt \n\\section{Experiments}\n\\label{experiments}In this section\n\\subsection{Linear and Semi-Supervised Evaluations on ImageNet}\n\\textbf{Linear evaluation on ImageNet} We firs\n\\textbf{Semi-supervised learning on ImageNet} We simply\n\\subsection{Transfer to other datasets and tasks}\n\\textbf{Image classification with fixed features} We follow\n\\section{Ablations} We present\n\\subsection{Influence of hierarchical projection head and cross contrastive loss} get out\n\\subsection{Levels and depth of projector network}\n\\end{center}\n\\caption{\\label{figure3} \\textbf{Different way of cross-correlation on 3 level hierarchical projection head.} '=' denotes stop gradient.}\n\\end{figure}\n\\subsection{Analyze of} In this\n\\textbf{Similarity between} Using SimSiam\n\\textbf{Feature similarity} We extracted\n\\section{Conclusion}\nWe propose HCCL\n\\clearpage\n\\bibliographystyle{ACM-Reference-Format}\n\\bibliography{sample-base}\n\\end{document}\n\\endinput\n%%\n%% End of file `sample-sigconf.tex'.\n",  # noqa: E501
            'target':
            "\\section{Introduction}\n\\begin{itemize}\n\\end{itemize}\n\\section{Related Work}\n\\label{gen_inst} Self-supervised\n\\section{Method}\n\\label{method}In this section,\n\\subsection{Framework} kkk\n\\subsection{Cross Contrastive Loss}\nSince $\\sZ^n$ are extracted\n\\subsection{Implementation details}\n\\textbf{Image augmentations} We use\n\\textbf{Architecture} We use\n\\textbf{Optimization} We adapt \n\\section{Experiments}\n\\label{experiments}In this section\n\\subsection{Linear and Semi-Supervised Evaluations on ImageNet}\n\\textbf{Linear evaluation on ImageNet} We firs\n\\textbf{Semi-supervised learning on ImageNet} We simply\n\\subsection{Transfer to other datasets and tasks}\n\\textbf{Image classification with fixed features} We follow\n\\section{Ablations} We present\n\\subsection{Influence of hierarchical projection head and cross contrastive loss} get out\n\\subsection{Levels and depth of projector network}\n\\end{center}\n\\caption{\\label{figure3} \\textbf{Different way of cross-correlation on 3 level hierarchical projection head.} '=' denotes stop gradient.}\n\\end{figure}\n\\subsection{Analyze of} In this\n\\textbf{Similarity between} Using SimSiam\n\\textbf{Feature similarity} We extracted\n\\section{Conclusion}\nWe propose HCCL\n\\clearpage\n\\bibliographystyle{ACM-Reference-Format}\n\\bibliography{sample-base}\n\\end{document}\n\\endinput\n%%\n%% End of file `sample-sigconf.tex'.\n"  # noqa: E501
        }]

        self._run_remove_header(samples)

    def test_drop_no_head(self):
        samples = [{
            'text': 'Plain text without any LaTeX header.',
            'target': '',
        }, {
            'text': 'Preamble\n\\section{Intro}\nBody',
            'target': '\\section{Intro}\nBody',
        }]
        self._run_remove_header(samples)

    def test_each_heading_alone(self):
        headings = [
            'chapter', 'part', 'section', 'subsection', 'subsubsection',
            'paragraph', 'subparagraph'
        ]
        for heading in headings:
            with self.subTest(heading=heading):
                samples = [{
                    'text': f'Preamble\\{heading}{{Intro}}Body',
                    'target': f'\\{heading}{{Intro}}Body',
                }]
                self._run_remove_header(samples)

    def test_keep_no_head(self):
        self.op = RemoveHeaderMapper(drop_no_head=False)
        samples = [{
            'text': 'Plain text without any LaTeX header.',
            'target': 'Plain text without any LaTeX header.',
        }]
        self._run_remove_header(samples)

    def test_backslash_without_header_keeps_text(self):
        # The backslash check passes, but no alternative matches: the search
        # returns None and the text must survive when drop_no_head is False.
        self.op = RemoveHeaderMapper(drop_no_head=False)
        samples = [{
            'text': 'A \\alpha $x$ and \\beta{y} but no heading.',
            'target': 'A \\alpha $x$ and \\beta{y} but no heading.',
        }]
        self._run_remove_header(samples)

    def test_backslash_without_header_drops_text(self):
        # Same path with the default drop_no_head=True.
        samples = [{
            'text': 'A \\alpha $x$ and \\beta{y} but no heading.',
            'target': '',
        }]
        self._run_remove_header(samples)

    def test_spaced_header_keeps_introduction(self):
        # `\section {Introduction}` is a header in LaTeX; the introduction
        # must not be cut away up to the next unspaced header.
        samples = [{
            'text':
            '\\documentclass{article}\n\\begin{document}\n\\maketitle\n'
            '\\section {Introduction}\nLarge language models are trained on '
            'web text.\n\\section{Method}\nWe filter the corpus.\n'
            '\\end{document}\n',
            'target':
            '\\section {Introduction}\nLarge language models are trained on '
            'web text.\n\\section{Method}\nWe filter the corpus.\n'
            '\\end{document}\n',
        }]
        self._run_remove_header(samples)

    def test_header_with_spaces_or_line_break(self):
        # LaTeX skips spaces and one line break before the star, the optional
        # argument and the title. A document whose headers are all written
        # this way must not be dropped.
        cases = [
            '\\section* {Introduction}',
            '\\section*\n{Introduction}',
            '\\section\r\n{Introduction}',
            '\\section *\t{Introduction}',
            '\\subsection [Data] {Data collection}',
            '\\chapter\n  [Short]\n  {A long chapter title}',
            '\\paragraph {Setup.}',
        ]
        for header in cases:
            with self.subTest(header=header):
                samples = [{
                    'text': f'\\begin{{document}}\n\\maketitle\n{header}\nBody text.',
                    'target': f'{header}\nBody text.',
                }]
                self._run_remove_header(samples)

    def test_spaced_non_header_commands(self):
        # Commands that only start with a heading name, a heading command
        # used as an argument, and a heading separated from its title by a
        # blank line are still not headers.
        self.op = RemoveHeaderMapper(drop_no_head=False)
        texts = [
            '\\sectionmark {Intro}\nBody',
            '\\titleformat{\\section} {\\Large\\bfseries}\nBody',
            '\\partial {x}\nBody',
            '\\section\n\n{Intro}\nBody',
        ]
        samples = [{'text': text, 'target': text} for text in texts]
        self._run_remove_header(samples)

    def test_spaced_commands_that_are_no_headers(self):
        # A header with spaces is only taken if it is a real header; the
        # real header below it is found instead.
        body = '\\section{Introduction}\nReal body.\n'
        prefixes = [
            # `\\` is a line break followed by the word "part"
            'First line \\\\part {of the method} continues.\n',
            'First line \\\\section {A} continues.\n',
            # commented out
            '% \\section {Draft Intro}\n',
            '50\\% done % \\section {Draft Intro}\n',
            # defined instead of used, or part of a macro definition
            '\\renewcommand \\section {\\@startsection{section}{1}{0pt}{1ex}{1ex}{\\bf}}\n',
            '\\newcommand{\\mypar}[1]{\\paragraph {#1}}\n',
            # inside a verbatim environment
            '\\begin{verbatim}\n\\section {Example}\n\\end{verbatim}\n',
        ]
        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                samples = [{'text': f'\\begin{{document}}\n{prefix}{body}', 'target': body}]
                self._run_remove_header(samples)

    def test_spaced_headers_next_to_escapes_and_comments(self):
        cases = [
            # `\\` ends the previous line, so the header after it is real
            ('Text \\\\\\section {Intro}\nBody', '\\section {Intro}\nBody'),
            # an escaped percent sign starts no comment
            ('50\\% \\section {Intro}\nBody', '\\section {Intro}\nBody'),
            # an escaped hash is text in a title
            ('\\begin{document}\n\\section {C\\# results}\nBody', '\\section {C\\# results}\nBody'),
            # headers without spaces are found as before
            ('% \\section{Draft}\n\\section{Intro}\nBody', '\\section{Draft}\n\\section{Intro}\nBody'),
        ]
        for text, target in cases:
            with self.subTest(text=text):
                self._run_remove_header([{'text': text, 'target': target}])


if __name__ == '__main__':
    unittest.main()
