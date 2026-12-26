import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.expand_macro_mapper import ExpandMacroMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ExpandMacroMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self.op = ExpandMacroMapper()

    def _run_expand_macro(self, samples):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(self.op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_case(self):

        samples = [{
            'text':
            '\\documentclass{article}\n% Recommended, but optional, packages for figures and better typesetting:\n\\usepackage{microtype}\n\\usepackage{graphicx}\n\n% Attempt to make hyperref and algorithmic work together better:\n\\newcommand{\\theHalgorithm}{\\arabic{algorithm}}\n% For theorems and such\n\\usepackage{amsmath}\n\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n% THEOREMS\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n\\theoremstyle{plain}\n\\newtheorem{lemma}[theorem]{Lemma}\n\\newtheorem{corollary}[theorem]{Corollary}\n\\theoremstyle{definition}\n\n\\usepackage[textsize=small]{todonotes}\n\\setuptodonotes{inline}\n\n\\usepackage{makecell}\n\\newcommand{\\cmark}{\\ding{51}\\xspace}%\n\\newcommand{\\xmark}{\\ding{55}\\xspace}%\n\n\\def \\alambic {\\includegraphics[height=1.52ex]{img/alembic-crop.pdf}\\xspace}\n\n\\newcommand\\binke[1]{{\\color{blue} \\footnote{\\color{blue}binke: #1}} }\n\\newcommand\\Zerocost{Zero-cost}\n\\newcommand\\imagenet{ImageNet}\n\n\\begin{document}\n\n\\begin{abstract}\nThe wide\n\\end{abstract}\n\\section{Introduction}\n\\label{introduction}\nThe main contributions are summarized as follows:\n\\section{Background and Related Work}\\label{background}\n\\subsection{One-Shot NAS} In one-shot NAS\n\\section{PreNAS}\\label{method}In this\n\\subsection{One-Shot NAS with Preferred Learning}\nIn the specialization stage, the optimal architectures under given  resource constraints can be directly obtained:\n\\begin{equation}\n\\widetilde{\\mathcal{A}}^* = \\widetilde{\\mathcal{A}} .\n\\end{equation}\n\\subsection{Zero-Cost Transformer Selector}\\label{sub:layerNorm}\n\\subsection{Performance Balancing} We discuss\n\\section{Experiments}\\label{experiments}\n\\subsection{Setup}\n\\subsection{Main Results}\\label{sec:sota}\n\\subsection{Analysis and Ablation study}\\label{ablation}\n\\begin{figure}[t]\n\\vskip 0.1in\n    \\centering\n    \\subfigure[Search spaces]{\\includegraphics[width=0.36\\linewidth]{img/search_space.pdf}\\label{fg:search_space:a}}%\n    \\hfil%\n    \\subfigure[Error distributions]{\\includegraphics[width=0.58\\linewidth]{img/cumulation.pdf}\\label{fg:search_space:b}}\n    \\caption{Model quality}\n\\vskip -0.1in\n\\end{figure}\n\\paragraph{Effect of Performance Balancing} During\n\\subsection{Transfer Learning Results}\n\\subsection{CNN Results} in terms of similar FLOPs.\n\\FloatBarrier\n\\section{Conclusion}\\label{conclusion} In this\n% Acknowledgements should only appear in the accepted version.\n\\bibliography{ref}\n\\bibliographystyle{icml2023}\n\\clearpage\n\\appendix\n\\onecolumn\n\\section{Statistical}\n\\label{appendix:snipAnalysis} We analyze\n\\section{The Greedy Algorithm}\n\\label{appendix:greedy}\n\\section{Regularization \\& Data Augmentation}\\label{appendix:aug}\n\\renewcommand{\\arraystretch}{1.2}\n\\end{document}\n',  # noqa: E501
            'target':
            '\\documentclass{article}\n% Recommended, but optional, packages for figures and better typesetting:\n\\usepackage{microtype}\n\\usepackage{graphicx}\n\n% Attempt to make hyperref and algorithmic work together better:\n\\newcommand{\\arabic{algorithm}}{\\arabic{algorithm}}\n% For theorems and such\n\\usepackage{amsmath}\n\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n% THEOREMS\n%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%\n\\theoremstyle{plain}\n\\newtheorem{lemma}[theorem]{Lemma}\n\\newtheorem{corollary}[theorem]{Corollary}\n\\theoremstyle{definition}\n\n\\usepackage[textsize=small]{todonotes}\n\\setuptodonotes{inline}\n\n\\usepackage{makecell}\n\\newcommand{\\cmark}{\\ding{51}\\xspace}%\n\\newcommand{\\xmark}{\\ding{55}\\xspace}%\n\n\\def \\includegraphics[height=1.52ex]{img/alembic-crop.pdf}\\xspace {\\includegraphics[height=1.52ex]{img/alembic-crop.pdf}\\xspace}\n\n\\newcommand\\binke[1]{{\\color{blue} \\footnote{\\color{blue}binke: #1}} }\n\\newcommand\\Zerocost{Zero-cost}\n\\newcommand\\imagenet{ImageNet}\n\n\\begin{document}\n\n\\begin{abstract}\nThe wide\n\\end{abstract}\n\\section{Introduction}\n\\label{introduction}\nThe main contributions are summarized as follows:\n\\section{Background and Related Work}\\label{background}\n\\subsection{One-Shot NAS} In one-shot NAS\n\\section{PreNAS}\\label{method}In this\n\\subsection{One-Shot NAS with Preferred Learning}\nIn the specialization stage, the optimal architectures under given  resource constraints can be directly obtained:\n\\begin{equation}\n\\widetilde{\\mathcal{A}}^* = \\widetilde{\\mathcal{A}} .\n\\end{equation}\n\\subsection{Zero-Cost Transformer Selector}\\label{sub:layerNorm}\n\\subsection{Performance Balancing} We discuss\n\\section{Experiments}\\label{experiments}\n\\subsection{Setup}\n\\subsection{Main Results}\\label{sec:sota}\n\\subsection{Analysis and Ablation study}\\label{ablation}\n\\begin{figure}[t]\n\\vskip 0.1in\n    \\centering\n    \\subfigure[Search spaces]{\\includegraphics[width=0.36\\linewidth]{img/search_space.pdf}\\label{fg:search_space:a}}%\n    \\hfil%\n    \\subfigure[Error distributions]{\\includegraphics[width=0.58\\linewidth]{img/cumulation.pdf}\\label{fg:search_space:b}}\n    \\caption{Model quality}\n\\vskip -0.1in\n\\end{figure}\n\\paragraph{Effect of Performance Balancing} During\n\\subsection{Transfer Learning Results}\n\\subsection{CNN Results} in terms of similar FLOPs.\n\\FloatBarrier\n\\section{Conclusion}\\label{conclusion} In this\n% Acknowledgements should only appear in the accepted version.\n\\bibliography{ref}\n\\bibliographystyle{icml2023}\n\\clearpage\n\\appendix\n\\onecolumn\n\\section{Statistical}\n\\label{appendix:snipAnalysis} We analyze\n\\section{The Greedy Algorithm}\n\\label{appendix:greedy}\n\\section{Regularization \\& Data Augmentation}\\label{appendix:aug}\n\\renewcommand{\\arraystretch}{1.2}\n\\end{document}\n'  # noqa: E501
        }]

        self._run_expand_macro(samples)

    def test_macro_at_end_or_followed_by_macro(self):
        samples = [{
            'text': '\\newcommand{\\R}{\\mathbb{R}}\nLet $x \\in \\R$ and $y \\in \\R\\R',
            'target': '\\newcommand{\\mathbb{R}}{\\mathbb{R}}\nLet $x \\in \\mathbb{R}$ and $y \\in \\mathbb{R}\\mathbb{R}'
        }]

        self._run_expand_macro(samples)

    def test_definition_followed_by_line_end_text(self):
        # The value is the braced group; a CRLF line break, trailing
        # spaces, a comment or more code after it must not hide the macro.
        # Only a definition that ends its line is rewritten in place, as
        # before; the others are kept as written.
        endings = ['\r', ' ', '\t', '%', ' % the reals', ' \\label{def:R}']
        for ending in endings:
            with self.subTest(ending=ending):
                name = '\\mathbb{R}' if ending == '\r' else '\\R'
                samples = [{
                    'text': f'\\newcommand{{\\R}}{{\\mathbb{{R}}}}{ending}\nLet $x \\in \\R$.\n',
                    'target': f'\\newcommand{{{name}}}{{\\mathbb{{R}}}}{ending}\nLet $x \\in \\mathbb{{R}}$.\n',
                }]
                self._run_expand_macro(samples)

    def test_crlf_document(self):
        samples = [{
            'text': '\\documentclass{article}\r\n\\newcommand{\\ours}{\\textsc{DJ}}\r\n'
                    '\\def\\eg{e.g.}\r\n\\begin{document}\r\n\\ours works, \\eg on arXiv.\r\n',
            'target': '\\documentclass{article}\r\n\\newcommand{\\textsc{DJ}}{\\textsc{DJ}}\r\n'
                      '\\defe.g.{e.g.}\r\n\\begin{document}\r\n\\textsc{DJ} works, e.g. on arXiv.\r\n',
        }]
        self._run_expand_macro(samples)

    def test_definitions_sharing_a_line(self):
        # Each definition ends at its own closing brace instead of taking
        # the following definitions into its value.
        samples = [{
            'text': '\\newcommand{\\method}{\\textsc{Ours}}\\newcommand{\\data}{Pile}\n'
                    '\\def\\eg{e.g.} \\def\\ie{i.e.}\n'
                    '\\method is trained on \\data, \\eg code, \\ie text.\n',
            'target': '\\newcommand{\\method}{\\textsc{Ours}}\\newcommand{Pile}{Pile}\n'
                      '\\def\\eg{e.g.} \\defi.e.{i.e.}\n'
                      '\\textsc{Ours} is trained on Pile, e.g. code, i.e. text.\n',
        }]
        self._run_expand_macro(samples)

    def test_multiline_and_escaped_brace_values(self):
        samples = [{
            # the comments in the value and the line breaks that end them
            # are not inserted into the text
            'text': '\\newcommand{\\note}{%\n  \\textbf{Note:}%\n}\n\\note see below.\n',
            'target': '\\newcommand{\\note}{%\n  \\textbf{Note:}%\n}\n\\textbf{Note:} see below.\n',
        }, {
            # escaped braces and backslashes do not open or close the value
            'text': '\\newcommand{\\lb}{\\{} \\newcommand{\\bs}{\\\\}\n$\\lb x \\}$\\bs\n',
            'target': '\\newcommand{\\lb}{\\{} \\newcommand{\\\\}{\\\\}\n$\\{ x \\}$\\\\\n',
        }]
        self._run_expand_macro(samples)

    def test_unsupported_or_unclosed_definitions_are_kept(self):
        texts = [
            # macros with arguments are not supported
            '\\newcommand{\\vect}[1]{\\mathbf{#1}}\n$\\vect{x}$\n',
            # a value without its closing brace is not a definition
            '\\newcommand{\\open}{{x}\nbody \\open\n',
        ]
        self._run_expand_macro([{'text': text, 'target': text} for text in texts])

    def test_braces_in_comments_of_a_value(self):
        # TeX ignores the braces in a comment, so they neither close nor
        # open the value
        for comment in ['% close } here', '% \\textcolor{red}{TODO revise']:
            for head in ['\\newcommand{\\method}', '\\def\\method']:
                with self.subTest(head=head, comment=comment):
                    definition = f'{head}{{%\n  {comment}\n  \\textsc{{SuperNet}}%\n}}\n'
                    samples = [{
                        'text': f'{definition}We propose \\method on ImageNet.\n',
                        'target': f'{definition}We propose \\textsc{{SuperNet}} on ImageNet.\n',
                    }]
                    self._run_expand_macro(samples)
        samples = [{
            'text': '\\newcommand{\\method}{SuperNet}% comment with }\nWe train \\method.\n',
            'target': '\\newcommand{\\method}{SuperNet}% comment with }\nWe train SuperNet.\n',
        }]
        self._run_expand_macro(samples)

    def test_commented_out_or_escaped_definitions(self):
        samples = [{
            # an old definition in a comment does not replace the real one
            'text': '\\newcommand{\\method}{FinalModel}\n% \\newcommand{\\method}{OldDraft} % old\n'
                    'We propose \\method.\n',
            'target': '\\newcommand{FinalModel}{FinalModel}\n% \\newcommand{FinalModel}{OldDraft} % old\n'
                      'We propose FinalModel.\n',
        }, {
            # neither are the definitions in skipped or verbatim text
            'text': '\\newcommand{\\method}{FinalModel}\n\\iffalse\n\\newcommand{\\method}{OldDraft}%\n\\fi\n'
                    '\\begin{comment}\n\\def\\method{Old}\n\\end{comment}\n'
                    '\\begin{lstlisting}\n\\newcommand{\\method}{Code}%\n\\end{lstlisting}\n'
                    'We propose \\method.\n',
            'target': '\\newcommand{FinalModel}{FinalModel}\n\\iffalse\n\\newcommand{FinalModel}{OldDraft}%\n\\fi\n'
                      '\\begin{comment}\n\\defFinalModel{Old}\n\\end{comment}\n'
                      '\\begin{lstlisting}\n\\newcommand{FinalModel}{Code}%\n\\end{lstlisting}\n'
                      'We propose FinalModel.\n',
        }, {
            # \\iffalse in the middle of a line is not skipped
            'text': '\\let\\ifdraft\\iffalse\n\\newcommand{\\method}{Ours}\n\\ifdraft x\\fi\nWe propose \\method.\n',
            'target': '\\let\\ifdraft\\iffalse\n\\newcommand{Ours}{Ours}\n\\ifdraft x\\fi\nWe propose Ours.\n',
        }, {
            # \\ is a line break, so the text after it is no definition
            'text': 'First line\\\\newcommand{\\foo}{bar}\nBody \\foo.\n',
            'target': 'First line\\\\newcommand{\\foo}{bar}\nBody \\foo.\n',
        }, {
            # an escaped percent sign is no comment, while the one after an
            # escaped backslash is
            'text': '\\newcommand{\\pct}{50\\%}%\n\\def\\br{a\\\\%\n  b}\nUp to \\pct, \\br.\n',
            'target': '\\newcommand{\\pct}{50\\%}%\n\\def\\br{a\\\\%\n  b}\nUp to 50\\%, a\\\\b.\n',
        }]
        self._run_expand_macro(samples)

    def test_definitions_inside_groups_are_local(self):
        samples = [{
            # a \def in the value of another macro does not leak into the
            # text, where \S and \c stay as they are
            'text': '\\newcommand{\\setup}{%\n  \\def\\s{step}%\n  \\def\\c{cedilla}%\n  \\textbf{\\s}%\n}\n'
                    'See \\S 2 and Fran\\c{c}ois.\n',
            'target': '\\newcommand{\\setup}{%\n  \\def\\s{step}%\n  \\def\\c{cedilla}%\n  \\textbf{\\s}%\n}\n'
                      'See \\S 2 and Fran\\c{c}ois.\n',
        }, {
            'text': '{\\def\\x{local}}\\def\\y{global}\n\\x and \\y.\n',
            'target': '{\\def\\x{local}}\\defglobal{global}\n\\x and global.\n',
        }, {
            # a group that is never closed does not hide later definitions
            'text': '\\newcommand{\\broken}{unclosed\n\\newcommand{\\real}{OK}%\nWe test \\real and \\broken.\n',
            'target': '\\newcommand{\\broken}{unclosed\n\\newcommand{\\real}{OK}%\nWe test OK and \\broken.\n',
        }]
        self._run_expand_macro(samples)


if __name__ == '__main__':
    unittest.main()
