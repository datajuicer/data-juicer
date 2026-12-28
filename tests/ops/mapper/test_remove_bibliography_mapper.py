import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.mapper.remove_bibliography_mapper import \
    RemoveBibliographyMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class RemoveBibliographyMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        self.op = RemoveBibliographyMapper()

    def _run_remove_bibliography(self, samples):
        dataset = Dataset.from_list(samples)
        dataset = dataset.map(self.op.process, batch_size=2)
                
        for data in dataset:
            self.assertEqual(data['text'], data['target'])

    def test_bibliography_case(self):

        samples = [{
            'text':
            "%%\n%% This is file `sample-sigconf.tex\\clearpage\n\\bibliographystyle{ACM-Reference-Format}\n\\bibliography{sample-base}\n\\end{document}\n\\endinput\n%%\n%% End of file `sample-sigconf.tex'.\n",  # noqa: E501
            'target':
            '%%\n%% This is file `sample-sigconf.tex\\clearpage\n\\bibliographystyle{ACM-Reference-Format}\n'  # noqa: E501
        }]

        self._run_remove_bibliography(samples)

    def test_ref_case(self):

        samples = [{
            'text':
            "%%\n%% This is file `sample-sigconf.tex\\clearpage\n\\begin{references}\n\\end{document}\n\\endinput\n%%\n%% End of file `sample-sigconf.tex'.\n",  # noqa: E501
            'target':
            '%%\n%% This is file `sample-sigconf.tex\\clearpage\n'  # noqa: E501
        }]

        self._run_remove_bibliography(samples)

    def test_longer_command_starting_with_appendix_is_kept(self):

        preamble = ('\\documentclass{article}\n\\renewcommand{\\appendixname}{Supplement}\n'
                    '\\begin{document}\n\\section{Intro}\nBody text.\n')
        body = ('\\section{Intro}\nAs shown in \\appendixname~A, the loss falls.\n'
                '\\section{Method}\nMore text.\n')
        samples = [{
            'text': preamble,
            'target': preamble
        }, {
            'text': body,
            'target': body
        }]

        self._run_remove_bibliography(samples)

    def test_appendix_command_removes_the_rest(self):

        samples = [{
            'text': 'Body text.\n\\appendix\n\\section{Proofs}\nProof.\n',
            'target': 'Body text.\n'
        }, {
            'text': 'Body text.\n\\appendix\\section{Proofs}\nProof.\n',
            'target': 'Body text.\n'
        }, {
            'text': 'Body text.\n\\appendix',
            'target': 'Body text.\n'
        }, {
            'text': '正文。\n\\appendix附录内容',
            'target': '正文。\n'
        }, {
            # IEEEtran
            'text': 'Body text.\n\\appendices\n\\section{Proofs}\nProof.\n',
            'target': 'Body text.\n'
        }, {
            # the appendix package
            'text': 'Body text.\n\\appendixpage\n\\begin{appendices}\n\\section{Proofs}\n\\end{appendices}\n',
            'target': 'Body text.\n'
        }]
        self._run_remove_bibliography(samples)

    def test_commented_commands_do_not_truncate_the_document(self):
        body = ('Introduction.\n% \\appendix\n'
                'Methods. % \\bibliography{old}\r\n'
                'Results.\\\\% \\begin{thebibliography}{9}\n'
                'Conclusion.\n')
        samples = [
            {'text': body, 'target': body},
            {'text': body + '\\bibliography{final}\n', 'target': body},
            {'text': r'Accuracy 90\%. \appendix Proof.', 'target': r'Accuracy 90\%. '},
            {'text': '% \\appendix\n\\bibliography{real}', 'target': '% \\appendix\n'},
            {'text': '% \\appendix\r\\appendix', 'target': '% \\appendix\r'},
        ]
        self._run_remove_bibliography(samples)

    def test_line_break_before_literal_command_name(self):
        body = r'First row\\appendix' + '\nResults.\n'
        samples = [
            {'text': body, 'target': body},
            {'text': body + r'\bibliography{refs}', 'target': body},
            {'text': r'Row\\begin{references} text.', 'target': r'Row\\begin{references} text.'},
            {'text': r'Row\\\appendix Proof.', 'target': r'Row\\'},
            {'text': r'Row\\appendix text \appendix Proof.', 'target': r'Row\\appendix text '},
        ]
        self._run_remove_bibliography(samples)

    def test_other_trigger_variants(self):
        samples = [{
            # uppercase REFERENCES
            'text': 'Body.\n\\begin{REFERENCES}\nref\n',
            'target': 'Body.\n',
        }, {
            'text': 'Body.\n\\begin{thebibliography}{9}\n\\bibitem{a} x\n\\end{thebibliography}\n',
            'target': 'Body.\n',
        }, {
            # a space before the brace is not part of the pattern: keep the text
            'text': 'Body.\n\\bibliography {sample}\n',
            'target': 'Body.\n\\bibliography {sample}\n',
        }, {
            # the first trigger wins, even when a bibliography follows
            'text': 'Body.\n\\appendix\n\\section{A}\n\\bibliography{b}\n',
            'target': 'Body.\n',
        }]
        self._run_remove_bibliography(samples)


if __name__ == '__main__':
    unittest.main()
