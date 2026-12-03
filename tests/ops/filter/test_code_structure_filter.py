import unittest

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.filter.code_structure_filter import CodeStructureFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

CODE_WITH_DOCS = """# module comment
def add(a, b):
    \"\"\"Add two numbers.\"\"\"
    return a + b
"""

CODE_NO_DOCS = """def add(a, b):
    return a + b
"""

CODE_SYNTAX_ERROR = """def add(a, b:
    return a + b
"""

CODE_TWO_COMMENTS = """# first
# second
def run():
    \"\"\"Run.\"\"\"
    pass
"""

EMPTY_CODE = ""


class CodeStructureFilterTest(DataJuicerTestCaseBase):

    def _run_code_structure_filter(self, ds_list, target_list, op):
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)
        res_list = dataset.select_columns(column_names=["text"]).to_list()
        self.assertEqual(res_list, target_list)
        return dataset

    def test_keeps_parseable_samples_by_default(self):
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_NO_DOCS}]
        op = CodeStructureFilter()
        self._run_code_structure_filter(ds_list, ds_list, op)

    def test_require_parse_drops_syntax_error(self):
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_SYNTAX_ERROR}]
        target = [{"text": CODE_WITH_DOCS}]
        op = CodeStructureFilter(require_parse=True)
        self._run_code_structure_filter(ds_list, target, op)

    def test_require_parse_false_keeps_syntax_error(self):
        ds_list = [{"text": CODE_SYNTAX_ERROR}]
        op = CodeStructureFilter(require_parse=False)
        self._run_code_structure_filter(ds_list, ds_list, op)

    def test_min_comment_ratio_boundary(self):
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_TWO_COMMENTS}]
        # 1/4 = 0.25 for CODE_WITH_DOCS, 2/5 = 0.4 for CODE_TWO_COMMENTS.
        target = [{"text": CODE_TWO_COMMENTS}]
        op = CodeStructureFilter(min_comment_ratio=0.4)
        self._run_code_structure_filter(ds_list, target, op)

    def test_max_avg_function_length_boundary(self):
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_NO_DOCS}]
        # The bodies are 3 and 2 lines long respectively.
        target = [{"text": CODE_NO_DOCS}]
        op = CodeStructureFilter(max_avg_function_length=2)
        self._run_code_structure_filter(ds_list, target, op)

    def test_min_docstring_ratio_boundary(self):
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_NO_DOCS}]
        target = [{"text": CODE_WITH_DOCS}]
        op = CodeStructureFilter(min_docstring_ratio=1.0)
        self._run_code_structure_filter(ds_list, target, op)

    def test_empty_sample_does_not_crash(self):
        ds_list = [{"text": EMPTY_CODE}]
        op = CodeStructureFilter()
        self._run_code_structure_filter(ds_list, ds_list, op)

    def test_unsupported_language_raises(self):
        with self.assertRaises(ValueError):
            CodeStructureFilter(language="java")

    def test_language_is_case_insensitive(self):
        CodeStructureFilter(language="Python")

    def test_stats_are_written(self):
        ds_list = [{"text": CODE_WITH_DOCS}]
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.add_column(name=Fields.stats, column=[{}] * dataset.num_rows)
        op = CodeStructureFilter()
        dataset = dataset.map(op.compute_stats)

        stats = dataset.to_list()[0][Fields.stats]
        self.assertIs(stats[StatsKeys.code_parse_ok], True)
        self.assertAlmostEqual(stats[StatsKeys.code_comment_ratio], 0.25)
        self.assertAlmostEqual(stats[StatsKeys.code_avg_function_length], 3.0)
        self.assertAlmostEqual(stats[StatsKeys.code_docstring_ratio], 1.0)


if __name__ == "__main__":
    unittest.main()
