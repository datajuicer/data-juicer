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

    def test_long_comment_ratio_across_line_boundaries(self):
        op = CodeStructureFilter()
        # The first CR is the last character in a 256 Ki-character block.
        first = "#" + "x" * (256 * 1024 - 2)
        for ending in ("\r\n", "\n", "\r", "\v", "\f", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"):
            with self.subTest(ending=ending):
                text = first + ending + ending + "  # comment" + ending + "pass"
                sample = {"text": text}
                op.compute_stats_single(sample)
                self.assertEqual(sample[Fields.stats][StatsKeys.code_comment_ratio], 0.5)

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

    def test_python_source_with_utf8_signature(self):
        # A plain UTF-8 decode preserves the signature as a leading character.
        signed = CODE_WITH_DOCS.encode("utf-8-sig").decode("utf-8")
        rows = [{"text": text} for text in (CODE_WITH_DOCS, signed)]
        op = CodeStructureFilter(min_comment_ratio=0.25, min_docstring_ratio=1.0)
        dataset = self._run_code_structure_filter(rows, rows, op)
        self.assertEqual(dataset[0][Fields.stats], dataset[1][Fields.stats])

    def test_signature_does_not_mask_invalid_python(self):
        valid = {"text": CODE_WITH_DOCS}
        rows = [
            valid,
            {"text": "\ufeff" + CODE_SYNTAX_ERROR},
            {"text": "\ufeff\ufeff" + CODE_WITH_DOCS},
            {"text": "pass\n\ufeff" + CODE_WITH_DOCS},
        ]
        self._run_code_structure_filter(rows, [valid], CodeStructureFilter())

    def test_source_encoding_declarations(self):
        op = CodeStructureFilter()
        shebang = "#!/usr/bin/env python\n"
        for header, expected in (
            ("\ufeff# coding: latin-1\n", False),
            ("\ufeff" + shebang + "# -*- coding: iso-8859-1 -*-\n", False),
            ("\ufeff" + shebang + "# coding: utf-8\n", True),
            ("# coding: unknown\n", True),  # Unsigned strings are already decoded.
        ):
            with self.subTest(header=header):
                source = header + "answer = 42\n"
                sample = op.compute_stats_single({"text": source})
                self.assertIs(sample[Fields.stats][StatsKeys.code_parse_ok], expected)
                self.assertEqual(op.process_single(sample), expected)
                self.assertEqual(sample["text"], source)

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

    def test_partial_cached_stats_are_recomputed(self):
        """A partially cached stats dict must not leave the other keys missing."""
        sample = {
            "text": CODE_WITH_DOCS,
            Fields.stats: {StatsKeys.code_parse_ok: True},
        }
        op = CodeStructureFilter()
        op.compute_stats_single(sample)

        stats = sample[Fields.stats]
        self.assertAlmostEqual(stats[StatsKeys.code_comment_ratio], 0.25)
        self.assertAlmostEqual(stats[StatsKeys.code_avg_function_length], 3.0)
        self.assertAlmostEqual(stats[StatsKeys.code_docstring_ratio], 1.0)
        self.assertTrue(op.process_single(sample))

    def test_none_stats_are_initialized(self):
        """A null stats field must be replaced instead of raising a TypeError."""
        sample = {"text": CODE_WITH_DOCS, Fields.stats: None}
        op = CodeStructureFilter()
        op.compute_stats_single(sample)

        stats = sample[Fields.stats]
        self.assertIsInstance(stats, dict)
        self.assertIs(stats[StatsKeys.code_parse_ok], True)
        self.assertTrue(op.process_single(sample))

    def test_mixed_cached_stats_in_dataset(self):
        """One row with cached stats must not shrink a mapped dataset."""
        ds_list = [{"text": CODE_WITH_DOCS}, {"text": CODE_NO_DOCS}]
        dataset = Dataset.from_list(ds_list)
        dataset = dataset.add_column(
            name=Fields.stats,
            column=[{StatsKeys.code_parse_ok: True}, {}],
        )
        op = CodeStructureFilter()
        dataset = dataset.map(op.compute_stats)
        dataset = dataset.filter(op.process)

        res_list = dataset.select_columns(column_names=["text"]).to_list()
        self.assertEqual(res_list, ds_list)

    def test_null_filled_cached_stats_are_recomputed(self):
        """A row whose cached stats are all present-but-None (Arrow fills an
        empty dict with None across a unioned schema) must be recomputed, not
        treated as complete."""
        complete_stats = {
            StatsKeys.code_parse_ok: True,
            StatsKeys.code_comment_ratio: 0.5,
            StatsKeys.code_avg_function_length: 1.0,
            StatsKeys.code_docstring_ratio: 1.0,
        }
        null_stats = {key: None for key in (
            StatsKeys.code_parse_ok,
            StatsKeys.code_comment_ratio,
            StatsKeys.code_avg_function_length,
            StatsKeys.code_docstring_ratio,
        )}
        ds_list = [
            {"text": CODE_WITH_DOCS, Fields.stats: complete_stats},
            {"text": CODE_WITH_DOCS, Fields.stats: null_stats},
        ]
        op = CodeStructureFilter(require_parse=True)
        target = [{"text": CODE_WITH_DOCS}, {"text": CODE_WITH_DOCS}]
        self._run_code_structure_filter(ds_list, target, op)

    def test_false_and_zero_are_valid_cached_values(self):
        """Cached False and 0.0 must not be treated as missing."""
        stats = {
            StatsKeys.code_parse_ok: False,
            StatsKeys.code_comment_ratio: 0.0,
            StatsKeys.code_avg_function_length: 0.0,
            StatsKeys.code_docstring_ratio: 0.0,
        }
        sample = {"text": CODE_SYNTAX_ERROR, Fields.stats: dict(stats)}
        op = CodeStructureFilter(require_parse=False)
        op.compute_stats_single(sample)

        self.assertIs(sample[Fields.stats][StatsKeys.code_parse_ok], False)
        self.assertEqual(sample[Fields.stats][StatsKeys.code_comment_ratio], 0.0)
        self.assertEqual(sample[Fields.stats][StatsKeys.code_avg_function_length], 0.0)
        self.assertEqual(sample[Fields.stats][StatsKeys.code_docstring_ratio], 0.0)

    def test_process_without_stats_is_safe(self):
        """process_single must not raise when no stats were computed."""
        op = CodeStructureFilter()
        self.assertFalse(op.process_single({"text": CODE_WITH_DOCS, Fields.stats: {}}))
        lax_op = CodeStructureFilter(require_parse=False)
        self.assertTrue(lax_op.process_single({"text": CODE_WITH_DOCS, Fields.stats: {}}))

    def test_inherited_closed_interval_settings_are_respected(self):
        """Thresholds go through get_keep_boolean, so the inherited
        min_closed_interval setting changes boundary behavior."""
        stats = {
            StatsKeys.code_parse_ok: True,
            StatsKeys.code_comment_ratio: 0.5,
            StatsKeys.code_avg_function_length: 1.0,
            StatsKeys.code_docstring_ratio: 1.0,
        }
        sample = {Fields.stats: stats}

        closed = CodeStructureFilter(min_comment_ratio=0.5)
        self.assertTrue(closed.process_single(sample))

        exclusive = CodeStructureFilter(min_comment_ratio=0.5, min_closed_interval=False)
        self.assertFalse(exclusive.process_single(sample))


if __name__ == "__main__":
    unittest.main()
