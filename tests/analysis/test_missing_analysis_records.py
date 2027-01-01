import tempfile
import unittest
from pathlib import Path

import pandas as pd

from data_juicer.analysis import ColumnWiseAnalysis, CorrelationAnalysis, OverallAnalysis
from data_juicer.core.data import NestedDataset
from data_juicer.utils.constant import DEFAULT_PREFIX, Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class MissingAnalysisRecordsTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name)
        self.tag = f"{DEFAULT_PREFIX}lang"
        self.dataset = NestedDataset.from_dict({
            Fields.stats: [None, {"x": 1, "y": 8}, {"x": 2, "y": 6}, {"x": 4, "y": 2}],
            Fields.meta: [{self.tag: "en"}, None, {self.tag: "de"}, {self.tag: "en"}],
        })

    def test_overall_counts_each_field_independently(self):
        result = OverallAnalysis(self.dataset, self.output).analyze()
        self.assertEqual(result.loc["count", "x"], 3)
        self.assertEqual(result.loc["50%", "x"], 2)
        self.assertEqual(result.loc["count", self.tag], 3)
        self.assertEqual(result.loc["top", self.tag], "en")
        self.assertEqual(result.loc["freq", self.tag], 2)

    def test_plot_keeps_row_positions_with_precomputed_stats(self):
        summary = pd.DataFrame({"x": {"count": 3}, self.tag: {"top": "en"}})
        plots = ColumnWiseAnalysis(self.dataset, self.output, overall_result=summary)
        self.assertEqual(plots.stats["x"].dropna().index.tolist(), [1, 2, 3])
        self.assertEqual(plots.meta[self.tag].dropna().index.tolist(), [0, 2, 3])
        plots.analyze()
        self.assertTrue((self.output / "all-stats.png").is_file())

    def test_correlate_valid_rows_after_missing_record(self):
        result = CorrelationAnalysis(self.dataset, self.output).analyze(skip_export=True)
        self.assertAlmostEqual(result.loc["x", "y"], -1.0)

    def test_all_missing_records_have_no_columns(self):
        dataset = NestedDataset.from_dict({Fields.stats: [None, None], Fields.meta: [None, None]})
        overall = OverallAnalysis(dataset, self.output)
        self.assertEqual(overall.stats.shape, (2, 0))
        self.assertEqual(overall.meta.shape, (2, 0))
        self.assertIsNone(CorrelationAnalysis(dataset, self.output).analyze())

    def test_column_oriented_inputs_keep_their_indices(self):
        stats = pd.DataFrame({"score": pd.array([1, 3], dtype="Int64")}, index=[1, 3])
        meta = {self.tag: pd.Series(["en", "fr"], index=[1, 3])}
        overall = OverallAnalysis({Fields.stats: stats, Fields.meta: meta}, self.output)
        pd.testing.assert_frame_equal(overall.stats, stats)
        pd.testing.assert_frame_equal(overall.meta, pd.DataFrame(meta))


if __name__ == "__main__":
    unittest.main()
