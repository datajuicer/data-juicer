# SPDX-License-Identifier: Apache-2.0

import unittest

from data_juicer.ops.mapper.dialog_quality_llm_utils import normalize_score_1_5
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestDialogQualityLlmUtils(DataJuicerTestCaseBase):
    def test_nonfinite_scores_are_not_clamped_to_valid_ratings(self):
        for score in ("NaN", "Infinity", "-Infinity", "1e999", float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(score=score):
                result = normalize_score_1_5({"score": score, "reason": "unavailable"})
                self.assertIsNone(result["score"])
                self.assertEqual(result["error"], "bad_score")
                self.assertEqual(result["reason"], "unavailable")

    def test_finite_scores_are_clamped_to_range(self):
        for raw, expected in ((0, 1.0), (3.5, 3.5), (10, 5.0)):
            with self.subTest(raw=raw):
                result = normalize_score_1_5({"score": raw, "reason": "ok"})
                self.assertEqual(result["score"], expected)
                self.assertNotIn("error", result)


if __name__ == "__main__":
    unittest.main()
