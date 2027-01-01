import json
import unittest
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import data_juicer as dj
from data_juicer.core.preflight import process_issues
from data_juicer.ops.deduplicator.document_minhash_deduplicator import (
    DocumentMinhashDeduplicator,
)

OP = "document_minhash_deduplicator"


class TestMinhashParameterConstraints(unittest.TestCase):
    def test_discovery_and_preflight_without_initialization(self):
        @wraps(DocumentMinhashDeduplicator.__init__)
        def unexpected_init(*args, **kwargs):
            raise AssertionError("Validation must not construct the operator")

        for name in (OP, OP + "_with_uid"):
            detail = dj.ops.describe(name)
            rule = json.loads(json.dumps(detail["parameter_constraints"]))[0]
            self.assertEqual(rule["parameters"], ["num_bands", "num_rows_per_band", "num_permutations"])
            self.assertIn("num_permutations", rule["description"])
            with patch.object(DocumentMinhashDeduplicator, "__init__", unexpected_init):
                issues = process_issues([{name: {"num_bands": 8}}])
            self.assertEqual(len(issues), 1)
            self.assertEqual(issues[0].code, "invalid_combination")
            self.assertEqual(issues[0].path, f"process[0].{name}")

    def test_recipe_reports_the_conflicting_step(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / "recipe.yaml"
            source.write_text(
                "dataset_path: input.jsonl\nprocess:\n"
                f"  - {OP}: {{num_bands: 8, num_rows_per_band: 4}}\n"
                f"  - {OP}: {{num_bands: 8, num_rows_per_band: 5, num_permutations: 32}}\n",
                encoding="utf-8",
            )
            report = dj.recipe.validate(source)
            self.assertEqual(report["status"], "invalid")
            self.assertEqual(len(report["issues"]), 1)
            issue = report["issues"][0]
            self.assertEqual(issue["code"], "invalid_combination")
            self.assertEqual(issue["path"], f"process[1].{OP}")
            self.assertIn("8 * 5", issue["message"])

    def test_runtime_and_preflight_agree(self):
        for params in [
            {"num_rows_per_band": 4},
            {"num_bands": 8, "num_rows_per_band": None},
            {"num_bands": 8, "num_rows_per_band": 5, "num_permutations": 32},
            {"num_bands": 65, "num_rows_per_band": 4},
        ]:
            with self.subTest(params=params):
                with self.assertRaises(ValueError) as exc:
                    DocumentMinhashDeduplicator(**params)
                issues = process_issues([{OP: params}])
                self.assertEqual([issue.message for issue in issues], [str(exc.exception)])

    def test_automatic_exact_partial_and_inherited_bands(self):
        for params in [
            {},
            {"num_bands": None, "num_rows_per_band": None},
            {"num_bands": 8, "num_rows_per_band": 4, "num_permutations": 32},
            {"num_bands": 8, "num_rows_per_band": 4, "num_permutations": 33},
        ]:
            self.assertEqual(process_issues([{OP: params}]), [])
        self.assertEqual(process_issues([{OP: {"num_bands": 8}}], overrides={OP: {"num_rows_per_band": 4}}), [])

    def test_null_permutation_limit_is_reported(self):
        params = {"num_bands": 8, "num_rows_per_band": 4, "num_permutations": None}
        issues = process_issues([{OP: params}])
        self.assertEqual([issue.code for issue in issues], ["invalid_combination"])

    def test_invalid_scalar_does_not_cascade(self):
        issues = process_issues([{OP: {"num_bands": "bad"}}])
        self.assertEqual([issue.code for issue in issues], ["invalid_value"])
