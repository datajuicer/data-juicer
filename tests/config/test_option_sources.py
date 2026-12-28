import unittest
from unittest.mock import patch

from data_juicer.config import option_sources
from data_juicer.core.data.data_validator import DataValidatorRegistry
from data_juicer.core.data.load_strategy import (
    DataLoadStrategy,
    DataLoadStrategyRegistry,
    StrategyKey,
)
from data_juicer.format.formatter import FORMATTERS


class OptionSourcesTest(unittest.TestCase):
    def test_explicit_weight_takes_precedence_over_strategy_default(self):
        class WeightedStrategy(DataLoadStrategy):
            DEFAULT_WEIGHT = 0.5
            CONFIG_VALIDATION_RULES = {"defaults": {"weight": 2}, "field_types": {"weight": (int, float)}}

        key = StrategyKey("default", "sample", "local")
        with patch.object(DataLoadStrategyRegistry, "_strategies", {key: WeightedStrategy}):
            (entry,) = option_sources.dataset_types()["sample"]
        self.assertEqual(entry["field_types"]["weight"], "int | float")
        self.assertEqual(entry["parameters"]["weight"], {"type": "int | float", "required": False, "default": 2})

    def test_validator_collects_fields_from_all_rules(self):
        def positive(value):
            """Must be positive."""
            return value > 0

        def nonempty(value):
            return bool(value)

        class Validator:
            CONFIG_VALIDATION_RULES = {
                "required_fields": ["path"],
                "optional_fields": ["encoding"],
                "defaults": {"enabled": False},
                "field_types": {"columns": list},
                "custom_validators": {"limit": positive, "path": nonempty},
            }

        with patch.object(DataValidatorRegistry, "_validators", {"sample": Validator}):
            fields = option_sources.validators()["sample"]["parameters"]
        self.assertEqual(list(fields), ["columns", "enabled", "encoding", "limit", "path"])
        self.assertEqual(fields["columns"]["type"], "list")
        self.assertEqual(fields["enabled"], {"required": False, "type": "bool", "default": False})
        self.assertNotIn("default", fields["encoding"])
        self.assertEqual(fields["limit"]["constraint"], "Must be positive.")
        self.assertEqual(fields["path"]["constraint"], "nonempty")
        self.assertTrue(fields["path"]["required"])

    def test_formatter_suffixes_and_constructor_are_read_without_instantiation(self):
        class Formatter:
            SUFFIXES = (".tsv", ".csv")

            def __init__(self, *, delimiter: str = ","):
                raise AssertionError("formatter should not be constructed")

        with patch.dict(FORMATTERS.modules, {"sample": Formatter}, clear=True):
            entry = option_sources.formatters()["sample"]
        self.assertEqual(entry["suffixes"], [".csv", ".tsv"])
        self.assertEqual(entry["parameters"]["delimiter"]["default"], ",")

    def test_executor_separates_process_and_analysis_options(self):
        details = option_sources.executors(["ray"])
        self.assertEqual(list(details), ["ray"])
        self.assertNotIn("dataset", details["ray"]["process"]["run_options"])
        self.assertIsNone(details["ray"]["analyze"]["run_options"]["dataset"]["default"])
