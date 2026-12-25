import argparse
import unittest
from unittest.mock import Mock, patch

from data_juicer.config import _discovery


class ConfigDiscoveryTest(unittest.TestCase):
    def setUp(self):
        parser = argparse.ArgumentParser()
        group = parser.add_argument_group("input")
        group.add_argument("--reader.timeout", type=int)
        group.add_argument("-m", "--reader.mode", choices=["fast", "safe"])
        self.provider = Mock(return_value=["zip", "gzip"])
        group.add_argument("--reader.format").option_source = ("", self.provider)
        group.add_argument("--reader_extra.mode")
        parser.add_argument("--internal")
        builder = patch("data_juicer.config.config.build_base_parser", return_value=parser)
        builder.start()
        self.addCleanup(builder.stop)
        _discovery._groups.cache_clear()
        self.addCleanup(_discovery._groups.cache_clear)

    def test_section_uses_dotted_boundary_and_only_marks_fields_with_options(self):
        section = _discovery.describe("reader")
        self.assertEqual(section["fields"], ["reader.format", "reader.mode", "reader.timeout"])
        self.assertEqual(section["option_keys"], ["reader.format", "reader.mode"])
        self.assertNotIn("internal", _discovery.list())
        with self.assertRaises(KeyError):
            _discovery.list("reader")

    def test_cli_aliases_are_copied_without_resolving_other_options(self):
        _discovery.describe("reader.mode")["cli_flags"].clear()
        self.assertEqual(_discovery.describe("reader.mode")["cli_flags"], ["-m", "--reader.mode"])
        self.provider.assert_not_called()

    def test_plain_option_source_has_no_nested_keys_or_details(self):
        field = _discovery.describe("reader.format")
        self.assertEqual(field["options"], ["gzip", "zip"])
        self.assertNotIn("details", field)
        self.assertNotIn("option_keys", field)
