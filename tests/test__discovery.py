import unittest
from importlib import metadata
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_juicer import _discovery


class DiscoveryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        location = patch.object(_discovery, "__file__", str(self.root / "data_juicer" / "_discovery.py"))
        location.start()
        self.addCleanup(location.stop)

    @patch.object(metadata, "distribution")
    def test_checkout_scripts_take_precedence(self, distribution):
        (self.root / "pyproject.toml").write_text(
            '[project]\nname = "py-data-juicer"\n[project.scripts]\ndj-local = "local:main"\n'
        )
        self.assertEqual(_discovery.overview(None)["commands"], {"dj-local": "local:main"})
        distribution.assert_not_called()

    @patch.object(metadata, "distribution")
    def test_unrelated_project_falls_back_to_installed_console_scripts(self, distribution):
        (self.root / "pyproject.toml").write_text('[project]\nname = "other"\n')
        (self.root / "app.py").touch()
        distribution.return_value.entry_points = [
            metadata.EntryPoint("dj-installed", "installed:main", "console_scripts"),
            metadata.EntryPoint("plugin", "plugin:load", "data_juicer.ops"),
        ]
        overview = _discovery.overview(None)
        distribution.assert_called_once_with("py-data-juicer")
        self.assertEqual(overview["commands"], {"dj-installed": "installed:main"})
        self.assertNotIn("source_tools", overview)

    @patch.object(metadata, "distribution", side_effect=metadata.PackageNotFoundError)
    def test_no_project_or_distribution(self, distribution):
        self.assertEqual(_discovery.overview(None)["commands"], {})
