import unittest
from unittest.mock import patch

from data_juicer.ops import OPERATORS, _discovery


class LocalOp:
    """Local implementation."""

    _supported_exec_modes = ("default",)


class RayOp:
    """Distributed implementation."""

    _supported_exec_modes = ("ray",)


class OperatorDiscoveryTest(unittest.TestCase):
    def test_invalid_search_modes(self):
        with self.assertRaisesRegex(ValueError, "mode"):
            _discovery.search("text", mode="unknown")
        with self.assertRaisesRegex(ValueError, "requires a query"):
            _discovery.search(mode="regex")

    @patch.object(OPERATORS, "_modules", {"outside": RayOp, "local": LocalOp, "remote": RayOp})
    def test_bound_search_intersects_executor_support_without_changing_scope(self):
        self.addCleanup(_discovery._searcher.cache_clear)
        search = _discovery._make_search(["local", "remote"])
        self.assertEqual(search(".*", mode="regex", executor_type="ray", top_k=1), ["remote"])
        self.assertEqual(search(".*", mode="regex", executor_type="ray_partitioned"), [])
        self.assertEqual(search(), ["local", "remote"])

    def test_replacing_operator_under_same_name_refreshes_search_index(self):
        self.addCleanup(_discovery._searcher.cache_clear)
        with patch.object(OPERATORS, "_modules", {"example": LocalOp}):
            self.assertEqual(_discovery.search("Local", mode="regex", fields=["desc"]), ["example"])
            OPERATORS.modules["example"] = RayOp
            self.assertEqual(_discovery.search("Distributed", mode="regex", fields=["desc"]), ["example"])
            self.assertEqual(_discovery.search("Local", mode="regex", fields=["desc"]), [])
