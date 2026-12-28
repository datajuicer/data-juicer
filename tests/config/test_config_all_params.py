import inspect
import os
import re
import unittest

import yaml

from data_juicer.ops import OPERATORS, base_op
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

CONFIG_ALL = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "..",
    "..",
    "data_juicer",
    "config",
    "config_all.yaml",
)

# Arguments that every OP accepts through ``**kwargs`` and reads in the base
# classes, e.g. ``text_key`` or ``num_proc``.
BASE_KWARGS = set(re.findall(r'kwargs\.get\(\s*"(\w+)"', inspect.getsource(base_op)))


def _init_params(op_cls):
    names = set()
    for cls in op_cls.__mro__:
        init = cls.__dict__.get("__init__")
        if init is not None:
            names |= set(inspect.signature(init).parameters)
    return names


class ConfigAllParamsTest(DataJuicerTestCaseBase):
    """``config_all.yaml`` is the reference config of all OPs. OPs swallow
    unknown arguments in ``**kwargs``, so a stale or misspelled argument name
    there is silently ignored when the entry is copied into a recipe."""

    def test_op_arguments_exist(self):
        with open(CONFIG_ALL, encoding="utf-8") as f:
            ops = yaml.safe_load(f)["process"]

        unknown = []
        for item in ops:
            for op_name, params in item.items():
                self.assertIn(op_name, OPERATORS.modules)
                allowed = _init_params(OPERATORS.modules[op_name]) | BASE_KWARGS
                for param in params or {}:
                    if param not in allowed:
                        unknown.append(f"{op_name}.{param}")
        self.assertEqual(unknown, [])


if __name__ == "__main__":
    unittest.main()
