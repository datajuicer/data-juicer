import argparse
import json
import unittest
from typing import Any, Union

from data_juicer.utils.parameter_description import describe_action, describe_parameters


class ParameterDescriptionTest(unittest.TestCase):
    def test_signature_keeps_only_keyword_addressable_parameters(self):
        def run(self, source, /, count: int, *args, verbose=False, **kwargs):
            """Run a task.

            :param count: Number of records.
            """

        fields = describe_parameters(run)
        self.assertEqual(list(fields), ["count", "verbose"])
        self.assertEqual(fields["count"], {"type": "int", "required": True, "description": "Number of records."})
        self.assertEqual(fields["verbose"], {"type": "bool", "required": False, "description": "", "default": False})

    def test_defaults_are_copied_or_marked_dynamic_for_strict_json(self):
        defaults = {"columns": []}

        def run(config=defaults, limit=float("inf"), sentinel=object(), optional=None):
            pass

        fields = describe_parameters(run)
        fields["config"]["default"]["columns"].append("text")
        self.assertEqual(defaults, {"columns": []})
        self.assertIsNone(fields["optional"]["default"])
        for key in ("limit", "sentinel"):
            self.assertTrue(fields[key]["dynamic_default"])
            self.assertNotIn("default", fields[key])
        json.dumps(fields, allow_nan=False)

    def test_action_choices_and_omitted_defaults(self):
        parser = argparse.ArgumentParser()
        action = parser.add_argument("--keys", nargs="+", choices=("a", "b"), required=True, default=["a"])
        field = describe_action(action)
        self.assertEqual(field["options"], ["a", "b"])
        self.assertEqual(field["nargs"], "+")
        self.assertNotIn("default", field)
        hidden = parser.add_argument("--hidden", default=argparse.SUPPRESS)
        self.assertNotIn("default", describe_action(hidden))
        flag = parser.add_argument("--flag", action="store_true")
        self.assertEqual(describe_action(flag)["type"], "bool")

    def test_scalar_fallback_does_not_narrow_a_real_union(self):
        parser = argparse.ArgumentParser()
        action = parser.add_argument("--value", type=Any)
        self.assertEqual(describe_action(action, fallback_type=int)["type"], "int")
        action._typehint = Union[int, str]
        self.assertEqual(describe_action(action, fallback_type=int)["type"], str(Union[int, str]))
