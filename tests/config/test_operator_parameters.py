import unittest
from argparse import ArgumentError

from jsonargparse import ArgumentParser

from data_juicer.config.operator_parameters import (
    add_operator_arguments,
    describe_operator_parameters,
    operator_scalar_type,
    operator_schema,
)
from data_juicer.ops.base_op import OP


class OperatorParametersTest(unittest.TestCase):
    def test_step_defaults_relax_only_their_own_required_arguments(self):
        class Reader:
            def __init__(self, path: str):
                pass

        parser = ArgumentParser(exit_on_error=False)
        add_operator_arguments(parser, "step", Reader)
        add_operator_arguments(parser, "overrides", Reader, step_defaults=True)
        with self.assertRaisesRegex(ArgumentError, "step.path"):
            parser.parse_object({"overrides": {"path": "input"}})
        cfg = parser.parse_object({"step": {"path": "input"}})
        self.assertEqual(cfg.step.path, "input")

    def test_extract_schema_is_required_only_on_the_effective_step(self):
        from data_juicer.ops.mapper.llm_extract_mapper import OP_NAME, LLMExtractMapper

        field = describe_operator_parameters(OP_NAME, LLMExtractMapper)["output_schema"]
        self.assertTrue(field["required"])
        self.assertNotIn("default", field)

        parser = ArgumentParser(exit_on_error=False)
        add_operator_arguments(parser, OP_NAME, LLMExtractMapper, step_defaults=True)
        cfg = parser.parse_object({OP_NAME: {"input_keys": ["body"]}})
        self.assertEqual(cfg[OP_NAME].input_keys, ["body"])

    def test_schema_fills_missing_base_fields_without_replacing_explicit_ones(self):
        class Reader:
            _BASE_PARAMS = {"limit": (int, 10), "enabled": (bool, False), "columns": (list, [])}

            def __init__(self, limit: float = 0.5, **kwargs):
                pass

        parser, actions = operator_schema("reader", Reader)
        self.assertEqual(set(actions), {"limit", "enabled", "columns"})
        cfg = parser.parse_args(["--reader.enabled=true"])
        self.assertIs(cfg.reader.enabled, True)
        self.assertEqual(cfg.reader.limit, 0.5)
        self.assertIs(operator_scalar_type(Reader, "limit", actions["limit"]), float)
        self.assertIsNone(operator_scalar_type(Reader, "columns", actions["columns"]))

    def test_selector_options_are_isolated_from_operator_metadata(self):
        class Splitter:
            _extra_params_by_value = {"mode": {"fixed": ["size"], "auto": []}, "unknown": {}}

            def __init__(self, mode: str = "auto"):
                pass

        fields = describe_operator_parameters("splitter", Splitter)
        self.assertEqual(list(fields), ["mode"])
        self.assertEqual(fields["mode"]["options"], ["fixed", "auto"])
        fields["mode"]["extra_params_by_value"]["fixed"].append("other")
        self.assertEqual(Splitter._extra_params_by_value["mode"]["fixed"], ["size"])

    def test_common_descriptions_do_not_share_cached_fields(self):
        fields = describe_operator_parameters("op", OP, include_common=True)
        fields["text_key"]["default"] = "changed"
        fresh = describe_operator_parameters("op", OP, include_common=True)
        self.assertEqual(fresh["text_key"]["default"], OP._BASE_PARAMS["text_key"][1])
