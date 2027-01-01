"""Operator parameter declarations shared by configuration parsing and discovery."""

from copy import deepcopy
from functools import lru_cache
from typing import Any

from docstring_parser import parse
from jsonargparse import ArgumentParser

from data_juicer.utils.parameter_description import describe_action


def add_operator_arguments(parser, name, cls, *, step_defaults=False):
    """Declare an operator on a parser and return its parameter destinations."""
    keys = parser.add_class_arguments(cls, nested_key=name, fail_untyped=False, instantiate=False)
    # 4.40 tracks required destinations on the parser; newer versions use the action.
    # Top-level overrides are optional, even when the effective step requires the field.
    required = getattr(parser, "required_args", set())
    for action in parser._actions:
        if action.dest in keys:
            action.required = not step_defaults and (action.required or action.dest in required)
    if step_defaults:
        required.difference_update(keys)
    return keys


@lru_cache(maxsize=1)
def _base_help():
    from data_juicer.ops.base_op import OP

    return {param.arg_name: param.description or "" for param in parse(OP.__init__.__doc__).params}


def operator_schema(name, cls):
    """Build an isolated parser and index its declared actions by recipe parameter name."""
    parser = ArgumentParser(exit_on_error=False)
    keys = add_operator_arguments(parser, name, cls)
    # Some base fields are read via kwargs subscripts, which jsonargparse does not infer.
    for key, (hint, default) in getattr(cls, "_BASE_PARAMS", {}).items():
        dest = f"{name}.{key}"
        if dest not in keys:
            parser.add_argument(f"--{dest}", type=hint or Any, default=default, help=_base_help().get(key, ""))
            keys.append(dest)
    actions = {a.dest[len(name) + 1 :]: a for a in parser._actions if a.dest in keys}
    # Some parameters have defaults for YAML parsing but are required on the effective step.
    for key in getattr(cls, "_required_params", ()):
        actions[key].required = True
    for selector, variants in getattr(cls, "_extra_params_by_value", {}).items():
        if selector in actions:
            actions[selector].extra_params_by_value = variants
            actions[selector].choices = tuple(variants)
    return parser, actions


def operator_scalar_type(cls, key, action):
    """Resolve the scalar constraint shared by discovery and preflight, including inherited kwargs."""
    hint = getattr(action, "_typehint", None) or action.type
    scalars = (int, str, bool, float)
    if hint in scalars:
        return hint
    if hint == (int | float):
        # Step values reach operators unchanged. Reject strings the parser would coerce to numbers.
        return float
    inherited = getattr(cls, "_BASE_PARAMS", {}).get(key, (None, None))[0]
    return inherited if inherited in scalars else None


def _describe_parameter(cls, key, action):
    field = describe_action(action, fallback_type=operator_scalar_type(cls, key, action))
    if hasattr(action, "extra_params_by_value"):
        field["extra_params_by_value"] = {value: list(keys) for value, keys in action.extra_params_by_value.items()}
    return field


@lru_cache(maxsize=1)
def _common_details():
    from data_juicer.ops.base_op import OP

    _, actions = operator_schema("op", OP)
    base = {key: _describe_parameter(OP, key, actions[key]) for key in OP._BASE_PARAMS}
    common = deepcopy(base)
    for key, (hint, default) in OP._BASE_PARAMS.items():
        if hint is not None:
            common[key]["type"] = hint.__name__
        if not common[key].get("dynamic_default"):
            common[key]["default"] = default
    return base, common


def describe_operator_parameters(name, cls, *, include_common=False):
    """Describe an operator's declared fields, expanding shared parameters on request."""
    from data_juicer.ops.base_op import OP

    _, actions = operator_schema(name, cls)
    base, common = _common_details() if issubclass(cls, OP) else ({}, {})
    parameters = {}
    for key, action in actions.items():
        field = _describe_parameter(cls, key, action)
        if key in base and field == base[key]:
            if include_common:
                parameters[key] = deepcopy(common[key])
        else:
            parameters[key] = field
    return parameters
