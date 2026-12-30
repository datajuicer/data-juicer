"""Represent parser actions as plain, JSON-serializable field descriptions."""

import argparse
import inspect
import json
from copy import deepcopy
from typing import Any, get_args

from docstring_parser import parse


def type_name(hint):
    if isinstance(hint, tuple):
        return " | ".join(type_name(item) for item in hint)
    return hint.__name__ if inspect.isclass(hint) else str(hint)


def _set_default(field, value):
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        field["dynamic_default"] = True
    else:
        field["default"] = deepcopy(value)


def describe_parameters(func):
    """Describe keyword arguments without constructing the component."""
    descriptions = {p.arg_name: p.description or "" for p in parse(inspect.getdoc(func) or "").params}
    fields = {}
    for key, param in inspect.signature(func).parameters.items():
        if key == "self" or param.kind not in (param.POSITIONAL_OR_KEYWORD, param.KEYWORD_ONLY):
            continue
        required = param.default is param.empty
        hint = param.annotation
        if hint is param.empty:
            hint = Any if required or param.default is None else type(param.default)
        field = {"type": type_name(hint), "required": required, "description": descriptions.get(key, "")}
        if not required:
            _set_default(field, param.default)
        fields[key] = field
    return fields


def describe_action(action, *, fallback_type=None):
    hint = getattr(action, "_typehint", None) or action.type
    # jsonargparse may combine a typed inherited kwarg with its Untyped marker.
    # Keep the scalar used by preflight without narrowing genuine unions.
    args = get_args(hint)
    inferred = fallback_type in args and len(args) == 2 and any(type(t).__name__ == "UntypedType" for t in args)
    if fallback_type is not None and (hint is None or hint is Any or inferred):
        hint = fallback_type
    if hint is None:
        hint = bool if isinstance(action.default, bool) else str
    result = {
        "description": action.help or "",
        "type": type_name(hint),
        "required": action.required,
    }
    if action.nargs in ("+", "*"):
        result["nargs"] = action.nargs
    if action.choices is not None:
        result["options"] = [*action.choices]
    if not action.required and action.default != argparse.SUPPRESS:
        _set_default(result, action.default)
    return result
