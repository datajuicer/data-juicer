"""Represent parser actions as plain, JSON-serializable field descriptions."""

import argparse
import inspect
import json
from copy import deepcopy
from typing import Any


def describe_action(action, *, fallback_type=None):
    hint = getattr(action, "_typehint", None) or action.type
    if fallback_type is not None and (hint is None or hint is Any):
        hint = fallback_type
    if hint is None:
        hint = bool if isinstance(action.default, bool) else str
    result = {
        "description": action.help or "",
        "type": hint.__name__ if inspect.isclass(hint) else str(hint),
        "required": action.required,
    }
    if action.nargs in ("+", "*"):
        result["nargs"] = action.nargs
    if action.choices is not None:
        result["options"] = [*action.choices]
    if not action.required and action.default != argparse.SUPPRESS:
        try:
            json.dumps(action.default, allow_nan=False)
        except (TypeError, ValueError):
            result["dynamic_default"] = True
        else:
            result["default"] = deepcopy(action.default)
    return result
