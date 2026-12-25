"""
Preflight checks for Data-Juicer pipelines.

Two-stage validation that catches configuration errors before expensive
computation begins:

1. pre_instantiation_check: validates op names, param names, param types
   (runs before load_ops)
2. post_instantiation_check: validates schema compatibility, environment
   readiness (runs after load_ops, before dataset.process)
"""

import argparse
from copy import deepcopy
from difflib import get_close_matches
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set

from jsonargparse import Namespace
from loguru import logger

from data_juicer.ops.base_op import OP, OPERATORS

if TYPE_CHECKING:
    from data_juicer.core.data.schema import Schema

# ---------------------------------------------------------------------------
# Error classes
# ---------------------------------------------------------------------------


class PreflightError:
    """A preflight diagnostic with its location and severity."""

    def __init__(self, op_name: str, message: str, suggestions=None, *, code=None, path=None, severity="error"):
        self.op_name = op_name
        self.message = message
        self.suggestions = suggestions or []
        self.code = code
        self.path = path
        self.severity = severity

    def as_issue(self):
        issue = {"code": self.code, "path": self.path, "message": self.message}
        if self.severity == "warning":
            issue["severity"] = "warning"
            if self.suggestions:
                issue["suggestions"] = self.suggestions
                issue["message"] += f" Similar declared names: {', '.join(self.suggestions)}."
        elif self.suggestions:
            issue["message"] += f" Did you mean {self.suggestions[0]!r}?"
        return issue

    def __str__(self):
        s = f"[{self.path or self.op_name}] {self.message}"
        if self.suggestions:
            s += f" (did you mean: {', '.join(self.suggestions)}?)"
        return s


class PipelineConfigError(Exception):
    """Raised when pre-instantiation checks find errors."""

    def __init__(self, errors: List[PreflightError]):
        self.errors = errors
        lines = ["Pipeline configuration errors detected:"]
        for e in errors:
            lines.append(f"  ✗ {e}")
        lines.append(f"\n{len(errors)} error(s) found. Fix the config and retry.")
        lines.append("Set 'strict_preflight: false' in config to skip preflight checks.")
        super().__init__("\n".join(lines))


class PipelineRuntimeError(Exception):
    """Raised when post-instantiation checks find errors."""

    def __init__(self, errors: List[PreflightError]):
        self.errors = errors
        lines = ["Pipeline runtime preflight errors detected:"]
        for e in errors:
            lines.append(f"  ✗ {e}")
        lines.append(f"\n{len(errors)} error(s) found. Fix the config and retry.")
        lines.append("Set 'strict_preflight: false' in config to skip preflight checks.")
        super().__init__("\n".join(lines))


# ---------------------------------------------------------------------------
# Pre-instantiation check
# ---------------------------------------------------------------------------


def iter_config_fields(mapping, names, prefix=""):
    for name, value in mapping.items():
        key = f"{prefix}.{name}" if prefix else str(name)
        if key not in names and isinstance(value, dict) and any(k.startswith(key + ".") for k in names):
            yield from iter_config_fields(value, names, key)
        else:
            yield key, value


def has_class_reference(value):
    if isinstance(value, dict):
        return "class_path" in value or any(has_class_reference(v) for v in value.values())
    if isinstance(value, list):
        return any(has_class_reference(v) for v in value)
    return False


def _validate_value(parser, action, value, scalar):
    """Keep native scalar types and use the declared parser action for composite types and ranges."""
    if hasattr(action, "extra_params_by_value") and value not in action.choices:
        raise ValueError(f"Expected one of {list(action.choices)}, got {value!r}.")
    if value is None:
        return
    hint = getattr(action, "_typehint", None) or action.type
    if scalar is int and isinstance(value, float) and value.is_integer():
        value = int(value)
    if scalar is not None:
        types = (float, int) if scalar is float else scalar
        if not isinstance(value, types) or (scalar in (float, int) and isinstance(value, bool)):
            raise ValueError(f"Expected {scalar.__name__}, got {type(value).__name__}.")
        if hint is scalar or hint is Any:
            return
    field = Namespace()
    field[action.dest] = deepcopy(value)
    parser.validate(field, skip_required=True, skip_none=False)


def _executor_issue(op, name, executor_type, *, path=None):
    modes = getattr(op, "_supported_exec_modes", None)
    if not executor_type or modes is None or executor_type in modes:
        return None
    return PreflightError(
        name,
        f"Operator '{name}' does not support executor mode '{executor_type}'. Supported modes: {modes}",
        code="unsupported_executor",
        path=path,
    )


def process_issues(
    process, *, custom_paths=None, overrides=None, resolve_classes=False, analysis=False, executor_type=None
):
    """Check one effective process list. No operators or plugins are instantiated."""
    from data_juicer.config.operator_parameters import (
        operator_scalar_type,
        operator_schema,
    )

    if process is None:
        return []
    if not isinstance(process, list):
        return [
            PreflightError("__config__", "Expected a list of operator mappings.", code="invalid_type", path="process")
        ]
    issues = []
    schemas = {}
    for index, step in enumerate(process):
        path = f"process[{index}]"
        if not isinstance(step, dict) or len(step) != 1 or not isinstance(next(iter(step)), str):
            issues.append(
                PreflightError(
                    "__config__", "Expected one operator name mapped to its parameters.", code="invalid_step", path=path
                )
            )
            continue
        name, params = next(iter(step.items()))
        path += "." + name
        cls = OPERATORS.get(name)
        if cls is None:
            code = "unresolved_operator" if custom_paths else "unknown_operator"
            suggestions = [] if custom_paths else get_close_matches(name, OPERATORS.modules, n=3)
            issues.append(PreflightError(name, f"Unknown operator {name!r}.", suggestions, code=code, path=path))
            continue
        selected = True
        if analysis:
            from data_juicer.ops.base_op import produces_meta, produces_stats

            selected = produces_stats(cls) or produces_meta(cls)
            if not selected:
                issues.append(
                    PreflightError(
                        name,
                        f"{name} does not declare statistics or tagging metadata for analysis.",
                        code="analysis_operator_skipped",
                        path=path,
                        severity="warning",
                    )
                )
        if selected:
            issue = _executor_issue(cls, name, executor_type, path=path)
            if issue:
                issues.append(issue)
        if params is None:
            params = {}
        if not isinstance(params, dict):
            issues.append(
                PreflightError(name, "Expected an operator parameter mapping.", code="invalid_type", path=path)
            )
            continue
        inherited = (overrides or {}).get(name)
        if inherited is not None:
            if isinstance(inherited, dict):
                params = {**inherited, **params}
            else:
                issues.append(
                    PreflightError(name, "Expected an operator parameter mapping.", code="invalid_type", path=name)
                )
        if name not in schemas:
            schemas[name] = operator_schema(name, cls)
        parser, actions = schemas[name]
        fields = dict(iter_config_fields(params, actions))
        extra_keys = set()
        for selector, action in actions.items():
            if hasattr(action, "extra_params_by_value"):
                selected = fields.get(selector, action.default)
                if isinstance(selected, str):
                    extra_keys.update(action.extra_params_by_value.get(selected, ()))
        for key, value in fields.items():
            dest = f"{path}.{key}"
            if key not in actions:
                if key in extra_keys:
                    continue
                issues.append(
                    PreflightError(
                        name,
                        f"Unrecognized parameter {key!r}. It will be passed to the operator unchanged. "
                        "If the operator ignores it, the job may succeed using a default or inherited value "
                        "and produce unexpected results. Check the spelling unless this is an intentional extension.",
                        get_close_matches(key, actions, n=2),
                        code="unrecognized_parameter",
                        path=dest,
                        severity="warning",
                    )
                )
                continue
            if value is None and actions[key].required:
                continue  # Report nulls alongside missing parameters below.
            scalar = operator_scalar_type(cls, key, actions[key])
            if not resolve_classes and scalar is None and has_class_reference(value):
                issues.append(
                    PreflightError(
                        name, "Class references require runtime resolution.", code="unresolved_class", path=dest
                    )
                )
            else:
                try:
                    _validate_value(parser, actions[key], value, scalar)
                    # Only pure, operator-declared checks. Never instantiate an operator for validation.
                    validator = getattr(cls, "_parameter_validators", {}).get(key)
                    if validator is not None:
                        validator(value)
                except (TypeError, ValueError, argparse.ArgumentError) as exc:
                    issues.append(PreflightError(name, str(exc), code="invalid_value", path=dest))
        for key, action in actions.items():
            if action.required and (key not in fields or fields[key] is None):
                issues.append(
                    PreflightError(name, "Required operator parameter.", code="missing_parameter", path=f"{path}.{key}")
                )
    return issues


def pre_instantiation_check(process_list: List[Dict], *, executor_type=None, analysis=False) -> None:
    """Log non-blocking diagnostics and raise collected errors before loading operators."""
    errors = []
    for issue in process_issues(process_list, resolve_classes=True, executor_type=executor_type, analysis=analysis):
        if issue.severity == "warning":
            logger.warning("[{}] {}", issue.path, issue.as_issue()["message"])
        else:
            errors.append(issue)
    if errors:
        raise PipelineConfigError(errors)


# ---------------------------------------------------------------------------
# Post-instantiation check
# ---------------------------------------------------------------------------


def _has_available_column(column: Any, available_columns: Set[str]) -> bool:
    """Return whether ``column`` or its top-level dotted root exists in ``available_columns``."""
    if column in available_columns:
        return True
    if isinstance(column, str) and "." in column:
        root = column.split(".", 1)[0]
        return bool(root) and root in available_columns
    return False


def _record_output_columns(op: OP, available_columns: Set[str]) -> None:
    """Add an operator's declared ``_output_columns`` (and dotted roots) to ``available_columns``."""
    output_columns = getattr(op, "_output_columns", None)
    if not output_columns:
        return
    if isinstance(output_columns, str):
        output_columns = (output_columns,)
    try:
        iterator = iter(output_columns)
    except TypeError:
        return
    for col in iterator:
        if not isinstance(col, str):
            continue
        col = col.strip()
        if not col:
            continue
        available_columns.add(col)
        if "." in col:
            root = col.split(".", 1)[0]
            if root:
                available_columns.add(root)


def post_instantiation_check(
    ops: List[OP],
    dataset_schema: "Schema",
    cfg: Optional[Any] = None,
) -> None:
    """
    Validate pipeline state after operator instantiation.

    Checks:
    - Each op's text_key exists in the dataset schema or upstream-produced columns (non-default only, supporting dotted nested keys)
    - Op type is supported by the configured executor (Ray mode restrictions)
    - Export path accessibility (if cfg provided)

    Args:
        ops: list of instantiated OP objects
        dataset_schema: Schema object from the dataset
        cfg: optional global config namespace

    Raises:
        PipelineRuntimeError: if any errors are found
    """
    errors: List[PreflightError] = []
    schema_columns = set(dataset_schema.columns) if dataset_schema else set()
    available_columns = set(schema_columns)

    # Determine executor type for compatibility checks
    executor_type = getattr(cfg, "executor_type", "default") if cfg else "default"

    for op in ops:
        op_display_name = op._name or type(op).__name__

        # Check: text_key exists in schema — only when user explicitly set
        # a non-default text_key (meaning they expect that column to exist).
        # Default text_key may not be needed by multimedia ops.
        op_base_params = type(op)._BASE_PARAMS if hasattr(type(op), "_BASE_PARAMS") else OP._BASE_PARAMS
        default_text_key = op_base_params.get("text_key", (str, "text"))[1]
        if (
            schema_columns
            and op.text_key != default_text_key
            and not _has_available_column(op.text_key, available_columns)
        ):
            errors.append(
                PreflightError(
                    op_display_name,
                    f"text_key '{op.text_key}' not found in available columns: {sorted(available_columns)}",
                )
            )

        # Check: op type is supported by the current executor mode
        issue = _executor_issue(op, op_display_name, executor_type)
        if issue:
            errors.append(issue)

        _record_output_columns(op, available_columns)

    # Check config-level constraints
    if cfg:
        errors.extend(_check_export_path(cfg))

    if errors:
        raise PipelineRuntimeError(errors)


def _check_export_path(cfg) -> List[PreflightError]:
    """Check export path accessibility (local paths only)."""
    import os
    from urllib.parse import urlparse

    errors = []
    export_path = getattr(cfg, "export_path", None)
    if not export_path:
        return errors

    scheme = urlparse(export_path).scheme.lower()
    if scheme in ("s3", "hdfs", "oss"):
        # Remote paths: rely on the SDK's credential provider chain at export
        # time. Preflight cannot reliably detect all valid auth mechanisms
        # (IAM roles, Web Identity, shared credential files, etc.)
        pass
    else:
        # Local path: check parent directory is writable
        export_dir = os.path.dirname(os.path.abspath(export_path))
        if os.path.exists(export_dir) and not os.access(export_dir, os.W_OK):
            errors.append(
                PreflightError(
                    "__config__",
                    f"Export directory '{export_dir}' is not writable",
                )
            )

    return errors
