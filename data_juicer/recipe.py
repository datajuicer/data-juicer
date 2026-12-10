"""Validate, run, and analyze Data-Juicer recipes."""

import inspect
from difflib import get_close_matches
from pathlib import Path

import yaml
from jsonargparse import Namespace

from data_juicer.config.config import (
    RECIPE_GROUPS,
    build_base_parser,
    init_configs,
    init_recipe_mapping,
    resolve_recipe_config,
)
from data_juicer.core.data.config_validator import ConfigValidationError
from data_juicer.core.preflight import (
    has_class_reference,
    iter_config_fields,
    process_issues,
)


def _issue(code, path, message):
    return {"code": code, "path": path, "message": str(message)}


def _unknown(code, path, name, available):
    message = f"Unknown {code.removeprefix('unknown_')} {name!r}."
    matches = get_close_matches(str(name), available, n=1)
    if matches:
        message += f" Did you mean {matches[0]!r}?"
    return _issue(code, path, message)


def _input_issues(cfg):
    from data_juicer.core.data.data_validator import (
        DataValidationError,
        DataValidatorRegistry,
    )
    from data_juicer.core.data.dataset_builder import (
        dataset_source,
        parse_cli_datapath,
        resolve_formatter,
        resolve_loader,
        validate_dataset_config,
    )

    issues = []
    for i, item in enumerate(cfg.validators or []):
        try:
            validator = DataValidatorRegistry.resolve(item)
        except ValueError as exc:
            issues.append(_issue("unknown_validator", f"validators[{i}].type", exc))
            continue
        try:
            validator.prepare_config(item)
        except (ValueError, TypeError, DataValidationError, AttributeError) as exc:
            issues.append(_issue("invalid_parameters", f"validators[{i}]", exc))
    source = dataset_source(cfg)
    if source == "generated_dataset_config":
        try:
            cls, kwargs = resolve_formatter(cfg.generated_dataset_config)
            inspect.signature(cls.__init__).bind(None, **kwargs)
        except ValueError as exc:
            issues.append(_issue("unknown_formatter", "generated_dataset_config.type", exc))
        except TypeError as exc:
            issues.append(_issue("invalid_parameters", "generated_dataset_config", exc))
    elif source == "dataset_path":
        try:
            parse_cli_datapath(cfg.dataset_path)
        except ValueError as exc:
            issues.append(_issue("invalid_value", "dataset_path", exc))
    elif source == "dataset":
        try:
            validate_dataset_config(cfg.dataset)
        except (ConfigValidationError, TypeError) as exc:
            field = getattr(exc, "field", None)
            issues.append(_issue("invalid_dataset", f"dataset.{field}" if field else "dataset", exc))
            return issues
        for i, item in enumerate(cfg.dataset["configs"]):
            path = f"dataset.configs[{i}]"
            try:
                strategy = resolve_loader(item, cfg.executor_type)
            except ValueError as exc:
                issues.append(_issue("unsupported_dataset", path, exc))
                continue
            try:
                strategy.validate_rules(item, strategy.CONFIG_VALIDATION_RULES)
            except ConfigValidationError as exc:
                issues.append(_issue("invalid_dataset", f"{path}.{exc.field}" if exc.field else path, exc))
    return issues


def validate(data):
    """Return status and structured issues without starting a job or loading recipe plugins."""
    if not isinstance(data, dict):
        return {"status": "invalid", "issues": [_issue("invalid_type", "$", "Expected a recipe mapping.")]}
    parser = build_base_parser()
    parser.exit_on_error = False
    names = {a.dest for group in parser._action_groups if group.title in RECIPE_GROUPS for a in group._group_actions}
    document = {}
    issues = []
    process = data.get("process")
    steps = process if isinstance(process, list) else []
    reserved = {action.dest for action in parser._actions}
    used = {key for step in steps if isinstance(step, dict) for key in step if isinstance(key, str)} - reserved
    for key, value in iter_config_fields(data, names | used):
        if key not in names and key not in used:
            issues.append(_unknown("unknown_field", key, key, names))
        elif key != "process" and has_class_reference(value):
            issues.append(_issue("unresolved_class", key, "Class references require runtime resolution."))
        else:
            document[key] = value

    cfg = resolve_recipe_config(parser, document, issues=issues)
    issues.extend(issue.as_issue() for issue in process_issues(cfg.process, custom_paths=cfg.custom_operator_paths))
    issues.extend(_input_issues(cfg))
    status = "valid"
    if issues:
        status = (
            "invalid"
            if any(i["code"] not in {"unresolved_operator", "unresolved_class"} for i in issues)
            else "incomplete"
        )
    return {"status": status, "issues": issues}


def validate_file(path):
    """Read one YAML recipe. Syntax errors include one-based line and column."""
    try:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        issue = _issue("invalid_yaml", "$", exc)
        mark = getattr(exc, "problem_mark", None)
        if mark is not None:
            issue.update(line=mark.line + 1, column=mark.column + 1)
        return {"status": "invalid", "issues": [issue]}
    except (OSError, UnicodeError) as exc:
        return {"status": "invalid", "issues": [_issue("file_error", "$", exc)]}
    return validate(data)


def _execution_config(source, *, allow_auto=False):
    if isinstance(source, Namespace):
        return source  # Already initialized, e.g. by the CLI with command-line overrides.
    if isinstance(source, dict):
        return init_recipe_mapping(source, allow_auto=allow_auto)
    if isinstance(source, (str, Path)):
        return init_configs(["--config", str(source)], allow_auto=allow_auto, exit_on_error=False)
    raise TypeError("Expected a recipe mapping, file path, or initialized configuration.")


def run(source, **run_options):
    """Process a recipe from a mapping, file path, or initialized configuration."""
    from data_juicer.core.executor import ExecutorFactory

    cfg = _execution_config(source)
    executor_class = ExecutorFactory.create_executor(cfg.executor_type)
    return executor_class(cfg).run(**run_options)


def analyze(source, **run_options):
    """Analyze a recipe from a mapping, file path, or initialized configuration."""
    from data_juicer.core import Analyzer, RayAnalyzer

    cfg = _execution_config(source, allow_auto=True)
    analyzer_class = RayAnalyzer if cfg.executor_type in ("ray", "ray_partitioned") else Analyzer
    return analyzer_class(cfg).run(**run_options)
