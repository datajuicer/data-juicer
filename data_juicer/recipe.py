"""Validate, run, and analyze Data-Juicer recipes."""

from pathlib import Path

import yaml
from jsonargparse import Namespace

from data_juicer.config.config import (
    build_base_parser,
    init_configs,
    init_recipe_mapping,
    resolve_recipe_config,
)
from data_juicer.core.data.dataset_builder import resolve_dataset_input
from data_juicer.core.preflight import process_issues


def _issue(code, path, message):
    return {"code": code, "path": path, "message": str(message)}


def validate(data):
    """Return status and structured issues without starting a job or loading recipe plugins."""
    if not isinstance(data, dict):
        return {"status": "invalid", "issues": [_issue("invalid_type", "$", "Expected a recipe mapping.")]}
    parser = build_base_parser()
    parser.exit_on_error = False
    issues = []
    cfg = resolve_recipe_config(parser, data, issues=issues)
    issues.extend(issue.as_issue() for issue in process_issues(cfg.process, custom_paths=cfg.custom_operator_paths))
    resolve_dataset_input(cfg, cfg.executor_type, issues=issues)
    status = "valid"
    blocking = [issue for issue in issues if issue.get("severity") != "warning"]
    if blocking:
        status = (
            "invalid"
            if any(i["code"] not in {"unresolved_operator", "unresolved_class"} for i in blocking)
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
