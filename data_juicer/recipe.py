"""Validate, run, and analyze Data-Juicer recipes."""

from pathlib import Path
from typing import Literal

import yaml
from jsonargparse import Namespace

from data_juicer.config.config import (
    build_base_parser,
    init_configs,
    init_recipe_mapping,
    resolve_recipe_config,
)
from data_juicer.config.recipe_dependencies import dependencies, install
from data_juicer.core.data.dataset_builder import data_backend, resolve_dataset_input
from data_juicer.core.preflight import process_issues

__all__ = ["validate", "dependencies", "install", "run", "analyze"]


def _issue(code, path, message):
    return {"code": code, "path": path, "message": str(message)}


def validate(
    source: dict | str | Path,
    *,
    operation: Literal["processing", "analysis"] = "processing",
    input_columns: list[list[str]] | None = None,
    include_details: bool = False,
) -> dict[str, object]:
    """Check a recipe mapping or YAML path without initializing a job. YAML locations are one-based.

    input_columns contains sampled column names per input, in binding order. Empty lists
    mean unknown. Missing columns are advisory. include_details reports export settings.
    """
    if operation not in ("processing", "analysis"):
        raise ValueError("operation must be 'processing' or 'analysis'")
    data = source
    if isinstance(source, (str, Path)):
        try:
            data = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            issue = _issue("invalid_yaml", "$", exc)
            mark = getattr(exc, "problem_mark", None)
            if mark is not None:
                issue.update(line=mark.line + 1, column=mark.column + 1)
            return {"status": "invalid", "issues": [issue]}
        except (OSError, UnicodeError) as exc:
            return {"status": "invalid", "issues": [_issue("file_error", "$", exc)]}
    if not isinstance(data, dict):
        return {"status": "invalid", "issues": [_issue("invalid_type", "$", "Expected a recipe mapping.")]}
    parser = build_base_parser()
    parser.exit_on_error = False
    issues = []
    cfg = resolve_recipe_config(parser, data, issues=issues)
    issues.extend(
        issue.as_issue()
        for issue in process_issues(
            cfg.process,
            custom_paths=cfg.custom_operator_paths,
            analysis=operation == "analysis",
            executor_type=cfg.executor_type,
        )
    )
    resolve_dataset_input(cfg, cfg.executor_type, issues=issues)
    if operation == "processing" and not any(
        i["path"] in {"executor_type", "export_path", "export_type"} for i in issues
    ):
        from data_juicer.core import Exporter, RayExporter

        backend = data_backend(cfg.executor_type)
        exporter = RayExporter if backend == "ray" else Exporter
        if not cfg.export_path:
            issues.append(_issue("invalid_value", "export_path", "Expected a non-empty output path."))
        else:
            try:
                exporter.resolve_format(cfg.export_path, cfg.export_type)
            except (ValueError, NotImplementedError):
                # The resolved path can contain the MCP server's working directory.
                field = "export_type" if cfg.export_type is not None else "export_path"
                formats = RayExporter._SUPPORTED_FORMATS if backend == "ray" else Exporter._router()
                message = f"Set export_type to one of {sorted(formats)} for the {backend} backend."
                issues.append(_issue("invalid_export_format", field, message))
    status = "valid"
    blocking = [issue for issue in issues if issue.get("severity") != "warning"]
    if blocking:
        status = (
            "invalid"
            if any(i["code"] not in {"unresolved_operator", "unresolved_class"} for i in blocking)
            else "incomplete"
        )
    keys = getattr(cfg, "text_keys", [])
    if isinstance(keys, str):
        keys = [keys]
    for index, columns in enumerate(input_columns or []):
        if not columns or not isinstance(keys, list):
            continue
        observed = set(columns)
        missing = [k for k in keys if isinstance(k, str) and k not in observed and k.split(".")[0] not in observed]
        if missing:
            issues.append(
                {
                    "code": "text_keys_not_observed",
                    "severity": "warning",
                    "path": f"input_columns[{index}]",
                    "message": f"Sample lacks {missing[:4]!r}. Check text_keys. For non-text data, text_keys: [] "
                    "skips text-column validation.",
                }
            )
    result = {"status": status, "issues": issues}
    if include_details and operation == "processing" and status != "invalid":
        result["export"] = {
            "keep_stats_in_res_ds": cfg.keep_stats_in_res_ds,
            "keep_hashes_in_res_ds": cfg.keep_hashes_in_res_ds,
            "note": (
                "Configured to retain computed statistics."
                if cfg.keep_stats_in_res_ds
                else "Set keep_stats_in_res_ds=true to retain computed statistics in exported rows."
            ),
        }
    return result


def _execution_config(source, *, allow_auto=False):
    if isinstance(source, Namespace):
        return source  # Already initialized, e.g. by the CLI with command-line overrides.
    if isinstance(source, dict):
        return init_recipe_mapping(source, allow_auto=allow_auto)
    if isinstance(source, (str, Path)):
        return init_configs(["--config", str(source)], allow_auto=allow_auto, exit_on_error=False)
    raise TypeError("Expected a recipe mapping, file path, or initialized configuration.")


def run(source: dict | str | Path | Namespace, **run_options):
    """Process a recipe from a mapping, file path, or initialized configuration.

    Return the executor result (normally a dataset for local processing).
    Query dj.job.status separately with the resolved work directory including the job ID.
    """
    from data_juicer.core.executor import ExecutorFactory

    cfg = _execution_config(source)
    executor_class = ExecutorFactory.create_executor(cfg.executor_type)
    return executor_class(cfg).run(**run_options)


def analyze(source: dict | str | Path | Namespace, **run_options):
    """Analyze filter statistics and tagging metadata. The CLI also accepts --auto --dataset_path PATH."""
    cfg = _execution_config(source, allow_auto=True)
    return _analyzer_class(cfg.executor_type)(cfg).run(**run_options)


def _analyzer_class(executor_type):
    from data_juicer.core import Analyzer, RayAnalyzer

    return RayAnalyzer if data_backend(executor_type) == "ray" else Analyzer
