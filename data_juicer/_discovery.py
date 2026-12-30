"""Discover Data-Juicer entry points and recipe declarations without starting a job."""

import inspect
from importlib import metadata
from pathlib import Path

import data_juicer as dj
from data_juicer.utils.parameter_description import describe_parameters


def _commands():
    # Prefer this checkout's declarations when a different release is installed.
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    if project.is_file():
        import tomli

        with project.open("rb") as stream:
            config = tomli.load(stream).get("project", {})
        if config.get("name") == "py-data-juicer":
            return config["scripts"]
    try:
        entries = metadata.distribution("py-data-juicer").entry_points
    except metadata.PackageNotFoundError:
        return {}
    return {entry.name: entry.value for entry in entries if entry.group == "console_scripts"}


def overview(module):
    if module is None:
        root = Path(__file__).resolve().parents[1]
        result = {
            "version": dj.__version__,
            "usage": "Pass a module name to overview for signatures, parameters and examples.",
            "modules": {
                "ops": "Find operators with search() and inspect one with describe(name).",
                "config": "List recipe fields with list(group) and follow option_keys with describe(key).",
                "recipe": "Validate recipes, inspect or install dependencies, process data or analyze statistics and tags.",
                "job": "Read status, events, logs, metrics and traces from a job directory.",
            },
            "commands": _commands(),
            "related": {
                "in_memory": "data_juicer.core.NestedDataset.from_list(rows).process(operators)",
                "reports": "data_juicer.analysis",
                "downloads": [
                    "data_juicer.download.arxiv.download_arxiv",
                    "data_juicer.download.wikipedia.download_wikipedia",
                ],
                "threshold_tuning": "data_juicer.tools.hpo",
                "quality_models": "data_juicer.tools.quality_classifier",
            },
        }
        # Source-only applications are not installed by the Python wheel.
        if (root / "hatch_build.py").is_file():
            apps = [path for path in ("app.py", "service.py") if (root / path).is_file()]
            result["source_tools"] = apps + sorted(
                readme.parent.relative_to(root).as_posix()
                for pattern in ("tools/*/README.md", "tools/*/*/README.md")
                for readme in root.glob(pattern)
            )
        return result
    if module not in dj._MODULES:
        raise ValueError(f"Unknown module {module!r}. Choose from {', '.join(dj._MODULES)}.")
    namespace = getattr(dj, module)
    functions = {}
    for name in namespace.__all__:
        fn = getattr(namespace, name)
        if inspect.isfunction(fn):
            functions[name] = {
                "signature": f"dj.{module}.{name}{inspect.signature(fn)}",
                "description": inspect.getdoc(fn) or "",
                "parameters": describe_parameters(fn),
            }
    detail = {"module": module, "functions": functions}
    if module == "ops":
        detail["example"] = 'dj.ops.describe("text_length_filter", include_common=True)'
        detail["plugin_entry_point"] = namespace.OP_PLUGIN_ENTRY_POINT_GROUP
    elif module == "config":
        from data_juicer.config.config import RECIPE_GROUPS

        detail["groups"] = list(RECIPE_GROUPS)
        detail["example"] = 'dj.config.describe("executor_type")["details"]'
    elif module == "recipe":
        from data_juicer.analysis import __all__ as reports

        detail["report_classes"] = [f"data_juicer.analysis.{name}" for name in reports]
        detail["auto_analysis"] = "dj-analyze --auto --dataset_path PATH --auto_num N"
        detail["install_dependencies"] = "dj-install --config recipe.yaml"
        detail["example"] = 'dj.recipe.validate({"process": [{"text_length_filter": {"min_len": 10}}]})'
    elif module == "job":
        detail["collection_flags"] = {
            "events": "event_logging.enabled",
            "host_samples": "open_monitor",
            "traces": "open_tracer",
        }
        detail["example"] = 'dj.job.status("outputs/my-job")'
    return detail
