"""Discover Data-Juicer entry points and recipe declarations without starting a job."""

import inspect
from importlib import metadata
from pathlib import Path

from data_juicer.utils.parameter_description import describe_parameters

from . import global_config, operators


def _commands():
    # Prefer this checkout's declarations when a different release is installed.
    project = Path(__file__).resolve().parents[2] / "pyproject.toml"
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


def _describe_functions(functions):
    return {
        func.__name__: {
            "python": f"{func.__module__}.{func.__name__}{inspect.signature(func)}",
            "description": inspect.getdoc(func) or "",
            "parameters": describe_parameters(func),
        }
        for func in functions
    }


def overview():
    """List Python operations, CLI commands, and the configuration groups available here."""
    from data_juicer import observe, recipe
    from data_juicer.utils.job import create_snapshot, list_running_jobs
    from data_juicer.utils.job.monitor import show_job_progress
    from data_juicer.utils.job.stopper import stop_job

    tasks = _describe_functions(getattr(recipe, name) for name in recipe.__all__)
    tasks["process"] = tasks.pop("run")
    commands = _commands()
    for task, info in tasks.items():
        if f"dj-{task}" in commands:
            info["command"] = f"dj-{task} --config recipe.yaml"
    return {
        "usage": (
            "Use catalog.global_config.list(group) and describe(key) for recipe fields. "
            "Follow option_keys with describe(key). Inspect executor_type for backend run options. "
            "Use catalog.operators.search() to enumerate operators and describe(name, include_common=True) "
            "for their full parameters and capabilities."
        ),
        "discovery": {
            "global_config": _describe_functions((global_config.list, global_config.describe)),
            "operators": _describe_functions((operators.search, operators.describe)),
        },
        "groups": list(global_config._groups()),
        "commands": commands,
        "tasks": tasks,
        "observation": _describe_functions(getattr(observe, name) for name in observe.__all__),
        "collection_flags": {
            "events": "event_logging.enabled",
            "host_samples": "open_monitor",
            "traces": "open_tracer",
        },
        "jobs": _describe_functions((list_running_jobs, create_snapshot, show_job_progress, stop_job)),
    }
