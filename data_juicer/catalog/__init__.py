"""Discover recipe fields and registered operators without starting a job."""

from . import global_config, operators


def overview():
    """Return entry points and example queries for interactive discovery."""
    return {
        "usage": (
            "Start with tasks to find a command and its config groups. "
            "Use catalog.global_config.list(group) to find recipe fields. "
            "Call catalog.global_config.describe(key) for field details. If it returns option_keys, "
            "pass one of those keys to the same method to explore the options. "
            "To find an operator, use catalog.operators.search(query), then catalog.operators.describe(name) "
            "to inspect its parameters. See catalog.operators.common_parameters() for shared fields."
        ),
        "tasks": {
            "process": {
                "description": "Apply the operators in a recipe and export the processed dataset.",
                "python": "recipe.run(source)",
                "command": "dj-process --config recipe.yaml",
                "config_groups": ["input", "pipeline", "output"],
            },
            "analyze": {
                "description": "Inspect dataset statistics. Use --auto to start from a dataset or --config to use a recipe.",
                "python": "recipe.analyze(source)",
                "command": "dj-analyze --auto --dataset_path input.jsonl",
                "config_groups": ["input", "analysis"],
            },
        },
        "observation": {
            "directory": "Use the resolved work_dir including job_id. For a fresh local job, set both explicitly.",
            "status": "observe.status(work_dir) gives the last recorded state, result, checkpoint and artifacts.",
            "events": "observe.events(work_dir, limit=20) returns events and a cursor for after=cursor.",
            "logs": "observe.logs(work_dir, tail=50) reads the main log. Pass log_dir for a custom event_log_dir.",
            "metrics": "observe.metrics(work_dir, limit=20) reads timings. Set open_monitor for host samples.",
            "traces": "observe.traces(work_dir, operator=name, limit=10) reads sensitive samples from open_tracer.",
            "config_group": "observability",
            "collection_flags": {
                "events": "event_logging.enabled",
                "host_samples": "open_monitor",
                "traces": "open_tracer",
            },
            "command": "dj-observe {status,events,logs,metrics,traces} WORK_DIR",
        },
        "groups": global_config.groups(),
        "examples": [
            'catalog.global_config.list("input")',
            'catalog.global_config.describe("dataset")',
            'catalog.global_config.describe("dataset.configs[].type")',
            'catalog.global_config.describe("validators[].type")',
            'catalog.operators.search("text length", op_type="filter")',
            'catalog.operators.search("^video_", mode="regex", fields=["name"])',
            "catalog.operators.common_parameters()",
            'catalog.operators.describe("text_length_filter")',
        ],
    }
