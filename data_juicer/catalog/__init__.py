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
