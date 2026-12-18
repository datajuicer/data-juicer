"""Parity between MCP's wire format and the Python recipe API."""

import json

import pytest
import yaml

from data_juicer import catalog, recipe
from data_juicer.tools import DJ_mcp_recipe_flow as mcp


def test_mcp_config_preserves_legacy_names_and_registry_details():
    schema = mcp.get_global_config_schema()
    assert set(catalog.global_config.list()) <= schema.keys()
    assert schema["custom-operator-paths"] == schema["custom_operator_paths"]
    assert schema["executor_type"]["choices"] == catalog.global_config.describe("executor_type")["options"]
    assert schema["validators"]["details"] == catalog.global_config.describe("validators[].type")["options"]
    strategies = mcp.get_dataset_load_strategies()
    hf = strategies["default/remote/huggingface"]
    assert hf["field_types"]["path"] == "str"
    assert hf["implemented"] and not strategies["ray/remote/huggingface"]["implemented"]
    json.dumps([schema, strategies], allow_nan=False)


def test_mcp_search_respects_candidates_and_retains_text_mode(monkeypatch):
    name = "text_length_filter"
    monkeypatch.setattr(mcp, "ops_list", [name])
    result = mcp.search_ops(op_type="filter")
    assert list(result) == [name]
    assert isinstance(result[name], str)
    assert mcp.search_ops(".*", search_mode="regex", include_details=True) == {
        name: catalog.operators.describe(name, include_common=True)
    }
    monkeypatch.setattr(mcp, "ops_list", [])
    assert mcp.search_ops() == {}


@pytest.mark.parametrize("operation", ["process", "analyze"])
def test_cli_mapping_and_mcp_share_backend_and_step_defaults(tmp_path, monkeypatch, operation):
    from data_juicer.core import RayAnalyzer
    from data_juicer.core.executor import PartitionedRayExecutor
    from data_juicer.utils.constant import RAY_JOB_ENV_VAR
    from tools import analyze_data, process_data

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(RAY_JOB_ENV_VAR, "0")
    monkeypatch.setenv("SERVER_TRANSPORT", "stdio")
    name = "text_length_filter"
    source = {
        "work_dir": str(tmp_path),
        "dataset_path": "input.jsonl",
        "executor_type": "ray_partitioned",
        "export_path": "output.jsonl",
        "np": 1,
        name: {"min_len": 5},
        "process": [{name: {}}, {name: {"min_len": 7}}],
    }
    backend, entry, cli, tool = (
        (RayAnalyzer, recipe.analyze, analyze_data, mcp.analyze_dataset)
        if operation == "analyze"
        else (PartitionedRayExecutor, recipe.run, process_data, mcp.run_data_recipe)
    )
    calls = []

    def record(self, cfg):
        calls.append((cfg.executor_type, cfg.np, [op[name]["min_len"] for op in cfg.process]))

    monkeypatch.setattr(backend, "__init__", record)
    monkeypatch.setattr(backend, "run", lambda self: None)
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(source))
    entry(source)
    monkeypatch.setattr("sys.argv", ["dj-" + operation, "--config", str(path)])
    cli.main()
    response = tool(process=source["process"], extra_config=source)
    assert "error" not in response.lower()
    assert calls == [("ray_partitioned", 1, [5, 7])] * 3
