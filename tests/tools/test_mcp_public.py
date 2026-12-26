"""Exercise the unified MCP surface through the protocol."""

import asyncio
import json
from pathlib import Path

from mcp.shared.memory import (
    create_connected_server_and_client_session as client_session,
)

import data_juicer as dj
from data_juicer.tools import mcp_server


def test_default_command(monkeypatch):
    from unittest.mock import Mock

    factory = Mock()
    monkeypatch.setattr(mcp_server, "create_mcp_server", factory)
    monkeypatch.setattr("sys.argv", ["dj-mcp"])
    mcp_server.main()
    factory.assert_called_once_with(port=8080, job_root="outputs")
    factory.return_value.run.assert_called_once_with(transport="streamable-http")


def test_tool_discovery_and_scope(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed.txt"
    allowed.write_text("text_length_filter\n")
    monkeypatch.setenv("DJ_OPS_LIST_PATH", str(allowed))
    server = mcp_server.create_mcp_server(job_root=tmp_path)
    job = tmp_path / "one"
    job.mkdir()
    (job / "events_1.jsonl").write_text('{"event_type":"job_complete","job_id":"one"}\n')
    (tmp_path / "outside").symlink_to(tmp_path.parent)

    async def check():
        async with client_session(server._mcp_server) as client:
            tools = {tool.name: tool for tool in (await client.list_tools()).tools}
            assert set(tools) == {
                "overview",
                "ops_search",
                "ops_describe",
                "config_list",
                "config_describe",
                "recipe_run",
                "recipe_validate",
                "recipe_dependencies",
                "recipe_analyze",
                "job_status",
                "job_events",
                "job_metrics",
                "job_logs",
                "job_traces",
            }
            assert tools["recipe_validate"].inputSchema["properties"]["source"]["type"] == "object"
            assert "include_common" in tools["ops_describe"].inputSchema["properties"]
            for name, args, expected in [
                ("overview", {}, dj.overview()),
                ("ops_search", {}, ["text_length_filter"]),
                ("ops_search", {"executor_type": "ray"}, ["text_length_filter"]),
                ("ops_search", {"query": "text length", "top_k": 1}, ["text_length_filter"]),
                ("ops_search", {"query": "zzzzmissing"}, []),
                (
                    "ops_describe",
                    {"name": "text_length_filter", "include_common": True},
                    dj.ops.describe("text_length_filter", include_common=True),
                ),
                ("config_list", {"group": "analysis"}, dj.config.list("analysis")),
                ("config_describe", {"key": "executor_type"}, dj.config.describe("executor_type")),
                ("recipe_validate", {"source": {"process": []}}, dj.recipe.validate({"process": []})),
                ("recipe_dependencies", {"source": {"process": []}}, dj.recipe.dependencies({"process": []})),
                ("job_status", {"work_dir": "one"}, dj.job.status(job)),
                ("job_events", {"work_dir": "one", "limit": 1}, dj.job.events(job, limit=1)),
            ]:
                result = await client.call_tool(name, args)
                assert not result.isError, (name, result.content)
                actual = result.structuredContent
                if isinstance(expected, list):
                    actual = actual["result"]
                assert actual == json.loads(json.dumps(expected)), name
            for name, args in [
                ("recipe_validate", {"source": "file.yaml"}),
                ("recipe_dependencies", {"source": "file.yaml"}),
                ("recipe_dependencies", {"source": {"custom_operator_paths": ["script.py"]}}),
                ("recipe_dependencies", {"source": {"process": [{"suffix_filter": {}}]}}),
                ("ops_describe", {"name": "suffix_filter"}),
                ("recipe_run", {"source": {"process": [{"suffix_filter": {}}]}}),
                ("job_logs", {"work_dir": "one", "log_dir": "../logs"}),
                ("job_status", {"work_dir": "outside"}),
                ("recipe_analyze", {"source": {"job_id": "../other"}}),
            ]:
                assert (await client.call_tool(name, args)).isError, name

    asyncio.run(check())


def test_recipe_exports_follow_work_dir(tmp_path, monkeypatch):
    from data_juicer.config.config import build_base_parser, resolve_recipe_config

    async def resolve(operation, source):
        cfg = resolve_recipe_config(build_base_parser(), source)
        return {"export_path": cfg.export_path}

    monkeypatch.setattr(mcp_server, "_execute", resolve)
    server = mcp_server.create_mcp_server(job_root=tmp_path)

    async def check():
        async with client_session(server._mcp_server) as client:
            for directory in ("project-a", "project-b", "project-b/{job_id}", "project-b/run1"):
                source = {"work_dir": directory, "job_id": "run1"}
                result = await client.call_tool("recipe_run", {"source": source})
                assert not result.isError, result.content
                expected = tmp_path / Path(directory).parts[0] / "run1" / "processed_data.jsonl"
                assert Path(result.structuredContent["export_path"]) == expected

            source = {"work_dir": "project-a", "export_path": str(tmp_path / "custom.jsonl")}
            result = await client.call_tool("recipe_analyze", {"source": source})
            assert not result.isError, result.content
            assert result.structuredContent["export_path"] == source["export_path"]

    asyncio.run(check())


def test_inline_recipe_returns_a_queryable_job(tmp_path, monkeypatch):
    monkeypatch.delenv("DJ_OPS_LIST_PATH", raising=False)
    dataset = tmp_path / "input.jsonl"
    dataset.write_text('{"text":"x"}\n{"text":"hello"}\n')
    server = mcp_server.create_mcp_server(job_root=tmp_path / "jobs")

    async def run():
        async with client_session(server._mcp_server) as client:
            for action in ("run", "analyze"):
                source = {
                    "dataset_path": str(dataset),
                    "process": [{"text_length_filter": {"min_len": 3}}],
                    "job_id": action,
                }
                response = await client.call_tool("recipe_" + action, {"source": source})
                assert not response.isError, response.content
                result = response.structuredContent
                assert Path(result["work_dir"]) == tmp_path / "jobs" / action
                if action == "run":
                    assert [
                        json.loads(line)["text"] for line in Path(result["export_path"]).read_text().splitlines()
                    ] == ["hello"]
                status = await client.call_tool("job_status", {"work_dir": result["work_dir"]})
                assert status.structuredContent["status"] == "completed"
                assert status.structuredContent["result"]["output_rows"] == (1 if action == "run" else 2)

    asyncio.run(run())


def test_export_path_confinement_and_none_default(tmp_path, monkeypatch):
    from data_juicer.config.config import build_base_parser, resolve_recipe_config

    called = []

    async def resolve(operation, source):
        called.append((operation, source))
        cfg = resolve_recipe_config(build_base_parser(), source)
        return {"export_path": cfg.export_path}

    monkeypatch.setattr(mcp_server, "_execute", resolve)
    (tmp_path / "outside").symlink_to(tmp_path.parent)
    server = mcp_server.create_mcp_server(job_root=tmp_path)

    rejected = [
        {"work_dir": "project-a", "export_path": "../outside.jsonl"},
        {"work_dir": "project-a", "export_path": "../../outside.jsonl"},
        {"work_dir": "project-a", "export_path": "/tmp/outside.jsonl"},
        {"work_dir": "project-a", "export_path": str(tmp_path.parent / "escape.jsonl")},
        {"work_dir": "project-a", "export_path": "outside/evil.jsonl"},
        {"work_dir": ".", "job_id": "outside", "export_path": "{job_id}/evil.jsonl"},
        {"work_dir": "project-a", "job_id": "run1", "export_path": "{job_id}/../outside.jsonl"},
        {"work_dir": "project-a", "job_id": "a.b", "export_path": "{job_id[1]}{job_id[1]}/evil.jsonl"},
        {"work_dir": "project-a", "export_path": "s3://bucket/out.jsonl"},
        {"work_dir": "project-a", "export_path": ""},
        {"work_dir": "project-a", "export_path": "   "},
        {"work_dir": "project-a", "export_path": 123},
    ]

    async def check():
        async with client_session(server._mcp_server) as client:
            for tool in ("recipe_run", "recipe_analyze"):
                for source in rejected:
                    result = await client.call_tool(tool, {"source": source})
                    assert result.isError, (tool, source, result.content)
            assert called == []

            for tool in ("recipe_run", "recipe_analyze"):
                source = {"work_dir": "project-a", "job_id": "run1", "export_path": None}
                result = await client.call_tool(tool, {"source": source})
                assert not result.isError, result.content
                assert Path(result.structuredContent["export_path"]) == (
                    tmp_path / "project-a" / "run1" / "processed_data.jsonl"
                )

            source = {"work_dir": "project-a", "export_path": "custom/out.jsonl"}
            result = await client.call_tool("recipe_run", {"source": source})
            assert not result.isError, result.content
            assert Path(result.structuredContent["export_path"]) == tmp_path / "custom" / "out.jsonl"

            source = {"work_dir": "project-a", "job_id": "run1", "export_path": "project-a/{job_id}/custom.jsonl"}
            result = await client.call_tool("recipe_run", {"source": source})
            assert not result.isError, result.content
            assert Path(result.structuredContent["export_path"]) == tmp_path / "project-a" / "run1" / "custom.jsonl"

            source = {"work_dir": "project-a", "export_path": "project-a/{job_id}/custom.jsonl"}
            result = await client.call_tool("recipe_run", {"source": source})
            assert not result.isError, result.content
            resolved = Path(result.structuredContent["export_path"])
            assert resolved.is_relative_to(tmp_path / "project-a")
            assert resolved.name == "custom.jsonl"
            assert "{job_id}" not in str(resolved)

            source = {"work_dir": "project-b/{job_id}", "job_id": "run1", "export_path": "{work_dir}/custom.jsonl"}
            result = await client.call_tool("recipe_run", {"source": source})
            assert not result.isError, result.content
            assert Path(result.structuredContent["export_path"]) == tmp_path / "project-b" / "run1" / "custom.jsonl"

    asyncio.run(check())


def test_process_allowlist_and_type_checks(tmp_path, monkeypatch):
    allowed = tmp_path / "allowed.txt"
    allowed.write_text("text_length_filter\n")
    monkeypatch.setenv("DJ_OPS_LIST_PATH", str(allowed))
    called = []

    async def fail_if_called(operation, source):
        called.append((operation, source))
        raise AssertionError("_execute should not be called")

    monkeypatch.setattr(mcp_server, "_execute", fail_if_called)
    server = mcp_server.create_mcp_server(job_root=tmp_path)

    bad_sources = [
        {"process": "foo"},
        {"process": ""},
        {"process": {}},
        {"process": {"text_length_filter": {}}},
        {"process": 123},
        {"process": [{}]},
        {"process": [{"text_length_filter": {}, "suffix_filter": {}}]},
        {"process": ["text_length_filter"]},
    ]
    tools = ("recipe_validate", "recipe_dependencies", "recipe_run", "recipe_analyze")

    async def check_with_allowlist():
        async with client_session(server._mcp_server) as client:
            for tool in tools:
                for source in bad_sources:
                    result = await client.call_tool(tool, {"source": source})
                    assert result.isError, (tool, source, result.content)
            for tool in ("recipe_validate", "recipe_dependencies"):
                for source in ({"process": [{"text_length_filter": {}}]}, {"process": []}, {}):
                    result = await client.call_tool(tool, {"source": source})
                    assert not result.isError, (tool, source, result.content)
            result = await client.call_tool("recipe_validate", {"source": {"process": None}})
            assert not result.isError, result.content
            assert called == []

    asyncio.run(check_with_allowlist())

    monkeypatch.delenv("DJ_OPS_LIST_PATH", raising=False)
    unrestricted_server = mcp_server.create_mcp_server(job_root=tmp_path)

    async def check_without_allowlist():
        async with client_session(unrestricted_server._mcp_server) as client:
            for tool in tools:
                for source in ({"process": "foo"}, {"process": {}}):
                    result = await client.call_tool(tool, {"source": source})
                    assert result.isError, (tool, source, result.content)
            assert called == []

    asyncio.run(check_without_allowlist())
