"""Serve the public DJ operations in one trusted environment."""

import argparse
import asyncio
import json
import os
import sys
from functools import wraps
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal


async def _execute(operation, source):
    # DJ configures global logging, stdout and the operator registry. Keep those
    # changes out of the protocol process and allow job queries during a run.
    with TemporaryDirectory() as directory:
        reply = Path(directory) / "result.json"
        process = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "data_juicer.tools.mcp_tool",
            operation,
            str(reply),
            stdin=asyncio.subprocess.PIPE,
            stdout=sys.stderr,
        )
        try:
            await process.communicate(json.dumps(source, allow_nan=False).encode())
        except asyncio.CancelledError:
            if process.returncode is None:
                process.terminate()
                await process.wait()
            raise
        try:
            result = json.loads(reply.read_text(encoding="utf-8"))
        except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
            # The worker may exit before writing a complete reply.
            result = {}
        if not result or (process.returncode and "error" not in result):
            result = {
                "stage": "worker",
                "error_type": "InvalidWorkerReply",
                "exit_code": process.returncode,
                "error": f"Recipe worker exited with code {process.returncode}. Check the server log.",
            }
        if "error" in result:
            from mcp.types import CallToolResult, TextContent

            return CallToolResult(
                isError=True,
                content=[TextContent(type="text", text=result["error"])],
                structuredContent=result,
            )
        return result


def _job_path(root, value):
    path = (root / value).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Expected a directory under the configured job root.")
    return str(path)


def _job_reader(reader, root):
    @wraps(reader)
    def read(work_dir, **kwargs):
        if kwargs.get("log_dir") is not None:
            kwargs["log_dir"] = _job_path(root, kwargs["log_dir"])
        return reader(_job_path(root, work_dir), **kwargs)

    return read


def create_mcp_server(port=8080, *, job_root="outputs"):
    """Register the public operations exposed to trusted clients."""
    from mcp.server.fastmcp import FastMCP

    import data_juicer as dj
    from data_juicer.ops._discovery import _make_search
    from data_juicer.utils.job import readers

    root = Path(job_root).resolve()
    server = FastMCP("Data-Juicer", port=int(port))
    path = os.getenv("DJ_OPS_LIST_PATH")
    allowed = None
    if path:
        names = Path(path).read_text(encoding="utf-8").splitlines()
        allowed = {name.strip() for name in names if name.strip()} & set(dj.ops.search())

    def check_source(source):
        if source.get("custom_operator_paths") or source.get("custom-operator-paths"):
            raise ValueError("Install operator plugins in the server environment.")
        if allowed is not None:
            for step in source.get("process") or []:
                if not isinstance(step, dict) or not step.keys() <= allowed:
                    raise ValueError("Recipe includes an operator outside the server's operator list.")

    @wraps(dj.ops.describe)
    def describe(name, **kwargs):
        if allowed is not None and name not in allowed:
            raise ValueError("Operator unavailable on this server.")
        return dj.ops.describe(name, **kwargs)

    server.add_tool(dj.overview, name="overview")
    server.add_tool(dj.ops.search if allowed is None else _make_search(sorted(allowed)), name="ops_search")
    server.add_tool(describe, name="ops_describe")
    server.add_tool(dj.config.list, name="config_list")
    server.add_tool(dj.config.describe, name="config_describe")

    @server.tool()
    def recipe_validate(source: dict, operation: Literal["processing", "analysis"] = "processing") -> dict[str, object]:
        """Check an inline recipe without reading a recipe file or starting a job."""
        check_source(source)
        return dj.recipe.validate(source, operation=operation)

    @server.tool()
    def recipe_dependencies(source: dict) -> dict[str, object]:
        """Inspect direct Python dependencies on this server without installing packages or running a job."""
        check_source(source)
        return dj.recipe.dependencies(source)

    async def execute(operation, source):
        check_source(source)
        source = dict(source)
        for key in ("job_id", "resume"):
            value = source.get(key)
            if value is not None and (
                not isinstance(value, str) or value in ("", ".", "..") or Path(value).name != value
            ):
                raise ValueError(f"Expected a single job name for {key}.")
        source["work_dir"] = _job_path(root, source.get("work_dir") or ".")
        if "export_path" not in source:
            job_dir = Path(source["work_dir"])
            job_id = source.get("job_id") or source.get("resume")
            if not job_dir.name.endswith("{job_id}") and job_dir.name != job_id:
                job_dir /= "{job_id}"
            source["export_path"] = str(job_dir / "processed_data.jsonl")
        source.setdefault("np", 1)
        return await _execute(operation, source)

    @server.tool()
    async def recipe_run(source: dict) -> dict[str, object]:
        """Run an inline processing recipe. On failure inspect stage and use work_dir if available."""
        return await execute("run", source)

    @server.tool()
    async def recipe_analyze(source: dict) -> dict[str, object]:
        """Analyze statistics and tags for an inline recipe. On failure inspect stage and use work_dir if available."""
        return await execute("analyze", source)

    for name in readers.__all__:
        server.add_tool(_job_reader(getattr(dj.job, name), root), name=f"job_{name}")
    return server


def main():
    parser = argparse.ArgumentParser(
        prog="dj-mcp", description="Serve DJ discovery, recipe execution and job inspection to trusted clients."
    )
    parser.add_argument("mode", nargs="?", choices=["granular-ops", "recipe-flow"], help=argparse.SUPPRESS)
    parser.add_argument("--transport", choices=["stdio", "sse", "streamable-http"], default="streamable-http")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--job-root", default="outputs", help="Base directory for job queries and work_dir.")
    args = parser.parse_args()
    os.environ["SERVER_TRANSPORT"] = args.transport

    try:
        if args.mode:
            print(f"The {args.mode} mode is deprecated. Use dj-mcp without a mode.", file=sys.stderr)
            if args.mode == "granular-ops":
                from data_juicer.tools.DJ_mcp_granular_ops import (
                    create_mcp_server as legacy_server,
                )
            else:
                from data_juicer.tools.DJ_mcp_recipe_flow import (
                    create_mcp_server as legacy_server,
                )
            server = legacy_server(port=str(args.port))
        else:
            server = create_mcp_server(port=args.port, job_root=args.job_root)
        server.run(transport=args.transport)
    except ImportError as exc:
        print(f"Install py-data-juicer[tools] to run dj-mcp. {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
