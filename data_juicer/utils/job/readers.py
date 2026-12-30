"""Read a DJ job directory without loading a recipe, starting an executor or checking process liveness."""

import gzip
import json
from collections import deque
from itertools import islice
from pathlib import Path

from data_juicer.utils.job.common import (
    _find_latest_events_file_in_dir,
    _json_lines,
    _records,
)
from data_juicer.utils.job.snapshot import ProcessingSnapshotAnalyzer, ProcessingStatus

__all__ = ["status", "events", "logs", "metrics", "traces"]


def _event_path(root):
    if not root.is_dir():
        raise NotADirectoryError(f"No such directory: {root}")
    return _find_latest_events_file_in_dir(root)


def _latest(directory, pattern):
    if not directory.is_dir():
        raise NotADirectoryError(f"No such directory: {directory}")
    files = (p for p in directory.glob(pattern) if not p.is_symlink() and p.is_file())
    return max(files, key=lambda p: (p.stat().st_mtime_ns, p.name), default=None)


def _tail_offset(path, count):
    """Find a line boundary near EOF without scanning an entire active log on every poll."""
    with path.open("rb") as stream:
        pos = stream.seek(0, 2)
        while pos and count >= 0:
            size = min(pos, 65536)
            pos -= size
            stream.seek(pos)
            block = stream.read(size)
            count -= block.count(b"\n")
        if pos:
            pos += block.index(b"\n") + 1
        return pos


def _settings(path):
    if path:
        first = next(_records(path), (0, {}))[1]
        if first.get("event_type") == "processing_start":
            return first.get("metadata") or {}
    return {}


def _public_event(record):
    # Raw DJ events can include complete dataset configurations and plugin arguments.
    keys = (
        "event_type",
        "job_id",
        "timestamp",
        "partition_id",
        "operation_name",
        "operation_idx",
        "status",
        "error_message",
        "checkpoint_path",
        "input_rows",
        "output_rows",
    )
    event = {key: record[key] for key in keys if key in record}
    if "duration" in record:
        event["duration_seconds"] = record["duration"]
    metadata = record.get("metadata") or {}
    for key in ("total_operators", "input_rows", "output_rows", "duration_seconds", "output_path"):
        if key in metadata:
            event[key] = metadata[key]
    return event


def events(
    work_dir: str | Path, *, limit: int = 20, after: str | None = None, kind: str | None = None
) -> dict[str, object]:
    """Tail the newest event stream, or read forward from a previous response's opaque cursor."""
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    path = _event_path(Path(work_dir))
    offset = 0
    if after is not None:
        name, _, position = after.rpartition(":")
        if not path or name != path.name or not position.isdecimal() or int(position) > path.stat().st_size:
            raise ValueError("Invalid or stale event cursor. Read again without 'after'.")
        offset = int(position)
    if path is None:
        return {"events": [], "cursor": None}

    if after is None and not kind:
        offset = _tail_offset(path, limit)
    items = deque(maxlen=limit)
    for offset, record in _records(path, offset):
        event_type = record["event_type"]
        if kind and event_type != kind and not event_type.startswith(kind + "_"):
            continue
        items.append(_public_event(record))
        if after is not None and len(items) == limit:
            break
    return {"events": list(items), "cursor": f"{path.name}:{offset}"}


def _trace_files(root):
    directory = root / "trace"
    if directory.is_symlink():
        return
    for path in sorted(directory.glob("*.jsonl")):
        prefix, _, operator = path.stem.partition("-")
        if prefix in ("sample_trace", "mapper", "filter", "duplicate") and operator:
            if not path.is_symlink() and path.is_file():
                yield path, prefix, operator


def _resource_file(root, enabled):
    directory = root / "monitor"
    if enabled is False or directory.is_symlink():
        return None
    # Old jobs only have a final report. Never reuse that report while a new stream is starting.
    names = ("metrics.jsonl",) if enabled else ("metrics.jsonl", "monitor.json")
    for name in names:
        path = directory / name
        if not path.is_symlink() and path.is_file():
            return path


def traces(work_dir: str | Path, *, operator: str | None = None, limit: int = 10) -> dict[str, object]:
    """Read up to limit raw sample changes or duplicate pairs. Trace data may be sensitive."""
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    root = Path(work_dir)
    enabled = _settings(_event_path(root)).get("open_tracer")
    items = []
    if enabled is not False:
        for path, prefix, name in _trace_files(root):
            enabled = True
            if operator is not None and name != operator:
                continue
            for _, sample in islice(_json_lines(path), limit - len(items)):
                kind = prefix
                if prefix == "sample_trace":
                    kind = "mapper" if "original_text" in sample and "processed_text" in sample else "filter"
                items.append({"operator": name, "kind": kind, "sample": sample})
            if len(items) == limit:
                break
    return {"enabled": enabled, "traces": items}


def _sample(record):
    raw = record.get("resource")
    if not isinstance(raw, dict):
        raise ValueError("Invalid resource sample")
    return {
        "timestamp": raw.get("timestamp"),
        "operator": record.get("operation_name"),
        "operation_idx": record.get("operation_idx"),
        "cpu_count": raw.get("CPU count"),
        "cpu_utilization": raw.get("CPU util."),
        "memory_utilization": raw.get("Mem. util."),
        "memory_used_mib": raw.get("Used mem."),
        "memory_available_mib": raw.get("Available mem."),
        "memory_total_mib": raw.get("Total mem."),
        "gpu_utilization": raw.get("GPU util."),
        "gpu_memory_used_mib": raw.get("GPU used mem."),
        "gpu_memory_total_mib": raw.get("GPU total mem."),
        "gpu_memory_free_mib": raw.get("GPU free mem."),
    }


def metrics(work_dir: str | Path, *, limit: int = 20) -> dict[str, object]:
    """Recent host samples and local operator performance. Utilization is a fraction, memory is in MiB."""
    if not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")
    root = Path(work_dir)
    path = _event_path(root)
    enabled = _settings(path).get("open_monitor")
    source = _resource_file(root, enabled)
    samples = deque(maxlen=limit)
    if source:
        enabled = True
        if source.suffix == ".jsonl":
            for _, record in _json_lines(source, _tail_offset(source, limit)):
                samples.append(_sample(record))
        else:
            report = json.loads(source.read_bytes())
            if not isinstance(report, list):
                raise ValueError("Expected a list of operators in monitor.json")
            for idx, step in enumerate(report):
                if not isinstance(step, dict) or not isinstance(step.get("resource"), list):
                    raise ValueError(f"Invalid resource data for operator {idx} in monitor.json")
                for raw in step["resource"]:
                    samples.append(
                        _sample({"operation_idx": idx, "resource": raw, "operation_name": step.get("operation_name")})
                    )
    operators = deque(maxlen=limit)
    if path:
        for _, event in _records(path):
            meta = event.get("metadata") or {}
            if event["event_type"] in ("processing_start", "job_restart"):
                operators.clear()
            if event["event_type"] == "op_complete" and "total_operators" in meta:
                duration = meta.get("duration_seconds")
                rows = meta.get("input_rows")
                operators.append(
                    {
                        "operator": event["operation_name"],
                        "operation_idx": event["operation_idx"],
                        "duration_seconds": duration,
                        "input_rows": rows,
                        "output_rows": meta.get("output_rows"),
                        "rows_per_second": rows / duration if rows is not None and duration and duration > 0 else None,
                    }
                )
    return {"enabled": enabled, "scope": "host", "samples": list(samples), "operators": list(operators)}


def status(work_dir: str | Path) -> dict[str, object]:
    """Last recorded execution state. A started job can be stale. Only local steps have global progress."""
    root = Path(work_dir)
    if not root.is_dir():
        raise NotADirectoryError(f"No such directory: {root}")
    analyzer = ProcessingSnapshotAnalyzer(root)
    path = analyzer.events_file
    settings = _settings(path)
    records = (event for _, event in _records(path)) if path else ()
    snapshot = analyzer._snapshot_from_events(records)
    status_name = {
        ProcessingStatus.NOT_STARTED: "unknown",
        ProcessingStatus.IN_PROGRESS: "started",
    }.get(snapshot.overall_status, snapshot.overall_status.value)
    result = {
        "job_id": snapshot.job_id if path else None,
        "status": status_name,
        "phase": snapshot.phase,
        "updated_at": snapshot.updated_at,
        "current_operator": None,
        "last_completed_operator": None,
        "completed_operators": None,
        "total_operators": None,
        "remaining_samples": None,
        "failed_operator": None,
        **snapshot.local_progress,
        "error_message": snapshot.error_message,
        "output_path": snapshot.output_path,
        "task": snapshot.task,
        "result": None,
        "latest_checkpoint": snapshot.latest_checkpoint,
        "artifacts": [],
        "partitions": None,
    }
    if snapshot.planned_partitions is not None:
        result["partitions"] = {"total": snapshot.total_partitions, "completed": snapshot.completed_partitions}
    if snapshot.result is not None:
        result["result"] = {
            "input_rows": snapshot.result.get("input_rows"),
            "output_rows": snapshot.result.get("output_rows"),
            "duration_seconds": snapshot.total_duration,
            "output_path": snapshot.output_path,
        }
        result["artifacts"] = list(snapshot.result.get("artifacts", []))
    artifacts = result["artifacts"]
    if path:
        artifacts.append({"kind": "events", "path": str(path.absolute())})
    log_dir = root / "logs"
    if log_dir.is_dir() and not log_dir.is_symlink():
        log = _latest(log_dir, "export_*_time_*[0-9].txt*")
        if log:
            artifacts.append({"kind": "log", "path": str(log.absolute())})
    resource = _resource_file(root, settings.get("open_monitor"))
    if resource:
        artifacts.append({"kind": "metrics", "path": str(resource.absolute())})
    if settings.get("open_tracer") is not False:
        for file, _, operator in _trace_files(root):
            artifacts.append({"kind": "trace", "operator": operator, "path": str(file.absolute())})
    if result["latest_checkpoint"]:
        artifacts.append({"kind": "checkpoint", "path": result["latest_checkpoint"]["path"]})
    return result


def logs(work_dir: str | Path, *, tail: int = 50, log_dir: str | Path | None = None) -> dict[str, object]:
    """Return the last lines of the most recent main log, including Loguru's compressed files."""
    if not 1 <= tail <= 1000:
        raise ValueError("tail must be between 1 and 1000")
    directory = Path(log_dir) if log_dir is not None else Path(work_dir) / "logs"
    if log_dir is None and not directory.exists():
        if not Path(work_dir).is_dir():
            raise NotADirectoryError(f"No such directory: {work_dir}")
        return {"file": None, "lines": []}
    path = _latest(directory, "export_*_time_*[0-9].txt*")
    if path is None:
        return {"file": None, "lines": []}
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8", errors="replace") as stream:
            lines = [line.rstrip("\n") for line in deque(stream, maxlen=tail)]
    else:
        with path.open("rb") as stream:
            stream.seek(_tail_offset(path, tail))
            lines = stream.read().decode("utf-8", errors="replace").splitlines()[-tail:]
    return {"file": path.name, "lines": lines}
