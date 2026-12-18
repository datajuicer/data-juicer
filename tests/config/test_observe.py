"""The observation API reads only job artifacts, including those of a live local executor."""

import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from data_juicer import observe
from data_juicer.tools.observe import main
from data_juicer.utils.job import JobUtils, create_snapshot


def test_empty_and_missing_directories(tmp_path):
    assert observe.status(tmp_path)["status"] == "unknown"
    assert observe.events(tmp_path) == {"events": [], "cursor": None}
    assert observe.logs(tmp_path) == {"file": None, "lines": []}
    with pytest.raises(NotADirectoryError):
        observe.status(tmp_path / "missing")
    assert not list(tmp_path.iterdir())


def test_disabled_collection_never_returns_old_samples(tmp_path):
    (tmp_path / "trace").mkdir()
    (tmp_path / "trace/filter-old.jsonl").write_text('{"text":"sensitive"}\n')
    (tmp_path / "monitor").mkdir()
    (tmp_path / "monitor/monitor.json").write_text("stale")
    (tmp_path / "events_1.jsonl").write_text(
        '{"event_type":"processing_start","metadata":{"open_monitor":false,"open_tracer":false}}\n'
    )
    assert observe.metrics(tmp_path) == {"enabled": False, "scope": "host", "samples": [], "operators": []}
    assert observe.traces(tmp_path) == {"enabled": False, "traces": []}
    assert [a["kind"] for a in observe.status(tmp_path)["artifacts"]] == ["events"]


def test_metrics_fallback_then_partial_write(tmp_path, capsys):
    monitor = tmp_path / "monitor"
    monitor.mkdir()
    (monitor / "monitor.json").write_text('[{"resource":[{"CPU util.":0.1}]}]')
    assert observe.metrics(tmp_path)["samples"][0]["cpu_utilization"] == 0.1
    (monitor / "metrics.jsonl").write_bytes(
        b'{"resource":{"CPU util.":0.2}}\n'
        b'{"resource":{"CPU util.":0.0, "GPU util.":[0.0,0.5], "Used mem.":123}}\n{"resource":'
    )
    assert main(["metrics", str(tmp_path), "--limit", "1"]) == 0
    (sample,) = json.loads(capsys.readouterr().out)["samples"]
    assert sample["cpu_utilization"] == 0.0
    assert sample["gpu_utilization"] == [0.0, 0.5]
    assert sample["memory_used_mib"] == 123
    assert sample["gpu_memory_used_mib"] is None


def test_trace_kinds_exact_filter_and_limit(tmp_path, capsys):
    directory = tmp_path / "trace"
    directory.mkdir()
    (directory / "sample_trace-edit.jsonl").write_text(
        '{"original_text":"before","processed_text":"after"}\n{"partial":'
    )
    (directory / "duplicate-dedup.jsonl").write_text('{"dup1":"a","dup2":"a"}\n')
    (directory / "filter-remove.jsonl").write_text('{"text":"sensitive"}\n')
    (directory / "sample_trace-foreign.jsonl").symlink_to(directory / "filter-remove.jsonl")
    assert observe.traces(tmp_path, operator="*")["traces"] == []
    assert len(observe.traces(tmp_path, limit=1)["traces"]) == 1
    assert [e["kind"] for e in observe.traces(tmp_path)["traces"]] == ["duplicate", "filter", "mapper"]
    assert main(["traces", str(tmp_path), "--operator", "edit"]) == 0
    (trace,) = json.loads(capsys.readouterr().out)["traces"]
    assert trace["sample"]["processed_text"] == "after"
    assert "sensitive" not in json.dumps(observe.status(tmp_path))


def test_partition_progress_and_checkpoint_filter(tmp_path):
    path = tmp_path / "events_1.jsonl"
    path.write_text(
        '{"event_type":"job_start","config":{"executor_type":"ray_partitioned"},"total_partitions":3}\n'
        '{"event_type":"partition_complete","partition_id":1}\n'
        '{"event_type":"partition_complete","partition_id":1}\n'
        '{"event_type":"partition_complete","partition_id":2,"metadata":{"success":false}}\n'
        '{"event_type":"checkpoint_save","partition_id":1,"checkpoint_path":"ckpt/1","timestamp":2}\n'
        '{"event_type":"partition_start","partition_id":0}\n'
    )
    state = observe.status(tmp_path)
    assert state["partitions"] == {"total": 3, "completed": 1}
    snapshot = create_snapshot(str(tmp_path))
    assert snapshot.total_partitions == state["partitions"]["total"]
    assert snapshot.completed_partitions == state["partitions"]["completed"]
    assert snapshot.latest_checkpoint == state["latest_checkpoint"]
    monitor = JobUtils(tmp_path.name, work_dir=str(tmp_path)).calculate_overall_progress()
    assert monitor["failed_partitions"] == snapshot.failed_partitions == 1
    assert monitor["completed_partitions"] == snapshot.completed_partitions
    assert state["total_operators"] is None
    assert state["latest_checkpoint"]["partition_id"] == 1
    page = observe.events(tmp_path, kind="checkpoint")
    assert [e["event_type"] for e in page["events"]] == ["checkpoint_save"]
    assert observe.events(tmp_path, after=page["cursor"])["events"] == []


def test_incremental_read_during_append(tmp_path):
    path = tmp_path / "events_1.jsonl"
    path.write_bytes(b'{"event_type":"job_start","config":{"password":"secret"}}\n{"event_type":"op_sta')
    first = observe.events(tmp_path)
    assert first["events"] == [{"event_type": "job_start"}]
    assert observe.status(tmp_path)["status"] == "started"
    assert observe.events(tmp_path, after=first["cursor"])["events"] == []
    with path.open("ab") as stream:
        stream.write(b'rt","partition_id":2,"operation_idx":8}\n{"event_type":"job_complete"}\n')
    second = observe.events(tmp_path, after=first["cursor"], limit=1)
    assert second["events"][0]["event_type"] == "op_start"
    assert observe.events(tmp_path, after=second["cursor"]) == observe.events(tmp_path, limit=1)
    # A per-partition index says nothing about global progress.
    assert observe.status(tmp_path)["completed_operators"] is None
    (tmp_path / "events_2.jsonl").write_text('{"event_type":"job_restart"}\n')
    with pytest.raises(ValueError, match="cursor"):
        observe.events(tmp_path, after=first["cursor"])
    assert observe.status(tmp_path)["status"] == "started"


def test_corrupt_event_and_invalid_limits(tmp_path, capsys):
    (tmp_path / "events_1.jsonl").write_bytes(b"broken\n")
    assert main(["status", str(tmp_path)]) == 1
    assert "Invalid JSON" in json.loads(capsys.readouterr().err)["error"]
    with pytest.raises(ValueError, match="limit"):
        observe.events(tmp_path, limit=0)
    with pytest.raises(ValueError, match="tail"):
        observe.logs(tmp_path, tail=1001)


def test_restart_clears_previous_attempt_and_long_log_tail(tmp_path):
    events = tmp_path / "events_1.jsonl"
    events.write_bytes(
        b'{"event_type":"job_failed","error_message":"old failure"}\n' b'{"event_type":"job_restart","job_id":"job"}\n'
    )
    state = observe.status(tmp_path)
    assert state["job_id"] == "job"
    assert state["status"] == "started"
    assert state["error_message"] is None
    log = tmp_path / "logs" / "export_result_time_20261214103220.txt"
    log.parent.mkdir()
    log.write_bytes(b"noise\n" * 30000 + b"a" * 70000 + b"\nlast")
    assert observe.logs(tmp_path, tail=2)["lines"] == ["a" * 70000, "last"]


def test_tail_cursor_across_multiple_blocks(tmp_path):
    path = tmp_path / "events_1.jsonl"
    path.write_bytes(b'{"event_type":"op_start"}\n' * 5000 + b'{"event_type":"job_complete"}\n')
    page = observe.events(tmp_path, limit=2)
    assert [item["event_type"] for item in page["events"]] == ["op_start", "job_complete"]
    assert observe.events(tmp_path, after=page["cursor"])["events"] == []


@pytest.mark.parametrize("compressed", [True, False])
def test_main_log(tmp_path, compressed, capsys):
    name = "export_result.jsonl_time_20261214103220.txt"
    if compressed:
        name += ".gz"
    with (gzip.open if compressed else open)(tmp_path / name, "wt", encoding="utf-8") as stream:
        stream.write("first\n第二行\n")
    (tmp_path / "export_result.jsonl_time_20261214103220_DEBUG.txt").write_text("debug\n")
    assert main(["logs", str(tmp_path), "--log-dir", str(tmp_path), "--tail", "1"]) == 0
    assert json.loads(capsys.readouterr().out) == {"file": name, "lines": ["第二行"]}


def run_local(tmp_path, code):
    (tmp_path / "data.jsonl").write_text('{"text":"a"}\n{"text":"hello"}\n')
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[2])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    # Keep DJ's process-wide log handlers and operator registry in the child.
    program = """
from data_juicer import recipe
from data_juicer.ops.filter.text_length_filter import TextLengthFilter

config = dict(dataset_path="data.jsonl", export_path="result.jsonl", np=1, use_cache=False,
              work_dir="deep/path/jobs", job_id="trial",
              process=[{"text_length_filter": {"min_len": 2}}, {"text_length_filter": {"min_len": 6}}])
"""
    subprocess.run([sys.executable, "-c", program + code], cwd=tmp_path, env=env, check=True, timeout=120)
    return tmp_path / "deep/path/jobs/trial"


@pytest.mark.parametrize("dag", [False, True])
def test_live_cli_and_zero_rows(tmp_path, dag):
    work = run_local(
        tmp_path,
        f"""
import subprocess, sys
from pathlib import Path
config["use_dag"] = {dag}
run = TextLengthFilter.run
def inspect(self, **kwargs):
    if self.min_len == 6:
        result = subprocess.check_output([
            sys.executable, "-m", "data_juicer.tools.observe", "status", "deep/path/jobs/trial"
        ])
        Path("during.json").write_bytes(result)
    return run(self, **kwargs)
TextLengthFilter.run = inspect
recipe.run(config)
""",
    )
    during = json.loads((tmp_path / "during.json").read_bytes())
    assert during["phase"] == "processing"
    assert during["current_operator"] == "text_length_filter"
    assert (during["completed_operators"], during["total_operators"], during["remaining_samples"]) == (1, 2, 1)
    records = observe.events(work)["events"]
    assert [e["event_type"] for e in records if e["event_type"].startswith("op_")] == [
        "op_start",
        "op_complete",
        "op_start",
        "op_complete",
    ]
    steps = [e for e in records if e["event_type"] == "op_complete"]
    assert [(e["operation_idx"], e["input_rows"], e["output_rows"]) for e in steps] == [(0, 2, 1), (1, 1, 0)]
    assert all(e["duration_seconds"] >= 0 for e in steps)
    assert records[-2]["event_type"] == "export_start"
    final = observe.status(work)
    assert create_snapshot(str(work)).overall_status.value == final["status"] == "completed"
    assert final["completed_operators"] == 2
    assert final["remaining_samples"] == 0
    assert final["current_operator"] is None
    assert observe.logs(work)["lines"]


def test_skip_export_does_not_claim_an_output(tmp_path):
    work = run_local(tmp_path, "recipe.run(config, skip_export=True)")
    result = observe.status(work)
    assert result["status"] == "completed"
    assert result["output_path"] is None
    assert not (tmp_path / "result.jsonl").exists()


def test_live_host_samples_checkpoint_and_trace(tmp_path):
    work = run_local(
        tmp_path,
        """
import subprocess, sys, time
from pathlib import Path

run = TextLengthFilter.run
def inspect(self, **kwargs):
    for _ in range(200):
        path = Path("deep/path/jobs/trial/monitor/metrics.jsonl")
        if path.exists() and path.read_bytes().endswith(b"\\n"):
            break
        time.sleep(0.05)
    samples = subprocess.check_output([
        sys.executable, "-m", "data_juicer.tools.observe", "metrics", "deep/path/jobs/trial", "--limit", "1"
    ])
    Path("during.json").write_bytes(samples)
    return run(self, **kwargs)
TextLengthFilter.run = inspect
config.update(open_monitor=True, open_tracer=True, use_checkpoint=True, process=config["process"][:1])
recipe.run(config)
""",
    )
    during = json.loads((tmp_path / "during.json").read_bytes())
    assert during["scope"] == "host" and during["enabled"]
    assert during["samples"][0]["operator"] == "text_length_filter"
    assert during["operators"] == []
    assert observe.metrics(work)["operators"][0]["rows_per_second"] > 0
    assert observe.traces(work, operator="text_length_filter")["traces"][0]["sample"]["text"] == "a"
    state = observe.status(work)
    assert state["result"]["input_rows"] == 2 and state["result"]["output_rows"] == 1
    assert state["latest_checkpoint"]["event_type"] == "checkpoint_save"
    assert {"output", "statistics", "metrics", "trace", "checkpoint"} <= {a["kind"] for a in state["artifacts"]}
    assert all(Path(a["path"]).exists() for a in state["artifacts"])


def test_analysis_reports_statistics_without_filtering(tmp_path):
    pytest.importorskip("matplotlib")
    work = run_local(tmp_path, "recipe.analyze(config)")
    state = observe.status(work)
    assert state["task"] == "analyze" and state["status"] == "completed"
    assert state["completed_operators"] == 2
    assert state["result"]["input_rows"] == state["result"]["output_rows"] == 2
    assert state["output_path"] is None
    assert {"statistics", "analysis"} <= {a["kind"] for a in state["artifacts"]}
    assert len(observe.metrics(work)["operators"]) == 2


@pytest.mark.parametrize("failure", ["operator", "export"])
def test_failure_preserves_exception_and_never_reports_success(tmp_path, failure):
    work = run_local(
        tmp_path,
        f"""
from data_juicer.core.exporter import Exporter
def fail(*args, **kwargs):
    raise RuntimeError("test failure")
if "{failure}" == "operator":
    TextLengthFilter.run = fail
else:
    Exporter.export = fail
try:
    recipe.run(config)
except RuntimeError as exc:
    assert str(exc) == "test failure"
else:
    raise AssertionError("Exception swallowed")
""",
    )
    result = observe.status(work)
    assert create_snapshot(str(work)).overall_status.value == result["status"] == "failed"
    assert result["error_message"] == "test failure"
    assert result["current_operator"] is None
    assert result["completed_operators"] == (0 if failure == "operator" else 2)
    assert result.get("failed_operator") == ("text_length_filter" if failure == "operator" else None)
    assert "job_complete" not in [e["event_type"] for e in observe.events(work)["events"]]


def test_legacy_snapshot_and_live_observation_share_attempt_state(tmp_path):
    path = tmp_path / "events.jsonl"
    path.write_text(
        '{"event_type":"job_failed","error_message":"old"}\n'
        '{"event_type":"job_restart","job_id":"another"}\n'
        '{"event_type":"job_complete","job_id":"another"}'
    )
    state = observe.status(tmp_path)
    snapshot = create_snapshot(str(tmp_path))
    assert snapshot.job_id == state["job_id"] == "another"
    assert snapshot.overall_status.value == state["status"] == "completed"
    assert snapshot.error_message is state["error_message"] is None
    assert observe.events(tmp_path, limit=1)["events"][0]["event_type"] == "job_complete"
