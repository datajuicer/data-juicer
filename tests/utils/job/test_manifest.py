"""Tests for data_juicer.utils.job.manifest and redacted op_start observation."""

import json
import os
import subprocess
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from data_juicer.core.data.dj_dataset import (
    NestedDataset,
    _accepts_op_args,
    _extract_op_args,
)
from data_juicer.core.executor.event_logging_mixin import EventType
from data_juicer.core.executor.local_observation import LocalObservationMixin
from data_juicer.utils.job.manifest import (
    REDACTED_VALUE,
    manifest,
    redact_config,
    strip_work_dir,
)


class _DummyEnum(Enum):
    MODE = "fast"


class _DummyNamespace:
    def as_dict(self):
        return {"api_key": "ns-secret", "max_tokens": 512}


class _Observer(LocalObservationMixin):
    executor_type = "default"

    def __init__(self, work_dir):
        self.work_dir = work_dir
        self.cfg = SimpleNamespace(job_id="obs-test", open_monitor=False, open_tracer=False)
        LocalObservationMixin.__init__(self)


def _write_events(root: Path, records: list[dict], filename: str = "events_20261226_000000_000001.jsonl") -> Path:
    path = root / filename
    path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    return path


def test_redact_config_masks_secrets_preserves_nlp_keys_and_is_json_safe():
    payload = {
        "api_key": "sk-123",
        "openai_api_key": "sk-456",
        "aws_access_key_id": "AKIAEXAMPLE",
        "aws_secret_access_key": "super-secret",
        "aws_session_token": "sess-tok",
        "hf_token": "hf_secret",
        "token": "raw-tok",
        "export_aws_credentials": True,
        "password": "pw",
        "credentials": {"k": "v"},
        "encryption_key_path": "/keys/fernet.key",
        "headers": {"Authorization": "Bearer abc", "X-Auth-Token": "xyz", "Accept": "application/json"},
        "endpoint": "https://user:pass@example.com/v1",
        "nested": [{"min_len": 10, "api_token": "nest-tok", "bos_token": "<s>", "eos_token": "</s>"}],
        "empty_credentials": {},
        "null_token": None,
        # Non-secret NLP keys and auth-prefix words must remain intact.
        "max_tokens": 1024,
        "min_tokens": 4,
        "tokenizer": "gpt2",
        "pad_token": "<pad>",
        "author": "alice",
        # Non-JSON-native values must serialize cleanly with allow_nan=False.
        "path": Path("/tmp/a.jsonl"),
        "tags": {"b", "a"},
        "mode": _DummyEnum.MODE,
        "ns": _DummyNamespace(),
        "blob": b"hello",
        "inf": float("inf"),
        "nan": float("nan"),
    }

    redacted = redact_config(payload)
    json.dumps(redacted, allow_nan=False)

    for key in (
        "api_key",
        "openai_api_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "hf_token",
        "token",
        "export_aws_credentials",
        "password",
        "credentials",
        "encryption_key_path",
    ):
        assert redacted[key] == REDACTED_VALUE, key

    assert redacted["headers"] == {
        "Authorization": REDACTED_VALUE,
        "X-Auth-Token": REDACTED_VALUE,
        "Accept": "application/json",
    }
    assert redacted["endpoint"] == "https://[REDACTED]@example.com/v1"
    assert redacted["nested"] == [{"min_len": 10, "api_token": REDACTED_VALUE, "bos_token": "<s>", "eos_token": "</s>"}]
    assert redacted["empty_credentials"] == {}
    assert redacted["null_token"] is None
    assert redacted["max_tokens"] == 1024
    assert redacted["min_tokens"] == 4
    assert redacted["tokenizer"] == "gpt2"
    assert redacted["pad_token"] == "<pad>"
    assert redacted["author"] == "alice"
    assert redacted["path"] == "/tmp/a.jsonl"
    assert redacted["tags"] == ["a", "b"]
    assert redacted["mode"] == "fast"
    assert redacted["ns"] == {"api_key": REDACTED_VALUE, "max_tokens": 512}
    assert redacted["blob"] == "<bytes len=5>"
    assert redacted["inf"] == "inf"
    assert redacted["nan"] == "nan"


def test_strip_work_dir_makes_recipe_fingerprints_independent(tmp_path):
    job_a = tmp_path / "job_a"
    job_b = tmp_path / "job_b"
    job_a.mkdir()
    job_b.mkdir()

    cfg_base = {"dataset_path": "in.jsonl", "process": [{"text_length_filter": {"min_len": 10}}]}
    (job_a / "metadata").mkdir()
    (job_b / "metadata").mkdir()
    (job_a / "metadata" / "recipe.json").write_text(json.dumps({**cfg_base, "work_dir": str(job_a)}))
    (job_b / "metadata" / "recipe.json").write_text(json.dumps({**cfg_base, "work_dir": str(job_b)}))

    assert strip_work_dir({"work_dir": "x", "nested": {"work_dir": "y", "k": 1}}) == {"nested": {"k": 1}}
    ma = manifest(job_a)
    mb = manifest(job_b)
    assert ma["recipe"]["fingerprint"] == mb["recipe"]["fingerprint"]
    assert ma["recipe"]["process_fingerprint"] == mb["recipe"]["process_fingerprint"]


def test_recipe_source_precedence_and_cli_redaction(tmp_path):
    # 4. Fallback to events:job_start when no backup files exist
    _write_events(
        tmp_path,
        [
            {
                "event_type": "job_start",
                "job_id": "j1",
                "config": {"executor_type": "ray", "api_key": "ev-secret", "process": [{"op_e": {"x": 1}}]},
            }
        ],
    )
    assert manifest(tmp_path)["recipe"]["source"] == "events:job_start"
    assert manifest(tmp_path)["recipe"]["config"]["api_key"] == REDACTED_VALUE

    # 3. YAML + cli.yaml overrides events:job_start
    (tmp_path / "pipeline.yaml").write_text(
        yaml.safe_dump({"dataset_path": "d.jsonl", "api_key": "yaml-secret", "process": [{"op_y": {"y": 2}}]})
    )
    (tmp_path / "cli.yaml").write_text(
        yaml.safe_dump({"arguments": ["--api_key", "cli-secret", "--token=inline-tok", "--np", "2"]})
    )
    m_yaml = manifest(tmp_path)
    assert m_yaml["recipe"]["source"] == "pipeline.yaml"
    assert m_yaml["recipe"]["config"]["api_key"] == REDACTED_VALUE
    assert m_yaml["recipe"]["cli_arguments"] == [
        "--api_key",
        REDACTED_VALUE,
        f"--token={REDACTED_VALUE}",
        "--np",
        "2",
    ]

    # 2. Legacy job_dj_config_*.json overrides YAML
    (tmp_path / "job_dj_config_001.json").write_text(json.dumps({"process": [{"op_l": {"l": 3}}]}))
    assert manifest(tmp_path)["recipe"]["source"] == "job_dj_config_001.json"

    # 1. metadata/recipe.json wins over everything (even with no job_summary.json)
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "recipe.json").write_text(json.dumps({"process": [{"op_m": {"m": 4}}]}))
    m_top = manifest(tmp_path)
    assert m_top["recipe"]["source"] == "metadata/recipe.json"
    assert m_top["recipe"]["process"][0]["operation_name"] == "op_m"
    assert not (tmp_path / "job_summary.json").exists()


def test_operator_args_sources_ray_dag_fallback_and_restart(tmp_path):
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "recipe.json").write_text(
        json.dumps(
            {
                "executor_type": "ray",
                "dataset_path": "s3://bucket/in.jsonl",
                "export_path": "s3://bucket/out.jsonl",
                "process": [
                    {"text_length_filter": {"min_len": 50}},
                    {"clean_email_mapper": {"repl": "#"}},
                ],
            }
        )
    )
    _write_events(
        tmp_path,
        [
            {"event_type": "job_start", "job_id": "old"},
            {"event_type": "op_start", "operation_name": "stale_op", "operation_idx": 0, "op_args": {"z": 9}},
            {"event_type": "job_failed", "error_message": "boom"},
            {
                "event_type": "job_restart",
                "job_id": "ray-run",
            },
            {
                "event_type": "job_start",
                "job_id": "ray-run",
                "config": {"executor_type": "ray", "dag_node_count": 2, "dag_edge_count": 1},
            },
            # Ray DAG-only op_args must be ignored and fall back to recipe_backup.
            {
                "event_type": "op_start",
                "operation_name": "text_length_filter",
                "operation_idx": 0,
                "partition_id": 0,
                "op_args": {"dag_node_id": "n0"},
                "timestamp": 10.0,
            },
            {
                "event_type": "op_start",
                "operation_name": "clean_email_mapper",
                "operation_idx": 1,
                "partition_id": 0,
                "op_args": {"repl": "@", "api_key": "secret"},
                "timestamp": 10.0,
            },
            {
                "event_type": "op_start",
                "operation_name": "mystery_op",
                "operation_idx": 2,
                "partition_id": 0,
                "op_args": {},
                "timestamp": 10.0,
            },
            {
                "event_type": "op_complete",
                "operation_name": "text_length_filter",
                "operation_idx": 0,
                "partition_id": 0,
                "metadata": {"duration_seconds": 1.5, "input_rows": 10},
                "timestamp": 11.5,
            },
            {
                "event_type": "op_complete",
                "operation_name": "clean_email_mapper",
                "operation_idx": 1,
                "partition_id": 0,
                "metadata": {"duration_seconds": 1.5, "output_rows": 6},
                "timestamp": 13.0,
            },
            {
                "event_type": "job_complete",
                "job_id": "ray-run",
                "output_path": "s3://bucket/out.jsonl",
                "duration": 3.0,
            },
        ],
    )

    m = manifest(tmp_path, hash_outputs=True, hash_media=True)
    json.dumps(m, allow_nan=False)
    assert m["job_id"] == "ray-run"
    assert m["status"] == "completed"
    assert m["environment"]["executor_type"] == "ray"
    assert m["environment"]["dag_summary"] == {"total_nodes": 2, "total_edges": 1, "parallel_groups": None}
    assert [op["operation_name"] for op in m["operators"]] == [
        "text_length_filter",
        "clean_email_mapper",
        "mystery_op",
    ]
    assert m["operators"][0]["args_source"] == "recipe_backup"
    assert m["operators"][0]["op_args"] == {"min_len": 50}
    assert m["operators"][0]["output_rows"] is None
    assert m["operators"][1]["args_source"] == "event"
    assert m["operators"][1]["op_args"] == {"repl": "@", "api_key": REDACTED_VALUE}
    assert m["operators"][2]["args_source"] == "unavailable"
    assert m["operators"][2]["op_args"] == {}
    assert m["output"]["content_digest"]["status"] == "remote"
    assert m["output"]["content_digest"]["reason"] == "remote_output_unreadable"
    assert m["output"]["media_digest"]["status"] == "remote"


def test_skip_export_does_not_claim_recipe_export_path(tmp_path):
    stale_out = tmp_path / "out.jsonl"
    stale_out.write_text('{"text":"old"}\n')
    (tmp_path / "metadata").mkdir()
    (tmp_path / "metadata" / "recipe.json").write_text(json.dumps({"export_path": str(stale_out), "process": []}))
    _write_events(
        tmp_path,
        [
            {"event_type": "processing_start", "metadata": {"task": "process", "open_monitor": False}},
            {"event_type": "job_complete", "metadata": {"duration_seconds": 0.1, "result": {"output_rows": 1}}},
        ],
    )
    m = manifest(tmp_path)
    assert m["output"]["output_path"] is None
    assert m["output"]["artifacts"] == []


@pytest.mark.parametrize("fmt", ["jsonl", "json", "sharded_jsonl", "parquet"])
def test_hash_outputs_and_media_formats(tmp_path, fmt):
    media = tmp_path / "media" / "clip.mp4"
    media.parent.mkdir()
    media.write_bytes(b"video-bytes-v1")
    rows = [
        {"id": 1, "text": "alpha", "videos": ["media/clip.mp4"]},
        {"id": 2, "text": "beta", "videos": ["media/clip.mp4"]},
    ]

    artifacts = []
    out_path = None
    if fmt == "jsonl":
        p = tmp_path / "out.jsonl"
        p.write_text("".join(json.dumps(r) + "\n" for r in rows))
        out_path = str(p)
    elif fmt == "json":
        p = tmp_path / "out.json"
        p.write_text(json.dumps(rows))
        out_path = str(p)
    elif fmt == "sharded_jsonl":
        s0 = tmp_path / "out-00-of-02.jsonl"
        s1 = tmp_path / "out-01-of-02.jsonl"
        s0.write_text(json.dumps(rows[0]) + "\n")
        s1.write_text(json.dumps(rows[1]) + "\n")
        artifacts = [{"kind": "output", "path": str(s0)}, {"kind": "output", "path": str(s1)}]
    else:
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        p = tmp_path / "out.parquet"
        pq.write_table(pa.Table.from_pylist(rows), p)
        out_path = str(p)

    _write_events(
        tmp_path,
        [
            {"event_type": "processing_start", "metadata": {"task": "process"}},
            {
                "event_type": "job_complete",
                "output_path": out_path,
                "metadata": {"duration_seconds": 0.2, "result": {"artifacts": artifacts}},
            },
        ],
    )

    m = manifest(tmp_path, hash_outputs=True, hash_media=True)
    digest = m["output"]["content_digest"]
    media_digest = m["output"]["media_digest"]
    assert digest["status"] == "ok"
    assert digest["row_count"] == 2
    assert len(digest["order_sensitive_sha256"]) == 64
    assert len(digest["multiset_sha256"]) == 64
    assert media_digest["status"] == "ok"
    assert media_digest["unique_ref_count"] == 1
    assert media_digest["total_ref_count"] == 2
    assert media_digest["hashed_count"] == 1
    assert media_digest["combined_sha256"] is not None

    if fmt == "jsonl":
        reordered = tmp_path / "reordered"
        reordered.mkdir()
        (reordered / "media").mkdir()
        (reordered / "media" / "clip.mp4").write_bytes(b"video-bytes-v1")
        out_r = reordered / "out.jsonl"
        out_r.write_text("".join(json.dumps(r) + "\n" for r in reversed(rows)))
        _write_events(
            reordered,
            [
                {"event_type": "processing_start", "metadata": {"task": "process"}},
                {"event_type": "job_complete", "output_path": str(out_r), "metadata": {"duration_seconds": 0.2}},
            ],
        )
        m2 = manifest(reordered, hash_outputs=True)
        d2 = m2["output"]["content_digest"]
        assert d2["multiset_sha256"] == digest["multiset_sha256"]
        assert d2["order_sensitive_sha256"] != digest["order_sensitive_sha256"]


def test_import_isolation_and_overview_json_serializable():
    env = os.environ.copy()
    root = str(Path(__file__).resolve().parents[3])
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [root, env.get("PYTHONPATH")]))
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import json
import sys
import data_juicer as dj

assert callable(dj.job.manifest)
assert callable(dj.job.compare)
detail = dj.overview("job")
assert {"manifest", "compare"} <= detail["functions"].keys()
json.dumps(detail, allow_nan=False)
for forbidden in ("data_juicer.ops", "data_juicer.recipe", "ray", "mcp"):
    assert forbidden not in sys.modules, f"{forbidden} unexpectedly imported"
""",
        ],
        env=env,
        check=True,
    )


def test_local_observation_backward_compat_and_redacts_op_args(tmp_path):
    observer = _Observer(tmp_path)
    with observer._observe_op("legacy_op", 0, 2, 5) as step:
        step["output_rows"] = 4
    with observer._observe_op(
        "secret_op", 1, 2, 4, op_args={"api_key": "sk-live", "min_len": 12, "max_tokens": 100}
    ) as step:
        step["output_rows"] = 2

    starts = observer.get_events(event_type=EventType.OP_START)
    assert starts[0].op_args == {}
    assert starts[1].op_args == {"api_key": REDACTED_VALUE, "min_len": 12, "max_tokens": 100}
    assert starts[1].metadata["operation_args"] == starts[1].op_args


def test_nested_dataset_process_passes_single_and_fused_op_args_and_handles_legacy_observer():
    captured = []

    class _FakeOp:
        def __init__(self, name, op_cfg=None, init_kwargs=None):
            self._name = name
            if op_cfg is not None:
                self._op_cfg = op_cfg
            if init_kwargs is not None:
                self._init_kwargs = init_kwargs

        def use_cuda(self):
            return False

        def run(self, dataset, exporter=None, tracer=None):
            return dataset

    single_op = _FakeOp("text_length_filter", op_cfg={"text_length_filter": {"min_len": 25}})
    fused_op = _FakeOp(
        "OpFusion:(a,b)",
        op_cfg={"OpFusion:(a,b)": [{"a": {"k": 1}}, {"b": {"k": 2}}]},
    )
    fallback_op = _FakeOp("fallback_op", init_kwargs={"alpha": 0.5})

    assert _extract_op_args(single_op) == {"min_len": 25}
    assert _extract_op_args(fused_op) == {"fused_ops": [{"a": {"k": 1}}, {"b": {"k": 2}}]}
    assert _extract_op_args(fallback_op) == {"alpha": 0.5}

    @contextmanager
    def new_observer(name, index, total, input_rows, op_args=None):
        captured.append((name, index, total, input_rows, op_args))
        yield {}

    @contextmanager
    def legacy_observer(name, index, total, input_rows):
        captured.append((name, index, total, input_rows, "LEGACY"))
        yield {}

    assert _accepts_op_args(new_observer) is True
    assert _accepts_op_args(legacy_observer) is False

    ds = NestedDataset.from_list([{"text": "hi"}])
    ds.process([single_op, fused_op], open_monitor=False, observe_op=new_observer)
    ds.process([fallback_op], open_monitor=False, observe_op=legacy_observer)

    assert captured == [
        ("text_length_filter", 0, 2, 1, {"min_len": 25}),
        ("OpFusion:(a,b)", 1, 2, 1, {"fused_ops": [{"a": {"k": 1}}, {"b": {"k": 2}}]}),
        ("fallback_op", 0, 1, 1, "LEGACY"),
    ]
