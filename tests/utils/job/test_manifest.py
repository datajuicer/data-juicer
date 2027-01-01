"""Tests for data_juicer.utils.job.manifest and redacted op_start observation."""

import json
import subprocess
import sys
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import data_juicer as dj
from data_juicer.core.data.dj_dataset import (
    NestedDataset,
    _accepts_op_args,
    _extract_op_args,
)
from data_juicer.core.executor.event_logging_mixin import Event, EventType
from data_juicer.core.executor.local_observation import LocalObservationMixin
from data_juicer.utils.job.manifest import REDACTED_VALUE, redact_config, strip_work_dir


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


_AZURE = "https://acct.blob.core.windows.net/c/in.jsonl?sv=2024-01-01&sp=r&sig=dummy-sas-sig"
_S3 = "https://bucket.s3.amazonaws.com/out.jsonl?X-Amz-Signature=dummy-amz-sig&version=1"
_SAFE_AZURE = _AZURE.replace("dummy-sas-sig", REDACTED_VALUE)
_SAFE_S3 = _S3.replace("dummy-amz-sig", REDACTED_VALUE)
_SAS = {"azure_storage_sas": "dummy-sas", "SASKey": "dummy-key"}
_MASKED_SAS = dict.fromkeys(_SAS, REDACTED_VALUE)


def _write_recipe(root, **config):
    (root / "metadata").mkdir(parents=True)
    (root / "metadata" / "recipe.json").write_text(json.dumps(config))


def _write_cli(root, *args):
    (root / "cli.yaml").write_text(yaml.safe_dump({"arguments": list(args)}))


def _write_events(root, *records):
    (root / "events_1.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))


def _check_redacted(payload, expected):
    result = redact_config(payload)
    assert result == expected
    assert "dummy-" not in json.dumps(result, allow_nan=False)
    assert redact_config(result) == result


def test_redact_nested_credentials_and_public_fields():
    keys = (
        "api_key openai_api_key aws_access_key_id aws_secret_access_key aws_session_token hf_token token password "
        "encryption_key_path signing_key wandbKey pwd passphrase auth cookie bearer secret_bos_token"
    ).split()
    public = {"max_tokens": 1024, "min_tokens": 4, "tokenizer": "gpt2", "pad_token": "<pad>", "author": "alice"}
    secrets = {**dict.fromkeys(keys, "dummy-key"), "export_aws_credentials": True, "credentials": {"k": "v"}}
    payload = {
        **secrets,
        **public,
        "headers": {"Authorization": "Bearer dummy-auth", "X-Auth-Token": "dummy-token", "Accept": "application/json"},
        "nested": [{"min_len": 10, "api_token": "dummy-nested", "bos_token": "<s>", "eos_token": "</s>"}],
        "empty_credentials": {},
        "null_token": None,
    }
    expected = {
        **dict.fromkeys(secrets, REDACTED_VALUE),
        **public,
        "headers": {"Authorization": REDACTED_VALUE, "X-Auth-Token": REDACTED_VALUE, "Accept": "application/json"},
        "nested": [{"min_len": 10, "api_token": REDACTED_VALUE, "bos_token": "<s>", "eos_token": "</s>"}],
        "empty_credentials": {},
        "null_token": None,
    }
    _check_redacted(payload, expected)


def test_cloud_storage_options_and_signed_dataset_path():
    keys = (
        "azure_storage_sas azure_sas SASKey sas_key OSSAccessKeyId AWSAccountKey accountKey GCSPrivateKey "
        "azure_storage_master_key aws_server_side_encryption_customer_key sse_customer_key aws_sse_c_key "
        "connection_string clientsecret s3.access-key-id apiKey sharedaccesssignature"
    ).split()
    public = {
        "aws_region": "us-east-1",
        "aws_web_identity_token_file": "/tmp/token",
        "allow_http": False,
        "max_tokens": 256,
        "token_budget": 512,
        "enable_cache": True,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "author": "alice",
    }

    def dataset(path, value):
        options = {**dict.fromkeys(keys, value), **public}
        return {"dataset": {"configs": [{"path": path, "storage_options": options}]}}

    _check_redacted(dataset(_AZURE, "dummy-option"), dataset(_SAFE_AZURE, REDACTED_VALUE))


def test_json_normalization():
    payload = {
        "nested_tuple": ({"azure_storage_sas": "dummy-sas"}, {"SASKey": "dummy-key"}),
        "path": Path("/tmp/sample.jsonl"),
        "tags": {"z", "a"},
        "mode": _DummyEnum.MODE,
        "ns": _DummyNamespace(),
        "blob": b"abc",
        "limits": (float("nan"), float("inf"), float("-inf")),
        1: frozenset({"x", "a"}),
        "unknown": complex(1, 2),
    }
    expected = {
        "nested_tuple": [{"azure_storage_sas": REDACTED_VALUE}, {"SASKey": REDACTED_VALUE}],
        "path": "/tmp/sample.jsonl",
        "tags": ["a", "z"],
        "mode": "fast",
        "ns": {"api_key": REDACTED_VALUE, "max_tokens": 512},
        "blob": "<bytes len=3>",
        "limits": ["nan", "inf", "-inf"],
        "1": ["a", "x"],
        "unknown": "(1+2j)",
    }
    _check_redacted(payload, expected)


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://user:dummy-pass@example.com/v1", "https://[REDACTED]@example.com/v1"),
        (
            "https://user:dummy-pass@host/bucket/file?version=3&X-Amz-Credential=dummy-id"
            "&X-Amz-Signature=dummy-amz&X-Amz-Security-Token=dummy-session&empty=#anchor",
            f"https://{REDACTED_VALUE}@host/bucket/file?version=3&X-Amz-Credential={REDACTED_VALUE}"
            f"&X-Amz-Signature={REDACTED_VALUE}&X-Amz-Security-Token={REDACTED_VALUE}&empty=#anchor",
        ),
        (
            "https://host/blob?OSSAccessKeyId=dummy-oss&Expires=123&Signature=dummy-sig",
            f"https://host/blob?OSSAccessKeyId={REDACTED_VALUE}&Expires=123&Signature={REDACTED_VALUE}",
        ),
        (
            "https://host/obj?X-Goog-Signature=dummy-gcs&X-Goog-Expires=60",
            f"https://host/obj?X-Goog-Signature={REDACTED_VALUE}&X-Goog-Expires=60",
        ),
        ("https://host/blob?access%5Ftoken=dummy-oauth", f"https://host/blob?access%5Ftoken={REDACTED_VALUE}"),
        ("https://host/?auth=dummy-auth&pad_token=pad", f"https://host/?auth={REDACTED_VALUE}&pad_token=pad"),
    ],
    ids=["userinfo", "s3", "oss", "gcs", "encoded", "auth"],
)
def test_signed_urls_in_fields_and_messages(url, expected):
    _check_redacted(
        {"url": url, "message": f"Read failed from {_AZURE} and {url}"},
        {"url": expected, "message": f"Read failed from {_SAFE_AZURE} and {expected}"},
    )


@pytest.mark.parametrize(
    "url", ["file:///tmp/a&sig=filename", "mailto:user@example.org", "https://host/data?version=3#top"]
)
def test_non_sensitive_urls_unchanged(url):
    _check_redacted(url, url)


def test_work_dir_and_secret_changes_preserve_canonical_fingerprints(tmp_path):
    assert strip_work_dir({"work_dir": "x", "nested": {"work_dir": "y", "k": 1}}) == {"nested": {"k": 1}}
    for name in ("job_a", "job_b"):
        root = tmp_path / name
        args = {
            "bos_token": "<s>",
            "max_tokens": 512,
            "work_dir": str(root),
            "api_key": f"dummy-{name}",
            "url": f"https://u:dummy@host/?sig=dummy-{name}&keep=1#yes",
            "text": "能",
        }
        _write_recipe(root, dataset_path="in.jsonl", process=[{"text_length_filter": args}], work_dir=str(root))
        recipe = dj.job.manifest(root)["recipe"]
        # Schema v1 hashes from the original manifest, including the mask and UTF-8 encoding.
        assert recipe["fingerprint"] == "607b0730541d9a58e10b2d9a2f6340ed0c66aa46a4c15b0d50aeebda33b7574e"
        assert recipe["process_fingerprint"] == "0bf6a0a10201515461c56facb70ca22f802a084b72988d622a5964d44eb89c91"
        assert (
            recipe["process"][0]["op_fingerprint"] == "ff75b7f6c622c9862d583649db69b835efc6872f21439f4583ffdca29517bbc2"
        )


def test_recipe_source_precedence_and_cli_redaction(tmp_path):
    config = {"executor_type": "ray", "api_key": "dummy-event", "process": [{"op_e": {"x": 1}}]}
    _write_events(tmp_path, {"event_type": "job_start", "job_id": "j1", "config": config})
    recipe = dj.job.manifest(tmp_path)["recipe"]
    assert recipe["source"] == "events:job_start"
    assert recipe["config"]["api_key"] == REDACTED_VALUE

    config = {"dataset_path": "d.jsonl", "api_key": "dummy-yaml", "process": [{"op_y": {"y": 2}}]}
    (tmp_path / "pipeline.yaml").write_text(yaml.safe_dump(config))
    _write_cli(tmp_path, "--api_key", "dummy-cli", "--token=dummy-inline", "--np", "2")
    recipe = dj.job.manifest(tmp_path)["recipe"]
    assert recipe["source"] == "pipeline.yaml"
    assert recipe["config"]["api_key"] == REDACTED_VALUE
    assert recipe["cli_arguments"] == ["--api_key", REDACTED_VALUE, f"--token={REDACTED_VALUE}", "--np", "2"]

    (tmp_path / "job_dj_config_001.json").write_text(json.dumps({"process": [{"op_l": {"l": 3}}]}))
    assert dj.job.manifest(tmp_path)["recipe"]["source"] == "job_dj_config_001.json"
    _write_recipe(tmp_path, process=[{"op_m": {"m": 4}}])
    recipe = dj.job.manifest(tmp_path)["recipe"]
    assert recipe["source"] == "metadata/recipe.json"
    assert recipe["process"][0]["operation_name"] == "op_m"
    assert not (tmp_path / "job_summary.json").exists()


def test_operator_args_sources_ray_dag_fallback_and_restart(tmp_path):
    first, second = "text_length_filter", "clean_email_mapper"
    output = "s3://bucket/out.jsonl"
    _write_recipe(
        tmp_path,
        executor_type="ray",
        dataset_path="s3://bucket/in.jsonl",
        export_path=output,
        process=[{first: {"min_len": 50}}, {second: {"repl": "#"}}],
    )

    def op_event(kind, name, idx, timestamp=10.0, **fields):
        return dict(
            event_type=kind, operation_name=name, operation_idx=idx, partition_id=0, timestamp=timestamp, **fields
        )

    dag = {"executor_type": "ray", "dag_node_count": 2, "dag_edge_count": 1}
    _write_events(
        tmp_path,
        {"event_type": "job_start", "job_id": "old"},
        op_event("op_start", "stale_op", 0, op_args={"z": 9}),
        {"event_type": "job_failed", "error_message": "boom"},
        {"event_type": "job_restart", "job_id": "ray-run"},
        {"event_type": "job_start", "job_id": "ray-run", "config": dag},
        op_event("op_start", first, 0, op_args={"dag_node_id": "n0"}),
        op_event("op_start", second, 1, op_args={"repl": "@", "api_key": "dummy-key"}),
        op_event("op_start", "mystery_op", 2, op_args={}),
        op_event("op_complete", first, 0, 11.5, metadata={"duration_seconds": 1.5, "input_rows": 10}),
        op_event("op_complete", second, 1, 13.0, metadata={"duration_seconds": 1.5, "output_rows": 6}),
        {"event_type": "job_complete", "job_id": "ray-run", "output_path": output, "duration": 3.0},
    )
    m = dj.job.manifest(tmp_path, hash_outputs=True, hash_media=True)
    json.dumps(m, allow_nan=False)
    assert m["job_id"] == "ray-run"
    assert m["status"] == "completed"
    assert m["environment"]["executor_type"] == "ray"
    assert m["environment"]["dag_summary"] == {"total_nodes": 2, "total_edges": 1, "parallel_groups": None}
    assert [(op["operation_name"], op["args_source"], op["op_args"]) for op in m["operators"]] == [
        (first, "recipe_backup", {"min_len": 50}),
        (second, "event", {"repl": "@", "api_key": REDACTED_VALUE}),
        ("mystery_op", "unavailable", {}),
    ]
    assert m["operators"][0]["output_rows"] is None
    assert m["output"]["content_digest"]["status"] == "remote"
    assert m["output"]["content_digest"]["reason"] == "remote_output_unreadable"
    assert m["output"]["media_digest"]["status"] == "remote"


def test_skip_export_does_not_claim_recipe_export_path(tmp_path):
    stale_out = tmp_path / "out.jsonl"
    stale_out.write_text('{"text":"old"}\n')
    _write_recipe(tmp_path, export_path=str(stale_out), process=[])
    _write_events(
        tmp_path,
        {"event_type": "processing_start", "metadata": {"task": "process", "open_monitor": False}},
        {"event_type": "job_complete", "metadata": {"duration_seconds": 0.1, "result": {"output_rows": 1}}},
    )
    output = dj.job.manifest(tmp_path)["output"]
    assert output["output_path"] is None
    assert output["artifacts"] == []


def _write_output(root, fmt, rows):
    media = root / "media" / "clip.mp4"
    media.parent.mkdir(parents=True)
    media.write_bytes(b"video-bytes-v1")
    path = root / f"out.{fmt}"
    artifacts = []
    if fmt == "jsonl":
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    elif fmt == "json":
        path.write_text(json.dumps(rows))
    elif fmt == "sharded_jsonl":
        for index, row in enumerate(rows):
            shard = root / f"out-{index:02d}-of-02.jsonl"
            shard.write_text(json.dumps(row) + "\n")
            artifacts.append({"kind": "output", "path": str(shard)})
    else:
        pa = pytest.importorskip("pyarrow")
        pq = pytest.importorskip("pyarrow.parquet")
        pq.write_table(pa.Table.from_pylist(rows), path)

    _write_events(
        root,
        {"event_type": "processing_start", "metadata": {"task": "process"}},
        {
            "event_type": "job_complete",
            "output_path": None if artifacts else str(path),
            "metadata": {"duration_seconds": 0.2, "result": {"artifacts": artifacts}},
        },
    )


@pytest.fixture
def rows():
    return [
        {"id": 1, "text": "alpha", "videos": ["media/clip.mp4"]},
        {"id": 2, "text": "beta", "videos": ["media/clip.mp4"]},
    ]


@pytest.mark.parametrize("fmt", ["jsonl", "json", "sharded_jsonl", "parquet"])
def test_hash_outputs_and_media_formats(tmp_path, fmt, rows):
    _write_output(tmp_path, fmt, rows)
    output = dj.job.manifest(tmp_path, hash_outputs=True, hash_media=True)["output"]
    digest = output["content_digest"]
    media = output["media_digest"]
    assert digest["status"] == "ok"
    assert digest["row_count"] == 2
    assert len(digest["order_sensitive_sha256"]) == 64
    assert len(digest["multiset_sha256"]) == 64
    assert media["status"] == "ok"
    assert media["unique_ref_count"] == 1
    assert media["total_ref_count"] == 2
    assert media["hashed_count"] == 1
    assert media["combined_sha256"] is not None


def test_media_digest_redacts_remote_urls_without_changing_inputs(tmp_path):
    refs = [_S3, _AZURE, _AZURE.replace("dummy-sas-sig", "dummy-renewed"), "media/clip.mp4"]
    _write_output(tmp_path, "jsonl", [{"videos": refs}])
    original = (tmp_path / "out.jsonl").read_bytes()
    digest = dj.job.manifest(tmp_path, hash_media=True)["output"]["media_digest"]
    assert digest["remote"] == [_SAFE_AZURE, _SAFE_S3]
    assert digest["unique_ref_count"] == len(refs)
    assert list(digest["file_digests"]) == ["media/clip.mp4"]
    assert (tmp_path / "out.jsonl").read_bytes() == original


def test_multiset_hash_ignores_row_order(tmp_path, rows):
    _write_output(tmp_path, "jsonl", rows)
    _write_output(tmp_path / "reordered", "jsonl", reversed(rows))
    original = dj.job.manifest(tmp_path, hash_outputs=True, hash_media=True)["output"]["content_digest"]
    reordered = dj.job.manifest(tmp_path / "reordered", hash_outputs=True)["output"]["content_digest"]
    assert reordered["multiset_sha256"] == original["multiset_sha256"]
    assert reordered["order_sensitive_sha256"] != original["order_sensitive_sha256"]


def test_import_isolation_and_overview_json_serializable():
    code = """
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
"""
    subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[3], check=True)


def test_manifest_redacts_cloud_credentials_throughout_job(tmp_path):
    dataset = {"configs": [{"path": _AZURE, "storage_options": {**_SAS, "aws_region": "us-west-2"}}]}
    process = [{"custom_op": {"SASKey": "dummy-proc", "max_tokens": 64}}]
    _write_recipe(tmp_path, dataset=dataset, export_path=_S3, process=process)
    _write_cli(tmp_path, "--azure_storage_sas", "dummy-cli", "--SASKey=dummy-inline", "--dataset_path", _AZURE)
    op_args = {**_SAS, "source_url": _AZURE}
    result = {"artifacts": [{"kind": "output", "path": _S3}]}
    _write_events(
        tmp_path,
        {"event_type": "processing_start", "job_id": "sas-job", "metadata": {"task": "process"}},
        {"event_type": "op_start", "operation_name": "custom_op", "operation_idx": 0, "op_args": op_args},
        {
            "event_type": "job_complete",
            "job_id": "sas-job",
            "output_path": _S3,
            "metadata": {"duration_seconds": 0.1, "result": result},
        },
        {"event_type": "job_failed", "job_id": "sas-job", "error_message": f"Upload failed for {_S3} and {_AZURE}"},
    )
    m = dj.job.manifest(tmp_path)
    assert "dummy-" not in json.dumps(m, allow_nan=False)
    recipe = m["recipe"]
    assert recipe["config"]["dataset"]["configs"] == [
        {"path": _SAFE_AZURE, "storage_options": {**_MASKED_SAS, "aws_region": "us-west-2"}}
    ]
    assert recipe["process"][0]["op_args"] == {"SASKey": REDACTED_VALUE, "max_tokens": 64}
    assert recipe["cli_arguments"] == [
        "--azure_storage_sas",
        REDACTED_VALUE,
        f"--SASKey={REDACTED_VALUE}",
        "--dataset_path",
        _SAFE_AZURE,
    ]
    assert m["operators"][0]["op_args"] == {**_MASKED_SAS, "source_url": _SAFE_AZURE}
    assert m["output"]["output_path"] == _SAFE_S3
    assert m["output"]["artifacts"] == [{"kind": "output", "path": _SAFE_S3}]
    assert m["error_message"] == f"Upload failed for {_SAFE_S3} and {_SAFE_AZURE}"


def test_local_observation_backward_compat_and_redacts_op_args(tmp_path):
    observer = _Observer(tmp_path)
    with observer._observe_op("legacy_op", 0, 2, 5) as step:
        step["output_rows"] = 4
    with observer._observe_op(
        "secret_op", 1, 2, 4, op_args={"api_key": "dummy-key", "min_len": 12, "max_tokens": 100}
    ) as step:
        step["output_rows"] = 2

    legacy, current = observer.get_events(event_type=EventType.OP_START)
    assert legacy.op_args == {}
    assert current.op_args == {"api_key": REDACTED_VALUE, "min_len": 12, "max_tokens": 100}
    assert current.metadata["operation_args"] == current.op_args


def test_observe_op_redacts_cloud_credentials_in_memory_and_on_disk(tmp_path):
    observer = _Observer(tmp_path)
    public = {
        "max_tokens": 128,
        "bos_token": "<s>",
        "eos_token": "</s>",
        "pad_token": "<pad>",
        "null_token": None,
        "empty_credentials": {},
    }
    args = {**public, "nested": _SAS, "input_url": _AZURE, "output_url": _S3, "ratio": float("inf")}
    expected = {**public, "nested": _MASKED_SAS, "input_url": _SAFE_AZURE, "output_url": _SAFE_S3, "ratio": "inf"}
    with observer._observe_op("cloud_op", 0, 1, 3, op_args=args) as step:
        step["output_rows"] = 3

    (start,) = observer.get_events(event_type=EventType.OP_START)
    assert start.op_args == start.metadata["operation_args"] == expected
    assert "dummy-" not in next(tmp_path.glob("events_*.jsonl")).read_text()
    assert dj.job.manifest(tmp_path)["operators"][0]["op_args"] == expected


def test_op_start_preserves_default_redaction_outside_operator_args(tmp_path):
    logger = _Observer(tmp_path).event_logger
    args = {"bos_token": "<s>", "api_key": "dummy-op"}
    metadata = {"operation_args": dict(args), "token": "dummy-meta"}
    event = Event(EventType.OP_START, 10.0, _S3, op_args=args, metadata=metadata)
    logger.log_event(event)
    (logged,) = logger.get_events()
    assert logged.op_args == logged.metadata["operation_args"] == {"bos_token": "<s>", "api_key": REDACTED_VALUE}
    assert logged.metadata["token"] == "***"
    assert logged.message == _S3.replace("dummy-amz-sig", "***")
    assert event.op_args["api_key"] == "dummy-op"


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
