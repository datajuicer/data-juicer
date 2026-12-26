"""Tests for data_juicer.utils.job.compare, including RFC #1644 scenarios and multimodal bytes."""

import json
from pathlib import Path

import pytest

import data_juicer as dj
from data_juicer.utils.job.compare import compare
from data_juicer.utils.job.manifest import manifest


def _write_job(
    job_dir: Path,
    *,
    job_id: str,
    rows: list[dict] | None = None,
    output_path: str | None = None,
    artifacts: list[dict] | None = None,
    recipe_cfg: dict | None = None,
    events: list[dict] | None = None,
    media_files: dict[str, bytes] | None = None,
) -> Path:
    job_dir.mkdir(parents=True, exist_ok=True)
    if media_files:
        for rel, data in media_files.items():
            target = job_dir / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    if rows is not None and output_path is None and not artifacts:
        out = job_dir / "processed.jsonl"
        out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        output_path = str(out)
    if recipe_cfg is not None:
        (job_dir / "metadata").mkdir(exist_ok=True)
        (job_dir / "metadata" / "recipe.json").write_text(json.dumps(recipe_cfg), encoding="utf-8")
    if events is None:
        result = {"output_rows": len(rows)} if rows is not None else {}
        if artifacts is not None:
            result["artifacts"] = artifacts
        events = [
            {"event_type": "processing_start", "job_id": job_id, "metadata": {"task": "process"}},
            {
                "event_type": "job_complete",
                "job_id": job_id,
                "output_path": output_path,
                "metadata": {"duration_seconds": 0.1, "result": result},
            },
        ]
    (job_dir / "events_1.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    return job_dir


def test_rfc_1644_end_to_end_local_scenarios(tmp_path):
    """Run real dj.recipe.run jobs for A, A2, B (min_len), C (repl), and D (seed)."""
    dataset = tmp_path / "input.jsonl"
    raw_rows = [
        {
            "sample_id": f"s{i:02d}",
            "text": f"prefix SECRET row-{i} " + ("x" * (400 + i * 220)),
        }
        for i in range(10)
    ]
    dataset.write_text("".join(json.dumps(r) + "\n" for r in raw_rows), encoding="utf-8")

    def run_variant(name: str, *, min_len: int = 100, repl: str = "*", seed: int = 42) -> Path:
        export_path = tmp_path / f"{name}.jsonl"
        cfg = {
            "dataset_path": str(dataset),
            "export_path": str(export_path),
            "work_dir": str(tmp_path / "jobs"),
            "job_id": name,
            "np": 1,
            "use_cache": False,
            "open_monitor": False,
            "open_tracer": False,
            "process": [
                {"text_length_filter": {"min_len": min_len}},
                {"replace_content_mapper": {"pattern": "SECRET", "repl": repl}},
                {"random_selector": {"select_num": 4, "seed": seed}},
            ],
        }
        dj.recipe.run(cfg)
        return tmp_path / "jobs" / name

    dir_a = run_variant("run_a")
    dir_a2 = run_variant("run_a2")
    dir_b = run_variant("run_b", min_len=2000)
    dir_c = run_variant("run_c", repl="#")
    dir_d = run_variant("run_d", seed=7)

    # Confirm op_start now carries redacted args directly from events.
    m_a = manifest(dir_a)
    assert m_a["operators"][0]["args_source"] == "event"
    assert m_a["operators"][0]["op_args"]["min_len"] == 100

    # A vs A2: identical re-run
    eq = compare(dir_a, dir_a2, id_key="sample_id")
    json.dumps(eq, allow_nan=False)
    assert eq["verdict"] == "verified_equal"
    assert eq["unverified_reasons"] == []
    assert eq["earliest_divergence"]["config"] is None
    assert eq["earliest_divergence"]["observed_data"] is None

    # A vs B: min_len change alters row count at op 0
    ab = compare(dir_a, dir_b, id_key="sample_id")
    json.dumps(ab, allow_nan=False)
    assert ab["verdict"] == "verified_different"
    assert ab["earliest_divergence"]["config"] == 0
    assert ab["earliest_divergence"]["observed_data"] == 0
    assert ab["recipe_diff"]["parameter_diffs"][0]["changes"]["min_len"] == {
        "a": 100,
        "b": 2000,
        "kind": "modified",
    }

    # A vs C: repl change keeps all row counts identical but mutates text
    ac = compare(dir_a, dir_c, id_key="sample_id")
    json.dumps(ac, allow_nan=False)
    assert ac["verdict"] == "verified_different"
    assert ac["earliest_divergence"]["config"] == 1
    assert ac["earliest_divergence"]["observed_data"] == "final_output"
    assert ac["output_diff"]["modified_shared_ids"] > 0
    assert ac["output_diff"]["sample_diffs"][0]["changed_fields"] == ["text"]

    # A vs D: seed change swaps selected membership even without Selector tracing
    ad = compare(dir_a, dir_d, id_key="sample_id")
    json.dumps(ad, allow_nan=False)
    assert ad["verdict"] == "verified_different"
    assert ad["earliest_divergence"]["config"] == 2
    assert ad["earliest_divergence"]["observed_data"] == "final_output"
    assert ad["output_diff"]["only_in_a"] > 0
    assert ad["output_diff"]["only_in_b"] > 0


def test_multimodal_swapped_video_bytes(tmp_path):
    rows = [
        {
            "sample_id": "v1",
            "videos": ["media/clip.mp4"],
            "video_prediction_windows": [
                {
                    "video_index": 0,
                    "history_frames": [{"frame_index": 0, "timestamp_seconds": 0.0}],
                    "future_frames": [{"frame_index": 1, "timestamp_seconds": 0.5}],
                }
            ],
        }
    ]
    job_a = _write_job(tmp_path / "a", job_id="a", rows=rows, media_files={"media/clip.mp4": b"RED-VIDEO"})
    job_b = _write_job(tmp_path / "b", job_id="b", rows=rows, media_files={"media/clip.mp4": b"BLUE-VIDEO"})
    job_a2 = _write_job(tmp_path / "a2", job_id="a2", rows=rows, media_files={"media/clip.mp4": b"RED-VIDEO"})

    # Without media hashing, byte-identical JSON rows referencing external media cap at "unverified".
    unhashed = compare(job_a, job_b, id_key="sample_id", hash_media=False)
    assert unhashed["verdict"] == "unverified"
    assert "external_media_not_hashed" in unhashed["unverified_reasons"]

    # With media hashing, swapped bytes are caught as verified_different.
    hashed_diff = compare(job_a, job_b, id_key="sample_id", hash_media=True)
    assert hashed_diff["verdict"] == "verified_different"
    assert "media_content" in hashed_diff["difference_kinds"]
    assert hashed_diff["output_diff"]["modified_media_files"][0]["path"] == "media/clip.mp4"
    assert (
        hashed_diff["output_diff"]["modified_media_files"][0]["sha256_a"]
        != hashed_diff["output_diff"]["modified_media_files"][0]["sha256_b"]
    )

    # Identical bytes: unverified when unhashed, verified_equal when hashed.
    assert compare(job_a, job_a2, hash_media=False)["verdict"] == "unverified"
    assert compare(job_a, job_a2, hash_media=True)["verdict"] == "verified_equal"


@pytest.mark.parametrize("hash_media", [False, True])
def test_media_diff_redacts_remote_urls(tmp_path, hash_media):
    azure = "https://a.example/clip?sig=dummy-sas&v=1"
    s3 = "https://b.example/clip?X-Amz-Signature=dummy-amz"
    shared = "https://cdn.example/shared?version=2"
    refs = [shared, azure, azure.replace("dummy-sas", "dummy-renewed")]
    job_a = _write_job(tmp_path / "a", job_id="a", rows=[{"videos": refs}])
    job_b = _write_job(tmp_path / "b", job_id="b", rows=[{"videos": [s3, shared]}])
    result = dj.job.compare(job_a, job_b, hash_media=hash_media)
    media = result["output_diff"]["media"]
    assert media["only_in_a"] == ["https://a.example/clip?sig=[REDACTED]&v=1"]
    assert media["only_in_b"] == ["https://b.example/clip?X-Amz-Signature=[REDACTED]"]
    assert media["remote_a"] == (media["only_in_a"] + [shared] if hash_media else [])
    assert media["remote_b"] == (media["only_in_b"] + [shared] if hash_media else [])
    assert "dummy-" not in json.dumps(result, allow_nan=False)


def test_reordered_rows_with_and_without_id_key(tmp_path):
    r1 = {"id": "1", "text": "one"}
    r2 = {"id": "2", "text": "two"}
    job_a = _write_job(tmp_path / "a", job_id="a", rows=[r1, r2])
    job_b = _write_job(tmp_path / "b", job_id="b", rows=[r2, r1])

    no_id = compare(job_a, job_b)
    assert no_id["verdict"] == "verified_different"
    assert no_id["output_diff"]["multiset_equal"] is True
    assert no_id["output_diff"]["order_equal"] is False
    assert no_id["output_diff"]["shared_rows"] == 2
    assert no_id["output_diff"]["positional_changes"] == 2

    with_id = compare(job_a, job_b, id_key="id")
    assert with_id["verdict"] == "verified_different"
    assert with_id["output_diff"]["shared_ids"] == 2
    assert with_id["output_diff"]["modified_shared_ids"] == 0
    assert with_id["output_diff"]["reordered_shared_ids"] == 2


def test_remote_s3_and_ray_partial_counts_return_unverified(tmp_path):
    events = [
        {"event_type": "job_start", "job_id": "ray1", "config": {"executor_type": "ray"}},
        {"event_type": "op_start", "operation_name": "op0", "operation_idx": 0, "op_args": {"dag_node_id": "n0"}},
        {"event_type": "op_start", "operation_name": "op1", "operation_idx": 1, "op_args": {"dag_node_id": "n1"}},
        {"event_type": "op_complete", "operation_name": "op0", "operation_idx": 0, "metadata": {"input_rows": 10}},
        {"event_type": "op_complete", "operation_name": "op1", "operation_idx": 1, "metadata": {"output_rows": 5}},
        {"event_type": "job_complete", "job_id": "ray1", "output_path": "s3://bucket/out.jsonl"},
    ]
    recipe = {"process": [{"op0": {"a": 1}}, {"op1": {"b": 2}}]}
    job_a = _write_job(tmp_path / "a", job_id="ray1", recipe_cfg=recipe, events=events)
    job_b = _write_job(tmp_path / "b", job_id="ray1", recipe_cfg=recipe, events=events)

    res = compare(job_a, job_b)
    assert res["verdict"] == "unverified"
    assert "remote_output_unreadable" in res["unverified_reasons"]
    assert "ray_intermediate_row_counts_unavailable" in res["unverified_reasons"]
    assert "ray_intermediate_row_counts_unavailable" in res["earliest_divergence"]["limitations"]

    skipped = compare(job_a, job_b, compare_outputs=False)
    assert skipped["verdict"] == "unverified"
    assert skipped["output_diff"] == {"compared": False, "reason": "outputs_not_compared"}


def test_recipe_diff_added_removed_reordered_and_sharded_parquet(tmp_path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    job_a = tmp_path / "a"
    job_b = tmp_path / "b"
    job_a.mkdir()
    job_b.mkdir()
    pq.write_table(pa.Table.from_pylist([{"id": 1, "v": "a"}]), job_a / "out-00-of-02.parquet")
    pq.write_table(pa.Table.from_pylist([{"id": 2, "v": "b"}]), job_a / "out-01-of-02.parquet")
    pq.write_table(pa.Table.from_pylist([{"id": 1, "v": "a"}, {"id": 2, "v": "b"}]), job_b / "out.parquet")

    _write_job(
        job_a,
        job_id="a",
        artifacts=[
            {"kind": "output", "path": str(job_a / "out-00-of-02.parquet")},
            {"kind": "output", "path": str(job_a / "out-01-of-02.parquet")},
        ],
        recipe_cfg={"process": [{"op1": {"x": 1}}, {"op2": {"y": 2}}, {"only_a": {}}]},
    )
    _write_job(
        job_b,
        job_id="b",
        output_path=str(job_b / "out.parquet"),
        recipe_cfg={"process": [{"op2": {"y": 2}}, {"op1": {"x": 1}}, {"only_b": {}}]},
    )

    res = compare(job_a, job_b, id_key="id")
    assert res["verdict"] == "verified_equal"
    assert res["recipe_diff"]["reordered"] is True
    assert [op["operation_name"] for op in res["recipe_diff"]["added_operators"]] == ["only_b"]
    assert [op["operation_name"] for op in res["recipe_diff"]["removed_operators"]] == ["only_a"]
    assert res["output_diff"]["shared_ids"] == 2
