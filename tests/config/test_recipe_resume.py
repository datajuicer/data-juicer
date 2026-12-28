import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from jsonargparse import Namespace

from data_juicer.config.config import init_configs, init_recipe_mapping
from data_juicer.config.recipe_snapshot import record_mapping_recipe


@pytest.fixture
def mapping(tmp_path):
    return {
        "work_dir": str(tmp_path / "jobs"),
        "executor_type": "ray_partitioned",
        "dataset_path": str(tmp_path / "input.jsonl"),
        "export_path": str(tmp_path / "result.jsonl"),
        "process": [{"text_length_filter": {"min_len": 2}}, {"text_length_filter": {"max_len": 8}}],
    }


@pytest.mark.parametrize("named", [False, True])
def test_mapping_resume_uses_original_recipe(mapping, named, monkeypatch):
    monkeypatch.setattr("sys.argv", ["host-app", "--unrelated-option"])
    if named:
        mapping["job_id"] = "test-job"
    first = init_recipe_mapping(mapping)
    snapshot = Path(first.backed_up_config_path)
    assert snapshot == Path(first.work_dir) / "metadata" / "recipe.json"
    assert json.loads(snapshot.read_text()) == mapping
    assert not first._same_yaml_config
    assert not (Path(first.work_dir) / "cli.yaml").exists()

    again = init_recipe_mapping({**dict(reversed(mapping.items())), "resume": first.job_id})
    assert again._same_yaml_config
    assert again.backed_up_config_path == str(snapshot)
    assert json.loads(snapshot.read_text()) == mapping


@pytest.mark.parametrize("change", ["dataset", "parameter", "order"])
def test_changed_recipe_cannot_replace_original(mapping, change):
    first = init_recipe_mapping(mapping)
    snapshot = Path(first.backed_up_config_path)
    before = snapshot.read_bytes()
    resumed = {**mapping, "resume": first.job_id}
    if change == "dataset":
        resumed["dataset_path"] += ".new"
    elif change == "parameter":
        resumed["process"] = [{"text_length_filter": {"min_len": 3}}, mapping["process"][1]]
    else:
        resumed["process"] = list(reversed(mapping["process"]))
    with pytest.raises(ValueError, match="differs"):
        init_recipe_mapping(resumed)
    assert snapshot.read_bytes() == before
    assert init_recipe_mapping({**mapping, "resume": first.job_id})._same_yaml_config


def test_resume_without_original_never_adopts_incoming_recipe(mapping):
    missing = {**mapping, "resume": "missing"}
    for _ in range(2):
        with pytest.raises(ValueError, match="No original"):
            init_recipe_mapping(missing)
    assert not (Path(mapping["work_dir"]) / "missing" / "metadata" / "recipe.json").exists()


def test_legacy_mapping_backups_must_agree(mapping):
    work = Path(mapping["work_dir"]) / "legacy"
    work.mkdir(parents=True)
    old = work / "job_dj_config_old.json"
    old.write_text(json.dumps(mapping))
    (work / "job_summary.json").write_text("{}")
    (work / "cli.yaml").write_text("arguments: [--host-flag, ignored]")
    resumed = {**mapping, "resume": "legacy"}
    assert init_recipe_mapping(resumed)._same_yaml_config
    (work / "job_dj_config_retry.json").write_text(json.dumps({**mapping, "np": 7}))
    with pytest.raises(ValueError, match="differs"):
        init_recipe_mapping(resumed)
    assert not (work / "metadata" / "recipe.json").exists()


def test_cli_can_replay_mapping_snapshot_without_replacing_it(mapping):
    first = init_recipe_mapping(mapping)
    args = ["--config", first.backed_up_config_path, "--resume", first.job_id]
    assert init_configs(args)._same_yaml_config
    with pytest.raises(ValueError, match="CLI overrides"):
        init_configs([*args, "--np=42"])
    assert not (Path(first.work_dir) / "cli.yaml").exists()


def test_competing_writers_publish_one_complete_recipe(tmp_path):
    cfg = Namespace(
        work_dir=str(tmp_path),
        metadata_dir=str(tmp_path / "metadata"),
        checkpoint_dir=str(tmp_path / "checkpoints"),
        job_summary_file=str(tmp_path / "job_summary.json"),
        executor_type="ray_partitioned",
        job_id="test",
        _resume_requested=False,
    )
    barrier = Barrier(2)

    def record(value):
        barrier.wait()
        try:
            record_mapping_recipe({"np": value}, cfg, [])
        except ValueError:
            return None
        return value

    with ThreadPoolExecutor(max_workers=2) as pool:
        winners = [x for x in pool.map(record, (1, 2)) if x is not None]
    assert len(winners) == 1
    assert json.loads((tmp_path / "metadata" / "recipe.json").read_text()) == {"np": winners[0]}
