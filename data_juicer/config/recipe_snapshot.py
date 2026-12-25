"""Persistence of the original mapping used to start a job."""

import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile


def _recipe_identity(document):
    # Job selection has already been checked by resolve_job_id. Keep all other
    # fields, list ordering and JSON scalar types in the comparison.
    if not isinstance(document, dict):
        raise ValueError("Expected a recipe mapping in the job backup.")
    recipe = {key: value for key, value in document.items() if key not in ("job_id", "resume")}
    return json.dumps(recipe, sort_keys=True, ensure_ascii=False)


def _snapshot_path(cfg):
    return Path(cfg.metadata_dir) / "recipe.json"


def mapping_backups(cfg):
    snapshot = _snapshot_path(cfg)
    if snapshot.is_file():
        return [snapshot]
    # Old mapping jobs saved a fresh job_dj_config_*.json on each attempt.
    return sorted(Path(cfg.work_dir).glob("job_dj_config_*.json"))


def record_mapping_recipe(document, cfg, backups):
    """Return the original recipe path and whether it matches an earlier run."""
    work_dir = Path(cfg.work_dir)
    snapshot = _snapshot_path(cfg)

    def compare(paths):
        identity = _recipe_identity(document)
        matched = all(_recipe_identity(json.loads(path.read_text(encoding="utf-8"))) == identity for path in paths)
        if not matched and cfg.executor_type == "ray_partitioned":
            raise ValueError(f"Recipe differs from the original mapping for job {cfg.job_id!r}.")
        return paths[0], matched

    if backups:
        return compare(backups)

    if cfg._resume_requested:
        raise ValueError(f"No original mapping recipe found for job {cfg.job_id!r} in {work_dir}.")

    # An existing partitioned job can have checkpoints from a file recipe or a
    # lost backup. Never establish a new identity for those checkpoints.
    if cfg.executor_type == "ray_partitioned" and (
        any(work_dir.glob("events_*.jsonl"))
        or Path(cfg.job_summary_file).is_file()
        or (Path(cfg.checkpoint_dir).is_dir() and any(Path(cfg.checkpoint_dir).iterdir()))
    ):
        raise ValueError(f"Cannot establish the original mapping recipe for existing job {cfg.job_id!r}.")

    snapshot.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=snapshot.parent) as staged:
        json.dump(document, staged, ensure_ascii=False, indent=2)
        staged.write("\n")
        staged.flush()
        os.fsync(staged.fileno())
        try:
            # Publish a complete snapshot without overwriting another initializer's copy.
            os.link(staged.name, snapshot)
        except FileExistsError:
            return compare([snapshot])
    return snapshot, False
