import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from data_juicer.utils import model_utils

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(sys.platform != "linux", reason="Linux regression containers use GNU cp")
def test_standalone_cache_reuses_weights_with_private_refs(tmp_path):
    seed = tmp_path / "seed"
    repo = Path("huggingface/hub/models--org--model")
    model = seed / repo
    for directory in ["blobs", "snapshots/old", "refs"]:
        (model / directory).mkdir(parents=True)
    (model / "blobs/data").write_text("weights")
    (model / "snapshots/old/model.bin").symlink_to("../../blobs/data")
    ref = model / "refs/main"
    ref.write_text("old")
    ref.chmod(0o444)
    for name in ("a", "b"):
        data = tmp_path / name
        subprocess.run(["bash", ROOT / "scripts/ci/seed_standalone.sh", seed, data], check=True)
        local = data / repo
        assert (local / "snapshots/old/model.bin").samefile(model / "blobs/data")
        assert not (local / "refs/main").is_symlink()
        assert (local / "refs/main").read_text() == "old"
        (local / "refs/main").write_text(name)
        assert ref.read_text() == "old"
    assert (tmp_path / "a" / repo / "refs/main").read_text() == "a"


def test_standalone_dj_seed_hit_and_private_download(tmp_path):
    compose = ROOT / ".github/workflows/docker/docker-compose.standalone.yml"
    services = yaml.safe_load(compose.read_text())["services"]
    for service in services.values():
        env = service["environment"]
        assert env["DATA_JUICER_EXTERNAL_MODELS_HOME"] == "/seed/dj/models"
        assert env["DATA_JUICER_CACHE_HOME"] == "/data/dj"
    seed = tmp_path / "seed/dj/models"
    seed.mkdir(parents=True)
    model = seed / "lid.176.bin"
    model.write_bytes(b"original")
    local = tmp_path / "data/dj/models"
    with patch.object(model_utils, "DJEMH", str(seed)), patch.object(model_utils, "DJMC", str(local)):
        assert model_utils.check_model(model.name) == str(model)
        assert model_utils.check_model("missing.bin") == str(local / "missing.bin")
        assert local.is_dir()
