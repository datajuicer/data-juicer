import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

import data_juicer as dj
from data_juicer.config import recipe_dependencies as deps
from data_juicer.tools import dj_install


def test_recipe_dependencies_no_setup(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    plugin = tmp_path / "untrusted.py"
    plugin.write_text("raise AssertionError('executed')")
    data = {
        "custom_operator_paths": [str(plugin)],
        "work_dir": "unused",
        "process": [{"clean_html_mapper": {}}, {"clean_html_mapper": {}}, {"my_plugin": {}}],
    }
    path = tmp_path / "example.yaml"
    path.write_text(yaml.safe_dump(data))
    report = dj.recipe.dependencies(path)
    assert report == dj.recipe.dependencies(data)
    assert report["operators"]["clean_html_mapper"] == ["selectolax"]
    assert report["requirements"] == ["selectolax"]
    assert "my_plugin" in report["unresolved"]
    assert not (tmp_path / "unused").exists()
    json.dumps(report)
    assert {"install", "dependencies"} <= dj.overview("recipe")["functions"].keys()
    assert "dj-skill" in dj.overview()["commands"]


def register(monkeypatch, name, declared, inferred=()):
    cls = SimpleNamespace(_requirements=declared, _infer_requirements=lambda: inferred)
    monkeypatch.setitem(dj.ops.OPERATORS.modules, name, cls)


def test_versions_and_markers(monkeypatch, tmp_path):
    reqs = tmp_path / "requirements.txt"
    reqs.write_text('# demo\nnot-a-package; python_version < "2"\nloguru>=0\nfixture-pkg>=3\n')
    register(monkeypatch, "a", str(reqs), ["loguru<0"])
    register(monkeypatch, "b", ["fixture_pkg<2"])
    source = {"process": [{"a": {}}, {"b": None}]}
    report = dj.recipe.dependencies(source)
    assert report["operators"]["a"] == ["fixture-pkg>=3", "loguru>=0"]
    assert report["installed"]["loguru"]
    assert "fixture-pkg" in report["conflicts"]
    assert report["missing"] == []
    with pytest.raises(ValueError, match="fixture-pkg"):
        dj.recipe.install(source)


def test_dependency_update(monkeypatch):
    register(monkeypatch, "fixture", ["dj-test-only>=1"])
    source = {"process": [{"fixture": {}}]}
    run = Mock()
    monkeypatch.setattr(deps.subprocess, "run", run)

    def version(name):
        assert name == "dj-test-only"
        if not run.called:
            raise deps.metadata.PackageNotFoundError(name)
        return "1.2"

    monkeypatch.setattr(deps.metadata, "version", version)
    assert dj.recipe.dependencies(source)["missing"] == ["dj-test-only>=1"]
    run.assert_not_called()
    assert dj.recipe.install(source)["installed"] == {"dj-test-only": "1.2"}
    dj.recipe.install(source)
    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[0] == command[command.index("--python") + 1] == sys.executable


def test_install_uses_project_versions_only_for_unconstrained_missing_packages(monkeypatch):
    register(monkeypatch, "a", ["explicit>=2", "present", "unknown"], ["my_pkg"])
    register(monkeypatch, "b", ["explicit"])
    source = {"process": [{"a": {}}, {"b": {}}]}
    pins = {"my-pkg": "my-pkg==1.2", "explicit": "explicit==1", "present": "present==9"}
    monkeypatch.setattr(deps.LazyLoader, "get_all_dependencies", lambda: pins)
    run = Mock()
    monkeypatch.setattr(deps.subprocess, "run", run)

    def version(name):
        if name == "present":
            return "1"
        if not run.called:
            raise deps.metadata.PackageNotFoundError(name)
        return {"explicit": "2", "my-pkg": "1.2", "unknown": "3"}[name]

    monkeypatch.setattr(deps.metadata, "version", version)
    report = dj.recipe.dependencies(source)
    assert report["installed"] == {"present": "1"}
    assert report["missing"] == ["explicit", "explicit>=2", "my-pkg==1.2", "unknown"]
    assert not dj.recipe.install(source)["missing"]
    run.assert_called_once()
    command = run.call_args.args[0]
    assert command[command.index("--") + 1 :] == report["missing"]


def test_install_blocks_unresolved_and_mismatch(monkeypatch):
    register(monkeypatch, "a", ["loguru==9999", "fixture @ https://example.org/fixture.whl"])
    source = {"process": [{"a": {}}]}
    report = dj.recipe.dependencies(source)
    assert "fixture" in report["unresolved"]
    assert report["conflicts"]["loguru"]["installed"]
    with pytest.raises(ValueError, match="loguru"):
        dj.recipe.install(source)


@pytest.mark.parametrize("bad", [[], {"process": "bad"}, {"process": [{}]}, {"process": [{"x": {}, "y": {}}]}])
def test_invalid_steps(bad):
    with pytest.raises((TypeError, ValueError)):
        dj.recipe.dependencies(bad)


def test_submodule_to_distribution():
    code = 'LazyLoader("scipy.interpolate")\nLazyLoader("cv2")\nLazyLoader("data_juicer.ops")'
    assert dj.ops.analyze_lazy_loaded_requirements(code) == ["scipy", "opencv-contrib-python"]


def test_cli_uses_public_api(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "recipe.yaml"
    path.write_text("work_dir: unused\nprocess:\n  - clean_html_mapper: {}\n")
    monkeypatch.setattr(sys, "argv", ["dj-install", "--config", str(path)])
    install = Mock(return_value={})
    monkeypatch.setattr(dj.recipe, "install", install)
    dj_install.main()
    assert list(install.call_args.args[0].process[0]) == ["clean_html_mapper"]
    assert not (tmp_path / "unused").exists()


def test_registered_operators_and_known_optional_imports():
    report = dj.recipe.dependencies({"process": [{"image_subplot_filter": {}}, {"video_clip_reassembly_mapper": {}}]})
    assert report["unresolved"] == {}
    assert "opencv-contrib-python" in report["operators"]["image_subplot_filter"]
    assert "scipy" in report["operators"]["video_clip_reassembly_mapper"]
    inferred = dj.ops.analyze_lazy_loaded_requirements("import utils, scipy, sys", include_optional_imports=True)
    assert inferred == ["scipy"]
