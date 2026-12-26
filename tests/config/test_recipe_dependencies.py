import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from jsonargparse import Namespace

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


def test_empty_process_returns_empty_report(tmp_path):
    expected = dj.recipe.dependencies({"process": []})
    assert expected == {
        "operators": {},
        "requirements": [],
        "installed": {},
        "missing": [],
        "conflicts": {},
        "unresolved": {},
    }
    assert dj.recipe.dependencies({"process": None}) == expected
    assert dj.recipe.dependencies({}) == expected
    assert dj.recipe.dependencies(Namespace(process=None)) == expected
    path = tmp_path / "empty_process.yaml"
    path.write_text("work_dir: unused\nprocess:\n", encoding="utf-8")
    assert dj.recipe.dependencies(path) == expected
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("bad_process", ["foo", 123, {}])
def test_non_list_process_still_raises_type_error(bad_process):
    with pytest.raises(TypeError, match="list of process steps"):
        dj.recipe.dependencies({"process": bad_process})


def test_non_pep508_entries_isolated_from_valid_requirements(monkeypatch, tmp_path):
    non_pep508 = ["git+https://github.com/org/repo.git", "-e ./pkg", "/tmp/pkg"]
    register(monkeypatch, "mixed", ["packaging>=21", "dj-missing-pkg>=1.0", *non_pep508])
    source = {"process": [{"mixed": {}}]}
    run = Mock()
    monkeypatch.setattr(deps.subprocess, "run", run)

    report = dj.recipe.dependencies(source)
    assert report["installed"]["packaging"]
    assert report["missing"] == ["dj-missing-pkg>=1.0"]
    assert "mixed" not in report["unresolved"]
    for item in non_pep508:
        assert "Non-PEP 508" in report["unresolved"][item]
        assert item in report["operators"]["mixed"]
    assert {"packaging>=21", "dj-missing-pkg>=1.0"} <= set(report["operators"]["mixed"])
    json.dumps(report)
    with pytest.raises(ValueError):
        dj.recipe.install(source)
    run.assert_not_called()

    reqs_file = tmp_path / "requirements.txt"
    reqs_file.write_text(
        "# comment\n\npackaging>=21\ngit+https://github.com/org/repo.git\n",
        encoding="utf-8",
    )
    register(
        monkeypatch,
        "from_file",
        str(reqs_file),
        ["dj-inferred-missing>=2.0", "-e ./inferred-pkg"],
    )
    file_report = dj.recipe.dependencies({"process": [{"from_file": {}}]})
    assert file_report["installed"]["packaging"]
    assert file_report["missing"] == ["dj-inferred-missing>=2.0"]
    assert "from_file" not in file_report["unresolved"]
    assert "Non-PEP 508" in file_report["unresolved"]["git+https://github.com/org/repo.git"]
    assert "Non-PEP 508" in file_report["unresolved"]["-e ./inferred-pkg"]

    register(monkeypatch, "bad_decl", [123])
    bad_report = dj.recipe.dependencies({"process": [{"bad_decl": {}}]})
    assert "TypeError" in bad_report["unresolved"]["bad_decl"]
