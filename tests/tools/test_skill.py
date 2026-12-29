from pathlib import Path

import pytest

from data_juicer.tools import skill


@pytest.mark.parametrize(
    "flags, relative",
    [
        ([], ".agents/skills"),
        (["--agent", "codex", "--global"], "home/.agents/skills"),
        (["--agent", "claude"], ".claude/skills"),
        (["--dest", "custom"], "custom"),
    ],
)
def test_install_and_refresh(tmp_path, monkeypatch, capsys, flags, relative):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    target = tmp_path / relative / "data-juicer" / "SKILL.md"
    assert skill.main(["preview"]) == 0
    preview = capsys.readouterr().out
    assert preview.startswith("---\nname: data-juicer\n")
    assert "dj-install --config" in preview and "dj.recipe.dependencies" in preview
    assert skill.main(["status", *flags]) == 1
    assert not target.parent.exists()
    assert skill.main(["install", *flags]) == 0
    assert target.read_text(encoding="utf-8") == preview
    assert skill.main(["status", *flags]) == 0
    assert skill.main(["install", *flags]) == 0
    target.write_text("local edits")
    neighbor = target.with_name("notes.txt")
    neighbor.write_text("mine")
    assert skill.main(["status", *flags]) == 1
    with pytest.raises(SystemExit, match="1"):
        skill.main(["install", *flags])
    assert target.read_text() == "local edits"
    assert skill.main(["install", *flags, "--force"]) == 0
    assert target.read_text(encoding="utf-8") == preview
    assert neighbor.read_text() == "mine"


def test_invalid_destination(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="2"):
        skill.main(["install", "--dest", "custom", "--global"])
    linked = Path("data-juicer")
    linked.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(SystemExit, match="1"):
        skill.main(["install", "--dest", ".", "--force"])
    assert not Path("SKILL.md").exists()
