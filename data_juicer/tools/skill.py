"""Install the Skill shipped with this Data-Juicer distribution, without a network request."""

import argparse
import os
import sys
from importlib.resources import files
from pathlib import Path
from tempfile import NamedTemporaryFile

from data_juicer import __version__


def _content() -> bytes:
    resource = files("data_juicer").joinpath("skills", "data-juicer", "SKILL.md")
    if resource.is_file():
        return resource.read_bytes()
    # Editable installs and source checkouts use the same file as repository agents.
    root = Path(__file__).resolve().parents[2]
    return (root / ".agents/skills/data-juicer/SKILL.md").read_bytes()


def _target(args) -> Path:
    root = Path.home() if args.user else Path.cwd()
    base = ".claude" if args.agent == "claude" else ".agents"
    directory = args.dest.expanduser() if args.dest else root / base / "skills"
    return directory / "data-juicer" / "SKILL.md"


def _write(path: Path, content: bytes, force: bool):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not force:
        # Exclusive creation also works on filesystems without hard links.
        with path.open("xb") as stream:
            stream.write(content)
        return
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_bytes(content)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="dj-skill", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preview", help="Print the bundled SKILL.md.")
    install = commands.add_parser("install", help="Install into the current project by default.")
    install.add_argument("--force", action="store_true", help="Replace only SKILL.md, preserving sibling files.")
    for sub in (install, commands.add_parser("status", help="Compare the installed and bundled Skill.")):
        sub.add_argument("--global", dest="user", action="store_true", help="Use the home directory.")
        target = sub.add_mutually_exclusive_group()
        target.add_argument("--agent", choices=["codex", "claude"], help="Use .agents (default) or .claude.")
        target.add_argument("--dest", type=Path, help="Custom skills directory containing data-juicer/.")
    args = parser.parse_args(argv)
    try:
        content = _content()
        if args.command == "preview":
            sys.stdout.write(content.decode("utf-8"))
            return 0
        if args.user and args.dest:
            parser.error("--global and --dest cannot be combined")
        path = _target(args)
        if path.parent.is_symlink() or path.is_symlink():
            raise ValueError(f"Refusing to manage a linked Skill: {path}")
        state = "missing"
        if path.exists():
            state = "current" if path.read_bytes() == content else "different"
        if args.command == "install" and state != "current":
            if state == "different" and not args.force:
                raise ValueError(f"{path} differs. Review local edits before using --force.")
            _write(path, content, args.force)
            state = "installed"
        print(f"Data-Juicer {__version__} Skill {state}: {path}")
        return 0 if state in ("installed", "current") else 1
    except (OSError, ValueError) as exc:
        parser.exit(1, f"dj-skill: {exc}\n")
