"""Inspect registered operators without starting a job or importing optional dependencies."""

import subprocess
import sys
from collections import defaultdict
from importlib import metadata
from pathlib import Path

import yaml
from dep_logic.specifiers import parse_version_specifier
from jsonargparse import Namespace
from packaging.requirements import InvalidRequirement, Requirement
from packaging.utils import canonicalize_name

from data_juicer.ops import OPERATORS
from data_juicer.utils.lazy_loader import LazyLoader


def _operator_names(source):
    if isinstance(source, (str, Path)):
        source = yaml.safe_load(Path(source).read_text(encoding="utf-8"))
    if isinstance(source, Namespace):
        source = source.as_dict()
    if not isinstance(source, dict):
        raise TypeError("Expected a recipe mapping, YAML path or initialized configuration.")
    process = source.get("process")
    if process is None:
        return
    if not isinstance(process, list):
        raise TypeError("Expected a list of process steps.")
    for index, step in enumerate(process):
        if not isinstance(step, dict) or len(step) != 1 or not isinstance(next(iter(step)), str):
            raise ValueError(f"Expected one operator at process[{index}].")
        yield next(iter(step))


def _parse_requirements(items):
    parsed, invalid = [], []
    for item in items:
        if not isinstance(item, str):
            raise TypeError(f"Expected a requirement string, got {type(item).__name__}.")
        text = item.strip()
        try:
            parsed.append(Requirement(text))
        except InvalidRequirement:
            invalid.append(text or item)
    return parsed, invalid


def _requirements(cls):
    declared = cls._requirements or []
    if isinstance(declared, str):
        lines = Path(declared).read_text(encoding="utf-8").splitlines()
        declared = [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]
    explicit, invalid = _parse_requirements(declared)
    names = {canonicalize_name(req.name) for req in explicit}
    # Match get_env_spec: explicit declarations take precedence over inference.
    inferred, inferred_invalid = _parse_requirements(cls._infer_requirements())
    specs = explicit + [req for req in inferred if canonicalize_name(req.name) not in names]
    return specs, invalid + inferred_invalid


def dependencies(source: dict | str | Path | Namespace) -> dict[str, object]:
    """Inspect direct operator requirements in this interpreter without loading data or recipe plugins.

    Reports active distribution constraints, missing packages, version conflicts and unresolved operators.
    Missing packages without operator version constraints use DJ's installation defaults.
    Does not verify transitive dependencies, imports, hardware, model files or workers.
    """
    operators, unresolved = {}, {}
    grouped = defaultdict(set)
    for name in dict.fromkeys(_operator_names(source)):
        cls = OPERATORS.get(name)
        if cls is None:
            unresolved[name] = "Unknown operator. Register trusted plugins before inspecting their requirements."
            continue
        try:
            specs, invalid = _requirements(cls)
        except (OSError, TypeError, ValueError, SyntaxError, KeyError, AttributeError) as exc:
            unresolved[name] = f"Cannot infer operator requirements ({type(exc).__name__})."
            continue
        active = {req for req in specs if req.marker is None or req.marker.evaluate()}
        operators[name] = sorted({*map(str, active), *invalid})
        for req in active:
            grouped[canonicalize_name(req.name)].add(req)
        for item in invalid:
            unresolved[item] = "Non-PEP 508 requirement requires manual verification."

    installed, conflicts = {}, {}
    missing = []
    project_specs = None
    for package, specs in sorted(grouped.items()):
        constraints = sorted(map(str, specs))
        # Never silently treat a package with the same name as a verified source URL.
        if any(req.url for req in specs):
            unresolved[package] = "Direct references require manual verification."
            continue
        versions = ",".join(str(req.specifier) for req in specs if req.specifier)
        if any(req.extras for req in specs):
            unresolved[package] = "Verify optional extras separately."
            continue
        if versions and parse_version_specifier(versions).is_empty():
            conflicts[package] = {"requirements": constraints, "installed": None, "reason": "incompatible requirements"}
            continue
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            # Match LazyLoader for missing, unconstrained packages only. Do not
            # turn project pins into new requirements for existing environments.
            if not versions:
                if project_specs is None:
                    project_specs = {canonicalize_name(k): v for k, v in LazyLoader.get_all_dependencies().items()}
                if package in project_specs:
                    constraints = [project_specs[package]]
            missing.extend(constraints)
            continue
        if any(not req.specifier.contains(version, prereleases=True) for req in specs):
            conflicts[package] = {"requirements": constraints, "installed": version, "reason": "version mismatch"}
        else:
            installed[package] = version
    return {
        "operators": operators,
        "requirements": sorted({item for values in operators.values() for item in values}),
        "installed": installed,
        "missing": missing,
        "conflicts": conflicts,
        "unresolved": unresolved,
    }


def install(source: dict | str | Path | Namespace) -> dict[str, object]:
    """Install missing distributions for a trusted recipe in this interpreter and return a fresh report."""
    report = dependencies(source)
    if report["unresolved"] or report["conflicts"]:
        raise ValueError(f"Resolve dependencies first: {report['unresolved']} {report['conflicts']}")
    if not report["missing"]:
        return report
    # Resolve missing dependencies together. Target this interpreter even when uv detects another project.
    subprocess.run(
        [sys.executable, "-m", "uv", "pip", "install", "--python", sys.executable, "--", *report["missing"]],
        check=True,
    )
    result = dependencies(source)
    if result["missing"] or result["conflicts"] or result["unresolved"]:
        raise RuntimeError(f"Dependencies remain unsatisfied after installation: {result}")
    return result
