# Adapted from https://github.com/alibaba/FederatedScope/blob/master/tests/run.py
# Copyright (c) Alibaba, Inc. and its affiliates
# Licensed under the Apache License, Version 2.0.

import argparse
import json
import os
import sys
from collections import Counter
from fnmatch import fnmatchcase
from pathlib import Path
from unittest import TestCase

import pytest

ROOT = Path(__file__).resolve().parents[1]
STANDALONE_DURATIONS = ROOT / "tests" / "standalone_operator_durations.json"


def split_standalone_tests(nodeids, durations):
    by_file = Counter(nodeid.split("::", 1)[0] for nodeid in nodeids)
    shard_cost = [0.0, 0.0]
    assignment = {}
    for path in sorted(by_file, key=lambda path: (-durations.get(path, by_file[path]), path)):
        shard = min(range(2), key=shard_cost.__getitem__)
        assignment[path] = shard
        shard_cost[shard] += durations.get(path, by_file[path])
    shards = [[], []]
    for nodeid in nodeids:
        shards[assignment[nodeid.split("::", 1)[0]]].append(nodeid)
    return shards


def tags_for_item(item):
    # fixturenames includes transitive fixture dependencies and usefixtures.
    if "isolated_ray_cluster" in item.fixturenames:
        if "ray_cluster" in item.fixturenames:
            raise pytest.UsageError(f"{item.nodeid} requests incompatible Ray fixtures")
        return ("ray-isolated",)
    if "ray_cluster" in item.fixturenames:
        return ("ray",)
    return getattr(item.obj, "__test_tags__", ("standalone",))


def validate_shards(plan):
    shards = plan["shards"]
    if len(shards) != 2 or not all(shards):
        raise pytest.UsageError("Expected two non-empty standalone shards.")
    if Counter(shards[0] + shards[1]) != Counter(plan["collected"]):
        raise pytest.UsageError("Shard assignments do not match the full collection.")


class CollectionRules:
    def __init__(self, args):
        self.args = args
        self.expected_nodeids = None
        self.included_files = None
        self.empty_tag_selection = False
        self.excluded_matching_files = False

    def select_files(self):
        if self.args.shard_index is not None:
            plan = json.loads(self.args.shard_plan.read_text())
            validate_shards(plan)
            self.expected_nodeids = plan["shards"][self.args.shard_index]
            self.included_files = {ROOT / nodeid.split("::", 1)[0] for nodeid in self.expected_nodeids}
        elif self.args.mode == "partial":
            from data_juicer.utils.unittest_utils import PartialTestSelectionError, get_partial_test_cases

            try:
                included_files = get_partial_test_cases()
            except PartialTestSelectionError as exc:
                raise pytest.UsageError(str(exc)) from exc
            if included_files is not None:
                self.included_files = {ROOT / path for path in included_files}

    def pytest_configure(self, config):
        from data_juicer.utils.unittest_utils import set_clear_model_flag, set_from_fork_flag

        set_clear_model_flag(self.args.clear_model)
        set_from_fork_flag(self.args.from_fork)
        self.select_files()

    def pytest_ignore_collect(self, collection_path, config):
        if self.included_files is not None and collection_path.suffix == ".py":
            if collection_path not in self.included_files:
                if fnmatchcase(collection_path.name, self.args.pattern):
                    self.excluded_matching_files = True
                return True
        return None

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, config, items):
        selected = []
        deselected = []
        for item in items:
            if self.args.tag in tags_for_item(item):
                if item.cls is not None and issubclass(item.cls, TestCase):
                    item.cls.current_tag = self.args.tag
                selected.append(item)
            else:
                deselected.append(item)
        self.empty_tag_selection = bool(items) and not selected
        if deselected:
            config.hook.pytest_deselected(items=deselected)
        items[:] = selected

    def pytest_collection_finish(self, session):
        if self.args.shard_plan is None or session.testsfailed:
            return
        nodeids = [item.nodeid for item in session.items]
        if self.expected_nodeids is not None:
            expected = Counter(self.expected_nodeids)
            actual = Counter(nodeids)
            if expected != actual:
                raise pytest.UsageError(
                    f"Shard {self.args.shard_index} collection changed: "
                    f"{len(expected - actual)} missing, {len(actual - expected)} unexpected IDs."
                )
        else:
            if len(nodeids) != len(set(nodeids)):
                raise pytest.UsageError("Standalone collection contains duplicate test IDs.")
            durations = json.loads(STANDALONE_DURATIONS.read_text())
            shards = split_standalone_tests(nodeids, durations)
            plan = {"collected": nodeids, "shards": shards}
            validate_shards(plan)
            self.args.shard_plan.write_text(json.dumps(plan, indent=2) + "\n")
            print(f"Standalone shard plan: {len(shards[0])} + {len(shards[1])} tests.", flush=True)


def pytest_arguments(args):
    command = [
        "-o",
        "addopts=",
        "-o",
        f"python_files={args.pattern}",
        "-p",
        "no:cacheprovider",
        "-q",
        str(Path(args.test_dir).resolve()),
    ]
    if args.collect_only:
        command.append("--collect-only")
    else:
        command.extend(["-p", "pytest_cov", "--cov", f"--cov-config={ROOT / '.coveragerc'}", "--cov-report="])
    return command


def run_pytest(args):
    if args.tag == "ray-isolated":
        os.environ["RAY_ADDRESS"] = "local"
        for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL"):
            os.environ.pop(name, None)
    if not args.collect_only:
        coverage_file = Path(os.environ.get("COVERAGE_FILE", ".coverage")).resolve()
        suffix = "isolated" if args.tag == "ray-isolated" else "ordinary"
        os.environ["COVERAGE_FILE"] = f"{coverage_file}.{suffix}"

    rules = CollectionRules(args)
    status = pytest.main(pytest_arguments(args), plugins=[rules])
    if (
        status == pytest.ExitCode.NO_TESTS_COLLECTED
        and args.shard_plan is None
        and (rules.empty_tag_selection or rules.excluded_matching_files)
    ):
        return pytest.ExitCode.OK
    return status


def main():
    parser = argparse.ArgumentParser("test runner")
    parser.add_argument("--tag", choices=("standalone", "ray", "ray-isolated"), default="standalone")
    parser.add_argument("--pattern", default="test_*.py")
    parser.add_argument("--mode", choices=("partial", "regression"), default="partial")
    parser.add_argument("--test_dir", default="tests")
    parser.add_argument("--from-fork", choices=("True", "False"), default="False")
    parser.add_argument("--clear_model", choices=("True", "False"), default="False")
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument(
        "--shard-plan", type=Path, help="Write a standalone plan with --collect-only, or read it with --shard-index"
    )
    parser.add_argument("--shard-index", type=int, choices=(0, 1))
    args = parser.parse_args()
    if args.shard_index is not None and args.shard_plan is None:
        parser.error("--shard-index requires --shard-plan")
    if args.shard_plan is not None:
        if args.tag != "standalone" or args.mode != "regression":
            parser.error("--shard-plan requires standalone regression mode")
        if args.shard_index is None and not args.collect_only:
            parser.error("--shard-plan requires --collect-only or --shard-index")
    args.from_fork = args.from_fork == "True"
    args.clear_model = args.clear_model == "True"
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "tests"))

    # Ray workers also need to import test-defined actors and operators.
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), str(ROOT / "tests"), os.getenv("PYTHONPATH"))))
    return run_pytest(args)


if __name__ == "__main__":
    sys.exit(main())
