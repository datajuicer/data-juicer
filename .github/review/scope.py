"""Compile trusted, per-file OCR rules. Never import or check out the PR."""

import json
import os
import re
import subprocess
from pathlib import Path

DIRECTORY = Path(__file__).resolve().parent
OPERATORS = {"mapper", "filter", "selector", "deduplicator", "grouper", "aggregator"}
LIBRARIES = {
    "arrow": r"\b(?:pyarrow|pa\.|pq\.|arrow|parquet|schema|RecordBatch)",
    "ray": r"\b(?:ray\b|RayDataset|map_batches|repartition|iter_batches)",
    "datasets": r"\b(?:datasets|Dataset|Features|iter_column|random_sample|train_test_split)\b|\.select\(",
    "media": r"\b(?:PIL|cv2|ffmpeg|image_bytes|load_data_with_context|torch|video_key|image_key|audio_key)\b",
    "text": r"\b(?:re\.|regex\b|splitlines|finditer|findall|subn|match\.end)",
}


def profiles(path, diff, title):
    tags = []
    parts = path.split("/")
    if len(parts) > 3 and parts[1] == "ops" and parts[2] in OPERATORS:
        tags.append(parts[2])
    if path.startswith(("data_juicer/format/", "data_juicer/core/data/")) or "loader" in path:
        tags.append("reader")
    if path.startswith("data_juicer/core/executor/") or "export" in parts[-1]:
        tags.append("execution")
    if path.startswith("data_juicer/ops/") and "new file mode" in diff.split("@@", 1)[0]:
        tags.append("registration")
    intent = re.match(r"^(perf|refactor|fix|feat)(?:\([^)]*\))?!?:", title, re.I)
    if intent:
        intents = {"perf": "equivalence", "refactor": "equivalence", "fix": "fix", "feat": "feature"}
        tags.append(intents[intent.group(1).lower()])
    if "ray_" in parts[-1]:
        tags.append("ray")
    for name, pattern in LIBRARIES.items():
        if name not in tags and re.search(pattern, diff):
            tags.append(name)
    return tags


def compile_rules(base, head, eligible, title):
    template = json.loads((DIRECTORY / "rule.json").read_text())
    default = template["rules"][0]
    common = (DIRECTORY / default["rule"]).read_text().strip()
    sections = re.split(r"^## ([a-z]+)\n", (DIRECTORY / "profiles.md").read_text(), flags=re.M)
    catalog = dict(zip(sections[1::2], sections[2::2]))
    rules = []
    for path in sorted(eligible):
        diff = subprocess.check_output(
            ["git", "diff", "--no-ext-diff", "--no-textconv", "-U2", base, head, "--", path],
            text=True,
            errors="replace",
        )
        tags = ["project", *profiles(path, diff, title)]
        # OCR resolves only the first matching path. Compose the whole checklist here.
        prompt = "\n\n".join([common, *(f"{tag}: {catalog[tag].strip()}" for tag in tags)])
        rules.append({**default, "path": path, "rule": prompt})
    return {**template, "rules": rules}


def prepare(base, head, temp, title=""):
    # OCR"s include overrides default exclusions; it is not an allowlist.
    paths = subprocess.check_output(["git", "diff", "--name-only", "-z", base, head]).decode().split("\0")[:-1]
    eligible = {p for p in paths if re.fullmatch(r"data_juicer/[\w./-]+\.py", p)}
    if not eligible or len(eligible) > 4 or len({p.lower() for p in eligible}) != len(eligible):
        return False
    config = compile_rules(base, head, eligible, title)
    config["exclude"] = sorted(set(paths) - eligible)
    policy = temp / "policy.json"
    policy.write_text(json.dumps(config))
    preview = subprocess.check_output(
        [
            temp / "ocr",
            "review",
            "--from",
            base,
            "--to",
            head,
            "--preview",
            "--format",
            "json",
            "--audience",
            "agent",
            "--rule",
            policy,
        ],
        stderr=subprocess.DEVNULL,
    )
    selected = [item for item in json.loads(preview)["files"] if item["will_review"]]
    return {item["path"] for item in selected} == eligible and sum(
        item["insertions"] + item["deletions"] for item in selected
    ) <= 800


if __name__ == "__main__":
    if prepare(
        os.environ["MERGE_BASE"], os.environ["PR_HEAD"], Path(os.environ["RUNNER_TEMP"]), os.getenv("PR_TITLE", "")
    ):
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("ready=true", file=output)
    else:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
            print("Skipped: ineligible scope, selection mismatch or above limits (4 files / 800 lines).", file=summary)
