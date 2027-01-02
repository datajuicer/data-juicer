"""Advisory routing from trusted base policy and untrusted Git data."""

import json
import os
import re
import subprocess
import sys
import urllib.request
from pathlib import Path


def git(*args):
    return subprocess.check_output(["git", *args], text=True, errors="replace")


def collect(base, head, title):
    files = []
    added = set(git("diff", "--no-renames", "--diff-filter=A", "--name-only", "-z", base, head).split("\0"))
    for record in git("diff", "--no-renames", "--numstat", "-z", base, head).split("\0"):
        if record:
            plus, minus, path = record.split("\t", 2)
            files.append(dict(path=path, new=path in added, add=plus, delete=minus))
    return dict(head=head, merge_base=base, title=title, files=files)


def packages(sha):
    import tomllib

    doc = tomllib.loads(subprocess.check_output(["git", "show", sha + ":pyproject.toml"]).decode())["project"]
    deps = doc.get("dependencies", []) + sum(doc.get("optional-dependencies", {}).values(), [])
    return {re.split(r"[\s\[<>=!~;@]", s.strip())[0].lower().replace("_", "-") for s in deps}


def scan(x):
    a, b = x["merge_base"], x["head"]
    d = subprocess.check_output(
        [
            "git",
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "-U0",
            a,
            b,
            "--",
            "data_juicer",
            "tools",
            ".github",
            "demos",
            "scripts",
        ],
        text=True,
        errors="replace",
    )
    lines = "\n".join(t[1:] for t in d.splitlines() if t[:1] in "+-" and not t.startswith(("+++", "---")))
    new_dep = False
    if any(f["path"] == "pyproject.toml" for f in x["files"]):
        try:
            new_dep = bool(packages(b) - packages(a))
        except (ImportError, KeyError, ValueError, TypeError, AttributeError, subprocess.CalledProcessError):
            new_dep = True
    return dict(
        dependency=new_dep,
        credentials=bool(
            re.search(
                r"credential|redact|secret[s]?\b|access_key|signed_url|permissions:|sas_token|session_token|api_key|password",
                lines,
                re.I,
            )
        ),
        state=bool(
            re.search(
                r"checkpoint|\bckpt|fingerprint|cache_key|cache_file|op_fusion|distributed_scheduler", lines, re.I
            )
        ),
        architecture=bool(
            re.search(
                r"(?m)^\s*class \w*(?:Executor|StorageBackend)\s*[(\:]",
                "\n".join(t[1:] for t in d.splitlines() if t.startswith("+")),
            )
        ),
    )


def valid(v):
    return (
        type(v) is list
        and len(v) == 11
        and type(v[0]) is int
        and v[0] in range(1, 5)
        and v[1] in ("bugfix", "feature", "perf", "refactor", "ci", "docs", "test")
        and all(w in ("low", "medium", "high") for w in v[2:4])
        and type(v[4]) is list
        and 1 <= len(v[4]) <= 3
        and all(type(z) is str and len(z) <= 64 for z in v[4])
        and all(type(z) in (bool, type(None)) for z in v[5:10])
        and type(v[10]) is str
        and 0 < len(v[10]) <= 512
    )


def floor(x, s):
    reasons = {}
    special = s["credentials"] or bool(re.search(r"credential|redact|secret|allowlist|permissions?", x["title"], re.I))
    if s.get("oversized"):
        reasons["oversized"] = 3
    if s["dependency"]:
        reasons["runtime_dependency"] = 4
    if s["architecture"]:
        reasons["executor_or_backend"] = 4
    if s["state"] or re.search(r"fingerprint|checkpoint|\bcache\b|distributed schedul", x["title"], re.I):
        reasons["shared_state"] = 3
    paths = [f["path"] for f in x["files"]]
    if any(re.match(r"data_juicer/utils/.*_loader[.]py$", p) for p in paths):
        reasons["shared_loader"] = 3
    if sum(p.startswith("data_juicer/ops/selector/") and p.endswith(".py") for p in paths) > 1:
        reasons["multiple_selectors"] = 3
    if re.match(r"feat(?:[(][^)]*[)])?!?:", x["title"], re.I):
        reasons["feature_title"] = 2
    for f in x["files"]:
        p = f["path"].lower()
        if p.startswith(("tests/", "docs/")):
            continue
        if p.startswith(".github/workflows/") or p.endswith("/mcp_server.py"):
            special = True
        if p.startswith(("data_juicer/core/", "core/", "data_juicer/format/")) or re.search(
            r"/(base_op|op_fusion|fused_[^/]+|[^/]*(?:ckpt|checkpoint|cache|scheduler)[^/]*|op_env|operator_parameters|preflight|llm_semantic_ops|ray_basic_deduplicator)\.py$",
            p,
        ):
            reasons["framework"] = 3
        if re.search(r"(^|/)requirements[^/]*\.txt$", p) and f["add"] != "0":
            reasons["check_requirements"] = 4
        if not f["new"]:
            continue
        if re.search(
            r"core/(optimizer/|executor/([^/]*executor\.py|partition_protocol|elastic_sharding/))|/elastic_sharding\.py|/(lance_formatter|iceberg_utils|[^/]*storage_backend)\.py|/benchmark/core/benchmark_runner\.py|/storage/backends/",
            p,
        ):
            reasons["new_architecture"] = 4
        if p.startswith("data_juicer/ops/") and p.endswith(".py") and not p.endswith("__init__.py"):
            reasons["new_operator"] = 2
    if special:
        reasons["specialist"] = 3
    return max(reasons.values(), default=1), special, list(reasons)


LEVEL_LABELS = {
    1: "L1: Small change",
    2: "L2: Operator or feature",
    3: "L3: Core framework",
    4: "L4: Architecture or dependency",
}


def route(x, s, v):
    lo, manual, reasons = floor(x, s)
    special = manual or v[9] is True
    level = max(lo, v[0], 4 if v[7] else 1, 3 if special else 1)
    risk = "high" if level >= 3 else "medium" if level == 2 and v[2] == "low" else v[2]
    rec = {1: "batch_review", 2: "detailed_review", 3: "deep_review", 4: "design_review"}[level]
    if special:
        rec = "manual_specialist"
    elif level == 1 and (risk == "high" or v[3] == "low" or v[6]):
        rec = "detailed_review"
    return dict(
        **{k: x[k] for k in ("head", "merge_base")},
        category=f"L{level}",
        type=v[1],
        risk=risk,
        confidence=v[3],
        scope=v[4],
        focus=v[10],
        rule_floor=f"L{lo}",
        reasons=reasons,
        model_level=v[0],
        manual_specialist=special,
        advisory=True,
        review=dict(
            status="triage_only",
            backward_compatible=v[5],
            changes_public_api=v[6],
            introduces_dependency=True if s["dependency"] else v[7],
            regression_test_added=v[8],
            findings=None,
        ),
        recommendation=rec,
        labels=[LEVEL_LABELS[level]] + (["security"] if special else []),
    )


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def predict(item):
    url = os.environ["OCR_LLM_URL"]
    key = os.environ["OCR_LLM_TOKEN"]
    if not key or not url.startswith("https://"):
        raise ValueError("missing provider")
    prompt = Path(__file__).with_name("triage.txt").read_text()
    body = dict(
        model=os.environ["OCR_LLM_MODEL"],
        temperature=0,
        max_tokens=900,
        enable_thinking=False,
        response_format={"type": "json_object"},
        messages=[
            dict(role="system", content=prompt),
            dict(role="user", content=json.dumps([item], ensure_ascii=False)),
        ],
    )
    req = urllib.request.Request(
        url.rstrip("/") + "/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with urllib.request.build_opener(NoRedirect).open(req, timeout=90) as res:
        data = json.loads(res.read(65536))
    result = json.loads(data["choices"][0]["message"]["content"])[item["id"]]
    if not valid(result):
        raise ValueError("invalid response")
    return result


def classify(x, s):
    if not (os.getenv("OCR_LLM_URL") or os.getenv("OCR_LLM_TOKEN")):
        # With no provider, use the deterministic floor without inventing model evidence.
        row = [1, "unknown", "low", None, [], None, None, None, None, None, "Preliminary rule-based assessment."]
        result = route(x, s, row)
        result["review"]["status"] = "rules_only"
        result["model_level"] = None
        return result
    try:
        row = predict({**x, "files": x["files"][:250]})
    except Exception:
        # Never expose provider diagnostics or infer a clean review on failure.
        row = [3, "unknown", "high", "low", [], None, None, None, None, None, "Model unavailable. Review manually."]
        result = route(x, s, row)
        result["review"]["status"] = "model_error"
        result["model_level"] = None
        return result
    return route(x, s, row)


def main():
    env = os.environ
    path = Path(env["RUNNER_TEMP"]) / "routing-input.json"
    if sys.argv[1] == "collect":
        x = collect(env["MERGE_BASE"], env["PR_HEAD"], env["PR_TITLE"])
        s = scan(x)
        x["id"] = env["PR_NUMBER"]
        # Apply rules to every path before bounding the provider request.
        x["files"].sort(key=lambda f: f["path"].startswith(("tests/", "docs/")))
        x["file_count"] = len(x["files"])
        if len(x["files"]) > 250:
            s["oversized"] = True
        x["excerpts"] = git(
            "diff",
            "--no-ext-diff",
            "--no-textconv",
            "-U0",
            x["merge_base"],
            x["head"],
            "--",
            "data_juicer",
            "tools",
            "demos",
            ".github/workflows",
            "pyproject.toml",
        )[:6000]
        path.write_text(json.dumps([x, s]))
        return
    x, s = json.loads(path.read_text())
    result = classify(x, s)
    result["pr"] = int(x["id"])
    result["draft"] = env["PR_DRAFT"] == "true"
    # No literal Markdown fences, mentions or HTML from model output.
    summary = (
        json.dumps(result, indent=2, ensure_ascii=True)
        .replace("`", "\\u0060")
        .replace("@", "\\u0040")
        .replace("<", "\\u003c")
    )
    with open(env["GITHUB_STEP_SUMMARY"], "a") as out:
        print("### Advisory PR triage\n\n~~~json\n" + summary.replace("~", "\\u007e") + "\n~~~", file=out)
    with open(env["GITHUB_OUTPUT"], "a") as out:
        print("labels=" + json.dumps(result["labels"]), file=out)
        print("triage=" + json.dumps(result, ensure_ascii=True), file=out)


if __name__ == "__main__":
    main()
