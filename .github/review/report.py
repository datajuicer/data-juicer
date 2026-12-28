"""Reduce an OCR report to one non-blocking comment. Never publish raw model logs."""

import json
import os
import re
import subprocess
import textwrap
from pathlib import Path


def changed_lines(base, head, path):
    diff = subprocess.check_output(
        ["git", "diff", "--no-ext-diff", "--no-textconv", "-U0", base, head, "--", path], text=True, errors="replace"
    )
    for start, count in re.findall(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,(\d+))? @@", diff, re.M):
        yield from range(int(start), int(start) + int(count or 1))


def evidence(content):
    # Validate the presence of an example, not its truth. Maintainers make the decision.
    text = " ".join(content.split()).replace("`", "'").replace("@", "＠")
    if len(text) > 1400:
        return None
    fields = re.split(r"\b(Trigger|Expected|Actual|Fix):\s*", text, flags=re.I)
    labels = [name.title() for name in fields[1::2]]
    values = [value.strip() for value in fields[2::2]]
    required = ["Trigger", "Expected", "Actual"]
    if fields[0] or labels not in (required, required + ["Fix"]):
        return None
    if any(not value.strip(" .") for value in values) or values[1].rstrip(".") == values[2].rstrip("."):
        return None
    return "\n".join(textwrap.fill(f"{label}: {value}", 96) for label, value in zip(labels, values))


def render(report, base, head, expected_files=None):
    manifest = report["manifest"]
    coverage = manifest["coverage"]
    limit_warnings = {"review_limit_reached", "token_budget_reached"}
    limited = any(w.get("type") in limit_warnings for w in report.get("warnings") or [])
    if limited or report["status"] != "complete" or coverage["failed"] or not coverage["completed"]:
        raise ValueError("Incomplete or budget-limited review; withholding comments")
    if manifest["input"]["exact_range"] != f"{base}..{head}":
        raise ValueError("Unexpected review range")
    files = {item["path"] for item in coverage["completed"]}
    if expected_files is not None and files != expected_files:
        raise ValueError("Completed files differ from the verified scope")
    lines = {}
    findings = []
    seen = set()
    priority = ["critical", "high", "medium", "low"]
    candidates = [
        c for c in (report.get("comments") or []) if c.get("category") == "bug" and c.get("severity") in priority
    ]
    for item in sorted(candidates, key=lambda c: priority.index(c["severity"])):
        path = item["path"]
        if path not in files or not re.fullmatch(r"data_juicer/[\w./-]+\.py", path):
            continue
        start, end = item["start_line"], item["end_line"]
        if not (0 < start <= end and end - start <= 20):
            continue
        detail = evidence(item["content"])
        if not detail or detail in seen:
            continue
        if path not in lines:
            lines[path] = set(changed_lines(base, head, path))
        region = set(range(start, end + 1))
        overlap = region & lines[path]
        if not overlap:
            continue
        findings.append(f"`{path}:{min(overlap)}`\n\n```text\n{detail}\n```")
        seen.add(detail)
        lines[path] -= region
        if len(findings) == 3:
            break
    if not findings and report["summary"]["total_tokens"] > int(os.environ.get("REVIEW_BUDGET", "130000")):
        raise ValueError("Over-budget review; withholding empty summary")
    title = f"### Data-Juicer · AI review `{head[:12]}`\n\nAdvisory only · {len(files)} Python file(s) reviewed."
    return title + "\n\n" + "\n\n".join(findings or ["No findings met the publication threshold."]), len(findings)


if __name__ == "__main__":
    temp = Path(os.environ["RUNNER_TEMP"])
    data = json.loads((temp / "review.json").read_text())
    files = {entry["path"] for entry in json.loads((temp / "policy.json").read_text())["rules"]}
    body, count = render(data, os.environ["MERGE_BASE"], os.environ["PR_HEAD"], files)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        print(body, file=summary)
        print(f"\nTokens reported by OCR: {int(data['summary']['total_tokens'])}", file=summary)
        print(f"Raw comments: {len(data.get('comments') or [])}; shown: {count}", file=summary)
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("review=" + json.dumps({"body": body, "count": count}), file=output)
