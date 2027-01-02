# Advisory PR triage and Python review

## Preliminary classification without a model

Set `OCR_MODE=rules` to use local rules even when provider credentials exist. This skips the Python review job and never posts a comment. With both provider secrets absent, the default mode also classifies locally. Set `OCR_LABELS=on` separately to apply labels. Otherwise read the Actions summary.

The highest matching rule wins. A local change defaults to L1, a new operator or feature title raises it to L2, shared framework changes to L3, and a new runtime dependency or executor to L4. Workflow and credential changes require specialist review at L3 or higher. The JSON status is `rules_only`. Model level and confidence are null.

The independent triage job covers drafts, bots, non-Python changes and oversized PRs. It uses the same provider with OCR_TRIAGE_MODEL (default deepseek-v4-pro). Allow the provider to receive public titles, paths and bounded excerpts beyond production Python before enabling the workflow. OCR_MODE=off disables both jobs.

Read the summary or consume needs.triage.outputs.triage as JSON. L1 covers localized changes, L2 covers isolated features, L3 covers shared framework changes, and L4 covers architecture and runtime dependencies. Workflow and credential changes require specialist review. Every path is checked locally. The model sees up to 250 paths and 6000 diff characters. Larger file lists have an L3 floor. Partial credentials, provider errors and malformed predictions produce `model_error` and at least L3 in the summary. This fallback does not set or replace a level label. Findings are null until separately reviewed. Model flags are estimates. Batch candidates still need Codex review and CI. No job approves or merges.

## Optional review labels

Set `OCR_LABELS=on` to enable synchronization independently of comment mode. Leave it unset to disable writes. Create the four level labels listed below and `security` first. Reserve automated writes to these four levels for this workflow because other workflows may use the same `github-actions[bot]` account.

1. A level applied directly in GitHub wins. The latest label event determines who applied it. Unknown ownership is treated as manual. If several manual levels exist, maintainers should keep one.
2. Authors without label access can check one box under **Review level (optional)** in the [PR template](../PULL_REQUEST_TEMPLATE.md). Keep the heading and level codes intact. The choices map to `L1: Small change`, `L2: Operator or feature`, `L3: Core framework`, and `L4: Architecture or dependency`.
3. With no single choice, the next successful triage supplies the level. A failed prediction leaves the existing level in place unless a human specifies a replacement. Only levels last applied by GitHub Actions can be removed automatically.

Body edits and label additions sync from the current PR without calling the model. Clearing the self-assessment leaves the current level until the next successful triage. The separate security checkbox and specialist flags can both add `security`. Only a maintainer should remove it, after resolving the concern and clearing any outstanding request. Unrelated labels are preserved.

The summary and JSON retain the independent risk assessment and rule floors. A chosen level never waives specialist review, CI or approval.

## Maintainer guide

Ask for missing evidence and keep self-assessment optional. Record one next action and one concrete check for the latest head and target branch.

- **Next action:** Resolve unclear scope or prerequisites first. Distinguish waiting for `Testing` approval from a queued run, a failure, a cancellation, or missing checks. Testing access is a separate decision for an authorized maintainer; triage does not grant it.
- **Review depth:** Use L1–L4 as advice and honor a specialist flag at any level. An L1 change is a candidate for short review only if the relevant diff is complete, a small example and a boundary case cover the behavior, and no shared effects remain unexplained. Ask a domain reviewer when local evidence is insufficient, check callers and compatibility for shared changes, and settle design alternatives and migration for architectural changes.
- **Before approval:** Verify which tests actually ran on the current head and check unresolved discussions. Reassess after a new push. Approval and merging still follow the repository's existing rules.

## Python correctness review

`ai-review.yml` runs OpenCodeReview v1.15.3 on non-draft, non-bot PRs to `datajuicer/data-juicer:main`. Opening, reopening, marking ready or pushing schedules a review. It is meant to be **non-required** in branch protection. An incomplete review fails visibly instead of claiming the diff is clean.

## Rollout

1. Confirm the approved OpenAI-compatible provider is reachable from GitHub-hosted runners and accepts public PR data, including fork contributions. Both diff and supporting code may be sent. Use a dedicated, quota-limited account, not a maintainer's personal key. Configure repository secrets `OCR_BASE_URL` (HTTPS API root, typically ending in `/v1`) and `OCR_API_KEY`. No local shell settings carry over to Actions. Optional variable `OCR_MODEL` overrides `deepseek-v4-pro`.
2. Leave `OCR_MODE` unset for a trial. Read the Actions summaries; these are visible to readers of the public repo. No PR comment is posted. Record missed regressions, useful vs. incorrect comments, incomplete coverage, time and provider usage on a representative set of PRs. Check at least one fork and one synchronize event.
3. Set repository variable `OCR_MODE=comment` only after reviewing those results. This enables one sticky advisory comment on eligible PRs, no approval or change request. No initial clean comment. A subsequent completed clean run updates a prior advisory; aborted/skipped runs leave the old SHA visible. `OCR_MODE=off` skips future runs. Cancel any active runs separately.

## Boundaries

The workflow uses `pull_request_target` to load trusted base automation, including on fork PRs. It checks out only the event base SHA. The PR head is fetched as Git objects, never checked out, built, imported or tested. Do not install PR dependencies or run PR scripts here. The release executable must match the pinned GitHub SHA-256. Only the OCR and triage inference steps get model credentials. The comment job has no checkout. The label job loads only the helper from the trusted base commit. Neither write job receives model secrets. It checks the current PR before posting. No raw JSON, provider errors, tool traces or suggested patches are uploaded.

At most four production Python files under `data_juicer/` and 800 added plus deleted lines, serial low-effort review, native filtering enabled. The 130,000-token budget is soft: the current round, a final submission round and filtering can exceed it. Use provider quotas for actual cost control. Any change author can trigger runs, including on forks. Review-limit warnings suppress publication even when OCR reports `complete`. Without such warnings, over-budget results can surface findings but cannot produce an empty summary.

## Rules and evidence

`scope.py` combines `correctness.md` with the `project` section of `profiles.md` and matching operator, library and intent sections for each file. For example, `fix(mapper): ...` changing a regular expression selects `project`, `mapper`, `fix` and `text`. Only predefined tags are selected, not arbitrary title text. Keep section headings in the form `## tag` (lowercase letters), add a routing test in `test_scope.py`, and phrase checks as questions to verify against existing behavior. The OCR preview and completed file set must match the intended scope.

`report.py` shows at most three `bug` findings overlapping added lines. Each must include `Trigger:`, `Expected:` and `Actual:` in that order; `Fix:` is optional. Low-impact discrepancies are welcome. Severity only ranks candidates and is not displayed. These checks validate structure and location, not factual accuracy. Maintainers decide whether the example is valid and whether a fix is warranted. No findings does not mean the PR is correct.

Local checks from the repository root (no credentials): `python3 -B -m unittest discover -s .github/review`, `node --test .github/review/test_labels.cjs` and `actionlint .github/workflows/ai-review.yml`.
