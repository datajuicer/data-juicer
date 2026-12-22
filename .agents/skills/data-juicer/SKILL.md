---
name: data-juicer
description: Use Data-Juicer (DJ) to clean, filter or analyze datasets, write and validate recipes, check operator dependencies, run jobs and inspect results.
---

# Data-Juicer

Use the public Python API for local work, including YAML recipes. For a requested shell command see [CLI alternatives](#cli-alternatives). If execution belongs on a DJ MCP server, use [MCP](#mcp) for discovery, validation and execution in that environment.

## Discover and build a recipe

```python
import data_juicer as dj

print(dj.overview())
print(dj.ops.search("text length", op_type="filter", top_k=5))
```

- Inspect a few authorized rows for column names, types and missing values. Verify local paths first. DJ can interpret a missing dataset path as a remote dataset.
- Use `dj.overview("ops")` for signatures and `dj.ops.describe(name, include_common=True)` for parameters, defaults and supported modes. Check uncertain behavior on boundary samples.
- Find recipe fields with `dj.overview("config")`, `dj.config.list(group)` and `dj.config.describe(key)`. Follow `option_keys` for nested choices. Set `text_keys` globally or `text_key` per step for non-default text columns. Use `keep_stats_in_res_ds: false` to keep computed statistics out of output rows. A separate `*_stats.jsonl` file may still be created.
- Keep outputs outside input directories. For a sandboxed local CPU trial, use a writable project cache from the first run. For example:

```yaml
np: 1
ds_cache_dir: ./.cache/datasets
work_dir: ./jobs
```

## Validate and prepare dependencies

Use the same YAML path or Python mapping throughout. For analysis pass `operation="analysis"` to validation.

```python
source = "recipe.yaml"
print(dj.recipe.validate(source))
print(dj.recipe.dependencies(source))
```

- Review every issue, including warnings about unknown step parameters. Resolve invalid settings and incomplete references before running. Static checks skip recipe plugins. Only load trusted extensions. Loading them executes code.
- Inspect `missing`, `conflicts` and `unresolved`. This checks direct distributions in the current interpreter. Check model files, hardware and remote workers separately.
- For a check-only request, report findings and stop. Resolve conflicts and unverified sources before installation. If packages are missing, the recipe is trusted and installation is authorized, call `dj.recipe.install(source)`. It uses uv in the current interpreter, respects offline package sources and returns a fresh report. Check that report before running.

## Run and verify

- Call `dj.recipe.run(source)` for processing or `dj.recipe.analyze(source)` for statistics and tags. Analysis measures filters without removing rows.
- The local executor normally returns a dataset. Locate the job separately. DJ appends the job ID to the configured work directory. Use the ID recorded for this run, or set a fresh `job_id` in the recipe before validation. For example, with `work_dir: ./jobs` and `job_id: trial-01`, call `dj.job.status("jobs/trial-01")` and `dj.job.events("jobs/trial-01", limit=10)`.
- Pass the returned cursor as `after` for new events. Confirm liveness on the host if progress stalls.
- Use `dj.overview("job")` for other readers. Enable `open_monitor` before a run for host metrics. Logs and traces can include raw data. Inspect them only with permission.
- Verify actual outputs against expected rows and edge cases. Report input and output counts, artifact paths and any limitations.

## CLI alternatives

For shell scripts or command-line reproduction, use the same trusted YAML in the same environment. Choose the command for the requested action. The CLI loads recipe plugins.

| Python | Shell |
| --- | --- |
| `dj.recipe.install(source)` | `dj-install --config recipe.yaml` |
| `dj.recipe.run(source)` | `dj-process --config recipe.yaml` |
| `dj.recipe.analyze(source)` | `dj-analyze --config recipe.yaml` |

## MCP

Discover the connected server's tools with `overview`. Use `ops_search`, `ops_describe`, `config_list` and `config_describe` against its registry. Paths must be accessible to the server.

Pass the recipe **object** as `source` to `recipe_validate` and `recipe_dependencies`. Report missing server packages or plugins for provisioning there. Installing packages on the client cannot prepare the server. For an authorized run, pass the same object to `recipe_run` or `recipe_analyze`, then use the returned `work_dir` with `job_status` and `job_events`.
