---
name: data-juicer
description: Discover Data-Juicer operators and configuration, validate a recipe, try processing or analysis, and inspect job artifacts.
---

# Data-Juicer

Start in the execution environment. For MCP use the server's tool list and `overview`. In Python, start with the installed version.

```python
import data_juicer as dj

print(dj.overview())
print(dj.overview("ops"))
```

## Discover

1. Check a few authorized input rows for field names, types and missing values. Verify local paths. A missing dataset path may be interpreted as a remote dataset.
2. Search with `dj.ops.search("text length", op_type="filter", top_k=5)`. Inspect candidates with `dj.ops.describe(name, include_common=True)`. Check execution modes, input keys, resource needs and conditional parameters. A registered operator may require additional dependencies or hardware.
3. Use `dj.overview("config")` to find groups, then `dj.config.list(group)` and `dj.config.describe(key)`. Follow returned `option_keys` for nested choices. Inspect `executor_type` for output formats and backend run options.

## Validate and try a sample

Use a recipe mapping or YAML path with a small sample, a fresh job ID and a distinct output path. Keep outputs outside input directories.

- Run `dj.recipe.validate(source)` before processing. For analysis pass `operation="analysis"` and check which steps contribute statistics or tags.
- Read every issue. Fix invalid settings. Resolve incomplete operator or class references in the target environment. Review warnings even for a valid recipe. Unknown step parameters can still reach the operator.
- Static validation skips recipe-specified Python plugins. For trusted local extensions use `dj.config.init_configs(["--config", "trial.yaml"], load_configs_only=True)` in a fresh interpreter, then inspect the registered name. Loading plugins executes code.
- Use `dj.recipe.run(source)` for processing or `dj.recipe.analyze(source)` for statistics. Analysis measures filters without removing rows. Compare actual outputs and edge cases before scaling up.

MCP accepts a recipe object in `source`. Call `recipe_validate`, then `recipe_run` or `recipe_analyze`. Install plugins in the server environment first.

## Inspect a job

Use the resolved directory including the job ID. A known ID allows progress checks from a second process. `dj.overview("job")` describes available readers. MCP uses names such as `job_status`.

- Check `dj.job.status(work_dir)` for recorded progress and artifacts. Confirm liveness and exit codes on the host. A stale start event can survive a crash.
- Read `dj.job.events(work_dir, limit=10)`. Pass the returned cursor as `after` for new events. A new stream requires a fresh cursor. Verify recovery independently of recorded checkpoint paths.
- Enable `open_monitor` before a run for host samples. Utilization is a fraction and memory is in MiB. Other processes can affect readings.
- Logs and traces may contain raw data. Inspect them only with permission. For local sample traces enable `open_tracer`, select `op_list_to_trace` and bound `trace_num`.
- Report input and output counts, artifact locations, the scope of the run and any remaining uncertainty.
