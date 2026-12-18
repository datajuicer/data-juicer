---
name: data-juicer
description: Use Data-Juicer (DJ) to discover operators, develop or validate recipes, process or analyze data, and inspect local execution progress, events and logs.
---

# Data-Juicer

Check the active DJ environment before drafting a recipe. If these imports fail, identify the installed version and available entry points.

```python
from data_juicer import catalog, recipe

print(recipe.__file__)
print(catalog.overview())
```

## Choose the operation

Inspect a few records for field names, types and missing values. If text lives in `body`, set `text_keys: body` globally. Use `text_key` for a step override. Verify local paths first. A missing `dataset_path` can be interpreted as a remote dataset.

- Search narrowly with `catalog.operators.search("text length", op_type="filter", top_k=5)`. Inspect a candidate with `catalog.operators.describe(name, include_common=True)`. Check `capabilities.executors` and, for analysis, `produces_stats` or `produces_meta`. Check `extra_params_by_value` on selector parameters for conditional arguments.
- Use `catalog.global_config.list(group)` and `catalog.global_config.describe(key)`. Follow returned `option_keys` for nested choices. Look up `executor_type` and inspect `details` for backend-specific run options and output formats. Registration alone says little about available models, hardware or file access.

## Check the recipe

Use a mapping or YAML file. A small local trial can use `dataset_path`, a fresh `work_dir`, a distinct `export_path`, `np: 1`, and an ordered `process` list such as `[{"text_length_filter": {"min_len": 4}}]`. Keep trial outputs outside input directories.

Call `recipe.validate(mapping)` or `recipe.validate(path)`. Read **every** issue.

- `invalid` — fix the reported path, using the field description or YAML line and column, then recheck.
- `valid` — inspect warnings too. An unrecognized step argument may pass through unchanged. Correct typos and verify intentional extensions.
- `incomplete` — identify each unresolved operator or class. Static validation skips recipe-specified plugins. Check for misspelled names even when custom paths are present.

## Extend only when needed

For a project-local transform, create a standalone Python file with a unique module and registration name. Adapt this example to the input contract.

```python
from data_juicer.ops.base_op import OPERATORS, Mapper

@OPERATORS.register_module("project_trim_mapper")
class ProjectTrimMapper(Mapper):
    def process_single(self, sample):
        sample[self.text_key] = sample[self.text_key].strip()
        return sample
```

Set `custom_operator_paths` to a list of file paths and use the registered name in `process`. Resolve relative paths from the execution directory. Loading executes Python code. For trusted, authorized extensions, check a YAML recipe in a disposable interpreter before running data through it.

```python
from data_juicer import catalog, recipe
from data_juicer.config import init_configs

init_configs(["--config", "trial.yaml"], load_configs_only=True, exit_on_error=False)
print(catalog.operators.describe("project_trim_mapper"))
print(recipe.validate("trial.yaml"))
```

Review the newly resolved parameters and issues. Start a fresh process for the sample run and after each edit to avoid duplicate imports and stale registrations. Test positive, negative and boundary examples.

## Run and verify

- Processing uses `recipe.run(source)`. Check the actual exported rows, fields, and edge cases against expectations before scaling up. Separate data files from statistics sidecars.
- Analysis uses `recipe.analyze(source)`. It measures filter statistics without applying the filter. To analyze processed rows, read the exported data in a separate recipe. Look for the statistics sidecar and the job's `analysis/overall.csv`. A mapper-only recipe may produce no statistics.
- Report the recipe, observed counts, output locations and remaining uncertainty. Distinguish a sample trial from a full run and a fresh run from verified checkpoint recovery.

## Observe local processing and analysis

For a fresh long run, use the host's background execution tool if available. Keep its process handle. With `dj-process --config recipe.yaml --work_dir jobs --job_id trial-01`, read `jobs/trial-01` from a separate process with access to the same directory. Choose a unique ID for each fresh run.

- `dj-observe status jobs/trial-01` gives the last recorded phase and local step counts. Check the host for liveness and exit status. A stale `started` event can survive a process crash.
- `dj-observe events jobs/trial-01 --limit 10` returns recent events. Pass the returned cursor to `--after` for incremental reads. A step count measures executed operators. Avoid inferring wall-clock or row completion percentages.
- `dj-observe logs jobs/trial-01 --tail 20` reads the main log. Pass `--log-dir` for a custom `event_log_dir`. Treat log contents as potentially sensitive data.
- `dj-observe metrics jobs/trial-01 --limit 5` reports completed steps and their input rows per second. To collect live host samples, set `open_monitor: true` before execution. Shared CPU, memory and GPU readings include other jobs.
- `dj-observe traces jobs/trial-01 --operator text_length_filter --limit 3` reads sampled data. For authorized local processing, set `open_tracer: true`, select operators with `op_list_to_trace` and restrict collection with `trace_num`. Inspect raw samples only when needed.
- Find analysis reports and output files in the status response's `artifacts`. Use `events --kind checkpoint` to check recorded saves and loads. Verify successful recovery separately.

For Python equivalents see `catalog.overview()["observation"]`. Observation reads existing files and requires no DJ server.
