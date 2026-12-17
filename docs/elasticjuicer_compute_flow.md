# Compute Flow for Ray

`RayExecutor` and `PartitionedRayExecutor` use the same optional scheduling
module. Set `compute_flow` at the top level, alongside `partition` and
`checkpoint`. The executor owns data layout, checkpoint boundaries, recovery
and export. Compute Flow schedules the operators in each eligible interval
using one job-wide GPU budget.

For eligible intervals, a fixed pool of GPU workers keeps the
interval's operator instances resident. Different input batches can be at
different stages of the original operator sequence. The driver assigns idle
workers to stages according to ready/in-flight rows, observed service cost and
queue age. Each operator uses the existing `RayAdaptiveMapperActor`, including
its independent local batch controller, OOM retries and recovery behavior.

## Automatic planning for linear GPU stages

For a single GPU node, use the following settings with retry-safe batched
CUDA Mappers that support lazy loading. The default remains disabled.

```yaml
executor_type: ray_partitioned
op_fusion: false
skip_op_error: false
partition:
  mode: manual
  num_of_partitions: 4
compute_flow:
  enabled: true
  max_gpus: 2
```

This recipe keeps four logical partitions and uses at most two GPUs across
the job. For a single ordered dataset, use the same policy with `ray`.

```yaml
executor_type: ray
op_fusion: false
skip_op_error: false
compute_flow:
  enabled: true
  max_gpus: 2
```

Top-level `enabled: true` defaults to automatic planning. Supply the mapping
on the CLI with `--compute_flow='{"enabled":true,"max_gpus":2}'`.
Set `enabled: false` or omit the section to keep the usual execution path.
Sample tracing, operator fusion and shared stage-profile seeding are unsupported
while Compute Flow is active. Automatic planning requires a linear sequence
of Mappers and Filters without global convergence or shared-schema barriers.

Older `ray_partitioned` recipes can continue using `partition.compute_flow`.
That spelling keeps its original manual default and whole-dataset optimization
when checkpoints are off. To migrate a manual recipe, move the options to
the top level and add `auto_plan: false`. Choose one location per recipe.
Resume an existing job with its original recipe and CLI arguments.

Each CUDA Mapper declares `_supports_adaptive_batching = True` and
`elastic_juicer_lazy_model = True`. Its constructor must leave the model
unloaded. Implement idempotent `elastic_juicer_load_model()` and
`elastic_juicer_release_model()` hooks. The actor releases the previous model
before loading the next one and retains a separate microbatch controller per
stage. An optional `elastic_juicer_oom_cleanup()` hook clears backend state
before a retry. Model code must preserve row order and allow sample replay.

The executor plans each contiguous CUDA Mapper chain on its actual input.
CPU Mapper and Filter stages run through Ray Data. Checkpoints separate
chains, including after resume. Automatic mode requires a supported resident
chain and fails if it cannot be admitted. This avoids running a lazy Mapper
without loading its model. Use `auto_plan: false` for manual mode.

### Profiling and cache reuse

With `probe_policy: auto`, a chain with at least `probe_min_rows` (32,768 by
default) profiles up to `probe_rows` (32 by default) on a dedicated GPU.
The probe measures cold loads, releases, reloads, peak memory and throughput
at candidate microbatch sizes up to the configured limit. It selects the
fastest feasible size. Use `always` to request profiling even for small inputs
or `off` to skip throughput sampling. Without a profile, an exclusive worker
starts an uncalibrated model at one row, checks actual memory during execution
and grows batches up to the operator cap. Sharing a GPU still requires memory
admission, even with performance sampling off.

The job's `gpu_probe_results.json` records measurements. Automatic mode also
stores reusable reports in `.ej-resident-profiles` beside the job directory.
Set `profile_cache_dir` to a trusted directory to share reports across jobs.
Reuse checks input contents, sample policy, operator code and configuration,
model assets, runtime and GPU identity. Hashing inputs and weights costs I/O.
Unknown identities disable reuse. Older report versions are remeasured.
Set `compute_flow.reuse_profile: false` to measure a fresh profile without
fingerprinting the dataset or model files. In this mode omit `profile_cache_dir`.
The same scans are skipped for unseeded random samples, `probe_policy: off`
and automatic probes below the row threshold.

Ordinary partitioned GPU preflight first checks the job-local report against
operator configuration, hardware and probe settings. A hit needs no input
reads. Only missing measurements require a bounded sample. This lightweight
cache assumes that input and model contents are stable within a job. It is
kept separate from the strict reusable profiles. Partition integrity checks
for checkpoint recovery remain independent of GPU profiling.
Ordinary `ray` jobs continue to use Ray Data without adding a GPU probe.

For ordinary GPU preflight, `partition.gpu_probe_oom_policy: adaptive` opts
eligible retry-safe Mappers into smaller batches after OOM. The default is
`fail`. Set `partition.gpu_probe_profile_configured_ops: false` to skip ordinary
profiling for operators with explicit resources. Automatic planning needs its
own memory checks regardless of this setting.

### Worker allocation and switching

The planner respects free CPU and GPU resources, reserves an input CPU and
caps allocations at `max_gpus` when set. The default is one actor per GPU.
With `actors_per_gpu: N`, each worker reserves 1/N GPU and the aggregate
estimated memory must fit `memory_fraction_limit`. Ray fractions do not
isolate physical memory. Explicit `workers`, `stage_slots` and
`max_inflight_batches` override automatic sizing within the resource budget.

Dynamic mode prefers idle workers that already hold the requested model.
For extra workers, it compares estimated queue completion times with the
cost of switching models and returning to a stage with incoming work.
`min_gain_seconds` sets the required net saving. A stage without a worker
can always receive its first worker. Use `mode: static` for fixed stage slots.
Inspect the `auto_plan`, lease and completion events in `events.jsonl` for the
resolved allocation, probe decisions, model switches and local OOM retries.

## Manual configuration

Manual mode requires adaptive batching. The following example keeps two
workers resident and uses each operator’s configured batch limit.

```yaml
executor_type: ray_partitioned
op_fusion: false
skip_op_error: false
elastic_juicer_adaptive_batching: true
elastic_juicer_profile_seed: false
partition:
  # Keep the existing partition mode, size and execution_group_size settings.
  gpu_preflight_enabled: true
compute_flow:
  enabled: true
  auto_plan: false
  workers: 2
  batch_size: auto
  max_inflight_batches: 8
  max_batch_bytes: 134217728
  memory_fraction_limit: 0.8
  interval_seconds: 0.5
  starvation_seconds: 5.0
```

Each selected operator must be a batched CUDA Mapper supporting Ray actors and
explicitly opted into adaptive batching (`adaptive_batching: true` or its class
capability). This asserts row/order preservation, slice independence and retry
safety. Set `skip_op_error: false`. Operators must preserve the executor's
internal routing columns and support multiple operator instances in one process.
External side effects need operator-owned idempotency.

Manual mode selects a whole checkpoint interval only when **all**
its operators qualify. Filters, CPU operators, dataset-level operations,
per-operator runtime environments and error-skipping use the existing Ray Data
path. Selection happens before resident execution. A failure after resident work
starts fails the interval; it never silently replays the interval through another
execution path.

Pool admission and readiness also happen before submitting any mapper work.
The executor collects unreachable Ray Data actor handles at this handoff and
waits for resource release. Insufficient capacity, unavailable resources or a
readiness timeout select the existing Ray Data path after releasing the owned
pool. Operator-initialization exceptions and user interrupts still propagate;
they are not treated as resource unavailability. Other jobs' actors are never
stopped to make room.

## Partitions, checkpoint barriers and resume

With `ray`, the execution interval is the full pipeline. With
`ray_partitioned`, top-level scheduling honors the requested partition layout
even when checkpointing is off. Execution groups can share a worker pool.
The executor processes groups sequentially so increasing the partition count
does not multiply the GPU budget. Global operations retain their existing
barriers in manual mode.

Logical partition IDs remain attached to every row until the existing checkpoint
manager saves each partition. Internal sequence IDs additionally check row order
and row conservation after every resident stage, then disappear from the result.
Completed batches are returned in input order as a materialized Ray Dataset.
The existing exporter and checkpoint manager consume that Dataset normally.

The scheduler never crosses a checkpoint boundary. With `every_op`, each interval
contains one operator: no cross-stage compute flow is possible. With an existing
multi-operator checkpoint interval (for example `every_n_ops`), batches can flow
through those operators concurrently on different workers. Enabling compute flow
does not change checkpoint frequency or merge existing boundaries.

In manual mode a pool is reused across consecutive logical execution groups when their operator
interval, stage identities and resource requirements match. A different interval
replaces the pool. The pool is released before a legacy/global-operation path,
final export, and on all normal or exceptional exits from `run()`.

On resume, the executor validates the saved partition boundaries and input
hashes. For a linear compute-flow recipe it restores each partition from its
latest readable checkpoint and exports completed partitions directly. It probes
and plans each remaining interval on that partition's actual input, using the
same shared-pool admission and fallback rules as the initial run. Partitions
resume sequentially so each can use the configured GPU budget.

## Manual resource admission

For eligible grouped runs, GPU preflight measures the current input instead
of reusing the saved report for admission. If no GPU probe timeout is set, each
probe task has a 600-second limit, including time waiting for Ray resources.

The executor checks the ordinary Ray Data actor minimums separately for each
checkpoint interval that can use the shared pool. An interval can run on the
resident pool even when independent Ray Data actor pools would exceed cluster
capacity. If that resident pool cannot start, the executor fails the interval
before submitting ordinary mapper work. Split the stages with checkpoints,
reduce worker requirements, or add resources if this happens.

By default each resident worker reserves one whole GPU and the maximum CPU requirement of
its operators. `workers` controls the **shared** worker count for a selected
interval, replacing the separate per-operator actor counts there. Existing actor
counts still apply to fallback intervals. The executor never allocates both kinds
of GPU pool for the same interval. At least one CPU remains available for Ray Data
metadata, input preparation and checkpoint/export tasks.

For the default co-resident policy, GPU preflight must provide a measured memory fraction for every selected
operator. The sum of those complete per-operator peak estimates must be at most
`memory_fraction_limit`. This conservative admission rule includes all models
and sums activation estimates even though each actor runs only one stage at a
time. Missing estimates or an excessive sum select the legacy path. Scheduling
fractions alone are not treated as proof that models fit together.

The first version supports a single GPU node with hardware matching the preflight
measurements. Multiple GPU nodes use the existing path. Preflight estimates do
not guarantee future inputs will fit: local adaptive retries remain necessary,
and model-construction failures abort the interval. The pool size stays fixed during each interval. Shared stage-profile seeding is rejected
when compute flow is enabled because co-resident resource envelopes need separate
compatibility validation.

`max_inflight_batches` bounds admitted batches, while `max_batch_bytes` bounds
each Arrow input/intermediate batch. Completed blocks retained by the materialized
Dataset and operator temporary allocations are outside this in-flight budget.
There is no claim of bounded total dataset storage or physical VRAM from these
Arrow limits.

`batch_size: auto` (the default) uses the largest configured operator batch size
in the selected interval for transport. Each operator still uses its own
`op.batch_size` cap and adaptive microbatch controller, so smaller-cap operators
slice that transport batch locally. An explicit positive integer sets a fixed
transport batch size. A value below an operator's cap limits its actual batches
and adaptive exploration; the executor warns about this choice and records the
resolved transport size and operator caps in the interval event. Small explicit
sizes also increase task and output-block counts. The existing byte limit still
applies to input and intermediate batches, including with `auto`.

## Scheduling and diagnostics

`mode: dynamic` is the default. Ready and in-flight row counts are weighted by
smoothed seconds per input row. Each actor/stage's first nonempty observation is
excluded as warmup. Targets update no more often than `interval_seconds`, with
`hysteresis_workers` (default 1) reducing small changes. `ewma_alpha` defaults to
0.25. Running work finishes normally; idle workers may borrow tasks, and queue-age
priority prevents starvation. Targets never overwrite local batch/OOM state.

`mode: static` assigns fixed worker slots to stages as an experimental control.
It requires at least one worker per stage; otherwise the interval uses the
existing execution path. Static mode uses identical data transport and local
adaptive batching. `startup_timeout_seconds` defaults to 120 and is one shared
budget for pool admission, resource release and actor readiness (with no separate
five-second resource-wait cap). `task_timeout_seconds` defaults to 600; a timeout
after submitting mapper work fails the interval rather than replaying it.

Each run has a unique directory under `work_dir/compute_flow/`, preserving failed
run evidence across resume. `events.jsonl` records actual pool instances,
plan epochs, actor leases, completed stages, local OOM counts and fallback reasons.
`summary.json` records executed intervals, pool reuse and controller totals;
its directory is also available in `cfg._resolved_compute_flow_summary["artifact_dir"]`.
The failure field describes resident execution
failures; job state remains in the executor's existing event log.

## Verification

```bash
PYTHONPATH=.:tests python -m pytest -q \
  tests/core/elasticjuicer/test_auto_plan.py \
  tests/core/elasticjuicer/test_compute_flow.py \
  tests/core/elasticjuicer/test_ray_compute_flow.py \
  tests/core/elasticjuicer/test_partition_compute_flow.py
```

The transport tests run both public Ray executors with real local
Ray workers, logical GPU reservations, injected preflight estimates and injected
OOMs. They check output/order equality with the disabled path, model-instance
reuse, reassignment, local retry isolation, checkpoint barriers, completed and
partial-checkpoint resume, mixed Ray Data/resident intervals with deferred cyclic
GC, admission/readiness fallback, resource cleanup, automatic transport sizing
and explicit small-batch overrides.

These CPU-arithmetic tests do not establish physical GPU compatibility or
throughput improvements. Earlier standalone resident-DAG measurements do not
validate this integrated path. Real-model GPU and repeated end-to-end performance
comparisons remain required before recommending it as a default.
