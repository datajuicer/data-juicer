"""Profile supported resident mappers on the same selected source rows used by the pipeline."""

import math
import statistics
import time
from copy import deepcopy

import pyarrow as pa
import ray

from data_juicer.core.elasticjuicer.oom import is_oom_error
from data_juicer.core.elasticjuicer.ray_adaptive_mapper import adaptive_batching_enabled
from data_juicer.core.executor.gpu_memory_probe import (
    _MEMORY_HEADROOM,
    _batch_to_rows,
    _construct_probe_op,
    _measure_cuda_call,
    _op_spec,
    _rows_to_batch,
    calculate_resource_plan,
)


def _run_candidate_rows(op, rows):
    """Use the resident actor's mapper contract, including Arrow-returning mappers."""
    from data_juicer.ops.base_op import TAGGING_OPS
    from data_juicer.utils.constant import Fields

    output = []
    for offset in range(0, len(rows), op.batch_size):
        batch = _rows_to_batch([deepcopy(row) for row in rows[offset : offset + op.batch_size]])
        if op._name in TAGGING_OPS.modules and Fields.meta not in batch:
            batch[Fields.meta] = [{} for _ in range(len(next(iter(batch.values()))))]
        result = op.process_batched(batch)
        output.extend(result.to_pylist() if isinstance(result, pa.Table) else _batch_to_rows(result))
    return output


def measure_stage(spec, rows, repeats, warmups, fraction_limit, density):
    import torch

    op = _construct_probe_op(spec)
    requested = min(spec["batch_size"], len(rows))
    caps = sorted({1, requested, *(size for size in (2, 4, 8, 16, 32) if size < requested)})
    sync = torch.cuda.synchronize

    def timed(hook):
        sync()
        started = time.perf_counter()
        hook()
        sync()
        return time.perf_counter() - started

    cold = timed(op.elastic_juicer_load_model)
    release = timed(op.elastic_juicer_release_model)
    reload = timed(op.elastic_juicer_load_model)
    trials, best_rate, best = [], 0, None
    for cap in caps:
        op.batch_size = cap

        def trial():
            output = None
            durations = []
            for i in range(max(1, warmups) + repeats):
                sync()
                start = time.perf_counter()
                output = _run_candidate_rows(op, rows)
                sync()
                if i >= max(1, warmups):
                    durations.append(time.perf_counter() - start)
                if len(output) != len(rows):
                    raise ValueError("resident profiling requires a row-preserving mapper")
            return output, statistics.median(durations)

        torch.cuda.reset_peak_memory_stats()
        try:
            (output, seconds), memory = _measure_cuda_call(trial)
        except Exception as error:
            if not is_oom_error(error):
                raise
            trials.append(dict(batch=cap, status="oom"))
            break
        if math.ceil(_MEMORY_HEADROOM * memory["measured_memory_mb"]) <= memory["total_mb"]:
            envelope = calculate_resource_plan(memory["measured_memory_mb"], memory["total_mb"], density)
            feasible = envelope["memory_fraction"] * density <= fraction_limit
        else:
            feasible = False
        rate = len(rows) / max(seconds, 1e-9)
        trials.append(
            dict(
                batch=cap,
                rows_per_second=rate,
                measured_memory_mb=memory["measured_memory_mb"],
                status="eligible" if feasible else "memory_limit",
            )
        )
        if feasible and rate > best_rate:
            best_rate = rate
            best = dict(rows=output, batch=cap, metrics=memory, seconds=seconds)
    if best is None:
        raise ValueError(f"No measured batch fits the resident memory budget: {trials}")
    best["profile"] = dict(
        construction=0,
        initialization=cold,
        warmup=0,
        steady_total=best["seconds"],
        steady_batch_seconds=best["seconds"] / math.ceil(len(rows) / best["batch"]),
        steady_rows_per_second=best_rate,
        output_ratio=1,
        warmup_batches=max(1, warmups),
        steady_batches=repeats,
    )
    best["resident"] = dict(cold=cold, release=release, reload=reload, trials=trials)
    return best


def measure_admission(spec, rows):
    """Check the minimum executable microbatch in one pass, without a throughput sweep."""
    op = _construct_probe_op(spec)
    op.batch_size = 1

    def first_pass():
        op.elastic_juicer_load_model()
        return _run_candidate_rows(op, rows)

    output, metrics = _measure_cuda_call(first_pass)
    if len(output) != len(rows):
        raise ValueError("resident admission requires a row-preserving mapper")
    return dict(rows=output, batch=1, metrics=metrics)


def run_resident_probe(probe, ops, candidates, source_rows, *, admission_only=False):
    gpu = list(candidates)
    if gpu != list(range(gpu[0], gpu[-1] + 1)):
        raise ValueError("auto planning currently requires one contiguous resident GPU region")
    first, last = gpu[0], gpu[-1]
    gpu_ops = ops[first : last + 1]
    for op in gpu_ops:
        if (
            not adaptive_batching_enabled(op, True)
            or op.skip_op_error
            or op.runtime_env
            or not op.use_ray_actor()
            or "ray" not in op._supported_exec_modes
            or not getattr(op, "elastic_juicer_lazy_model", False)
            or not callable(getattr(op, "elastic_juicer_load_model", None))
            or not callable(getattr(op, "elastic_juicer_release_model", None))
        ):
            raise ValueError(
                "auto planning requires retry-safe, lazy resident CUDA mappers with load and release hooks"
            )
    rows = source_rows
    for op in ops[:first]:
        rows = probe._stage_runner(op, rows, False)["rows"]
    settings = probe.resident_tuning
    records = []
    remote = ray.remote(max_calls=1, max_retries=0)(measure_admission if admission_only else measure_stage)
    for index in gpu:
        op = ops[index]
        selected = rows
        settings_args = (
            ()
            if admission_only
            else (
                probe.steady_batches,
                probe.warmup_batches,
                settings["memory_fraction_limit"],
                settings["actors_per_gpu"],
            )
        )
        result = probe._get_probe_result(
            remote.options(num_cpus=op.num_cpus or 1, num_gpus=1, runtime_env=op.runtime_env).remote(
                _op_spec(op),
                selected,
                *settings_args,
            ),
            op._name,
        )
        record = probe._record_from_metrics(
            index,
            op,
            result["metrics"],
            len(selected),
            probe_mode="resident_admission" if admission_only else "resident",
            dependencies=list(range(index)),
            profile=result.get("profile"),
        )
        record.update(
            requested_batch_size=op.batch_size,
            batch_size=result["batch"],
        )
        if admission_only:
            record["batch_limited_by_probe"] = True
        else:
            record["resident_profile"] = dict(result["resident"], input_share=len(selected) / len(source_rows))
        records.append(record)
        rows = result["rows"]
    return records
