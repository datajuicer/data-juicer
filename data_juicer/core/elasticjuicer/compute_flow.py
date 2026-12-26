"""Queue/rate driven leases over an already-created resident worker pool.

No Ray calls or batch mutations live here. A lease ends when its task completes;
changing a target never preempts a worker or unloads a resident model.
"""

import math
from dataclasses import asdict, dataclass
from typing import Literal, Optional, Union

from .residency_dispatch import ResidencyDispatch


class ComputeFlowError(ValueError):
    """Invalid compute-flow configuration or execution contract."""

    def __init__(self, *args, field=None):
        super().__init__(*args)
        self.path = f"compute_flow.{field}" if field else "compute_flow"


@dataclass(frozen=True)
class ComputeFlowConfig:
    mode: str = "dynamic"
    pools: tuple = ()  # Empty selects every GPU pool; CPU pools are opt-in.
    interval_seconds: float = 0.5
    ewma_alpha: float = 0.25
    starvation_seconds: float = 5.0
    hysteresis_workers: int = 1
    initial_slots: tuple = ()  # Optional (group_name, workers) pairs.

    lookahead: bool = False
    switch_policy: str = "legacy"
    cold_switch_seconds: Optional[float] = None
    reload_switch_seconds: Optional[float] = None
    min_gain_seconds: float = 0.0

    def validate(self):
        if type(self.lookahead) is not bool:
            raise ComputeFlowError("lookahead must be boolean", field="lookahead")
        if self.switch_policy not in ("legacy", "affinity", "cost_aware", "periodic"):
            raise ComputeFlowError(
                "switch_policy must be legacy, affinity, cost_aware or periodic", field="switch_policy"
            )
        if self.mode == "static" and self.switch_policy != "legacy":
            raise ComputeFlowError("switch_policy requires dynamic mode", field="switch_policy")
        for name in ("cold_switch_seconds", "reload_switch_seconds", "min_gain_seconds"):
            value = getattr(self, name)
            if value is None and name != "min_gain_seconds":
                continue
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ComputeFlowError(f"{name} must be nonnegative and finite", field=name)
        if self.mode not in ("dynamic", "static"):
            raise ComputeFlowError("compute flow mode must be dynamic or static", field="mode")
        for name in ("interval_seconds", "starvation_seconds"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ComputeFlowError("compute flow intervals must be positive and finite", field=name)
        if (
            type(self.ewma_alpha) not in (int, float)
            or not math.isfinite(self.ewma_alpha)
            or not 0 < self.ewma_alpha <= 1
        ):
            raise ComputeFlowError("compute flow ewma_alpha must be in (0, 1]", field="ewma_alpha")
        if type(self.hysteresis_workers) is not int or self.hysteresis_workers < 1:
            raise ComputeFlowError("hysteresis_workers must be a positive integer", field="hysteresis_workers")
        if len(set(self.pools)) != len(self.pools):
            raise ComputeFlowError("duplicate compute flow pool")
        try:
            slots = dict(self.initial_slots)
        except (TypeError, ValueError) as error:
            raise ComputeFlowError("initial_slots requires (group, workers) pairs") from error
        if len(slots) != len(self.initial_slots) or any(type(n) is not int or n < 0 for n in slots.values()):
            raise ComputeFlowError("initial_slots requires unique groups and nonnegative integer counts")


@dataclass(frozen=True)
class ReadyWork:
    unit: int
    rows: int
    since: float


class ComputeFlowController:
    """Single driver authority for group concurrency, separate from local batch.

    Dynamic mode allocates soft targets by estimated remaining worker-seconds.
    Busy leases drain, idle capacity can be borrowed, and an age override prevents
    starvation even when there are more groups than workers. Static mode pins
    slots to groups, providing a fixed-allocation control with identical models.
    """

    def __init__(self, compiled, config):
        config.validate()
        self.config = config
        self.compiled = compiled
        self.pools = config.pools or tuple(name for name, pool in compiled["pools"].items() if pool.num_gpus)
        if not self.pools or not set(self.pools) <= compiled["pools"].keys():
            raise ComputeFlowError("compute flow requires known selected pools")
        self.groups = {
            p: tuple(g for g in compiled["group_order"] if compiled["groups"][g].pool == p) for p in self.pools
        }
        selected = {g for groups in self.groups.values() for g in groups}
        specified = dict(config.initial_slots)
        if not set(specified) <= selected:
            raise ComputeFlowError("initial_slots references an unselected group")
        self.targets, self.static_owner = {}, {}
        for pool, groups in self.groups.items():
            workers = compiled["pools"][pool].workers
            if set(groups) & specified.keys():
                if not set(groups) <= specified.keys() or sum(specified[g] for g in groups) != workers:
                    raise ComputeFlowError("initial_slots must cover a pool exactly and sum to its workers")
                allocation = {g: specified[g] for g in groups}
            else:
                allocation = {g: workers // len(groups) + int(i < workers % len(groups)) for i, g in enumerate(groups)}
            if config.mode == "static" and any(n == 0 for n in allocation.values()):
                raise ComputeFlowError("static allocation needs at least one worker per selected group")
            self.targets.update(allocation)
            owners = [g for g in groups for _ in range(allocation[g])]
            self.static_owner.update({(pool, i): g for i, g in enumerate(owners)})
        self.cost = {}  # EWMA seconds/input-row; a partial final batch is not a full batch.
        self.observations = {}
        self.last_group = {}
        self.residency = ResidencyDispatch(config) if config.switch_policy != "legacy" else None
        self.last_plan_at = {p: -math.inf for p in self.pools}
        self.pool_epochs = {p: 0 for p in self.pools}
        self.epoch, self.reassignments, self.borrowed, self.dispatches = 0, 0, 0, 0
        self.rate_samples, self.cold_samples = 0, 0

    def observe(self, group, key, rows, seconds):
        if group not in self.targets:
            return
        identity = (key, group)
        count = self.observations.get(identity, 0)
        # Empty filtered units must neither poison rates nor consume warmup.
        if rows <= 0 or not math.isfinite(seconds) or seconds <= 0:
            return
        self.observations[identity] = count + 1
        if count == 0:
            self.cold_samples += 1  # Lazy model load/first CUDA use is not steady-state throughput.
            return
        sample = seconds / rows
        previous = self.cost.get(group, sample)
        self.cost[group] = previous + self.config.ewma_alpha * (sample - previous)
        self.rate_samples += 1

    def observe_completion(self, group, key, metadata):
        if self.residency is None:
            self.observe(group, key, metadata["rows"], metadata["seconds"])
            return
        self.residency.observe(key, group, metadata)
        self.observe(group, key, metadata["rows"], metadata["service_seconds"])

    def _cost(self, group):
        # An unknown group uses the mean observed cost, rather than an arbitrary
        # absolute unit that overwhelms groups whose throughput is already known.
        return self.cost.get(group, sum(self.cost.values()) / len(self.cost) if self.cost else 1.0)

    def replan(self, ready, running, now):
        """Return bounded diagnostic snapshots; caller persists them if desired."""
        snapshots = []
        for pool, groups in self.groups.items():
            if now - self.last_plan_at[pool] < self.config.interval_seconds:
                continue
            self.last_plan_at[pool] = now
            backlog = {g: sum(max(1, w.rows) for w in ready.get(g, ())) for g in groups}
            counts = {g: len(ready.get(g, ())) + len(running.get(g, ())) for g in groups}
            work = {g: (backlog[g] + sum(max(1, rows) for rows in running.get(g, ()))) * self._cost(g) for g in groups}
            if self.config.mode == "dynamic":
                allocation = {g: 0 for g in groups}
                active = [g for g in groups if counts[g]]
                workers = self.compiled["pools"][pool].workers
                # Give each active group a floor when the pool can afford it.
                if len(active) <= workers:
                    for g in active:
                        allocation[g] = 1
                for _ in range(workers - sum(allocation.values())):
                    eligible = [g for g in active if allocation[g] < counts[g]]
                    if not eligible:
                        break
                    g = max(eligible, key=lambda name: work[name] / (allocation[name] + 1))
                    allocation[g] += 1
                changed_active = any(bool(allocation[g]) != bool(self.targets[g]) for g in groups)
                distance = max(abs(allocation[g] - self.targets[g]) for g in groups)
                if changed_active or distance >= self.config.hysteresis_workers:
                    self.targets.update(allocation)
            self.epoch += 1
            self.pool_epochs[pool] = self.epoch
            snapshots.append(
                dict(
                    kind="plan",
                    epoch=self.epoch,
                    at=now,
                    pool=pool,
                    mode=self.config.mode,
                    targets={g: self.targets[g] for g in groups},
                    ready_rows=backlog,
                    running={g: len(running.get(g, ())) for g in groups},
                    estimated_worker_seconds=work,
                    seconds_per_row={g: self.cost.get(g) for g in groups},
                )
            )
        return snapshots

    def choose(self, pool, idle_keys, ready, running_counts, now):
        """Select one idle actor and one ready group without mutating queues."""
        groups = [g for g in self.groups[pool] if ready.get(g)]
        if not groups or not idle_keys:
            return None
        if self.config.mode == "static":
            for key in idle_keys:
                group = self.static_owner[key]
                if group in groups:
                    return key, group, "static"
            return None
        if self.config.switch_policy == "periodic":
            # Targets change only at a planning tick. Between ticks, fill vacancies
            # up to that allocation, reusing a resident model when possible.
            eligible = [g for g in groups if running_counts.get(g, 0) < self.targets[g]]
            if not eligible:
                return None
            group = min(eligible, key=lambda g: ready[g][0].since)
            key = next((k for k in idle_keys if self.last_group.get(k) == group), idle_keys[0])
            return key, group, "periodic"
        if self.residency is not None:
            return self.residency.choose(self, idle_keys, groups, ready, running_counts, now)
        overdue = [g for g in groups if now - ready[g][0].since >= self.config.starvation_seconds]
        under = [g for g in groups if running_counts.get(g, 0) < self.targets[g]]
        if overdue:
            group = min(overdue, key=lambda g: ready[g][0].since)
            reason = "age"
        else:
            candidates = under or groups
            # Prefer large estimated queue work per occupied slot; downstream
            # wins ties to release live payloads earlier.
            group = max(
                candidates,
                key=lambda g: (
                    sum(max(1, w.rows) for w in ready[g]) * self._cost(g) / (running_counts.get(g, 0) + 1),
                    self.compiled["group_order"].index(g),
                ),
            )
            reason = "target" if under else "borrow"
        return idle_keys[0], group, reason

    def dispatched(self, key, group, reason, rows=0, now=0):
        previous = self.last_group.get(key)
        if self.residency and self.residency.setup_priors:
            self.residency.reserve(key, group, previous, rows, self._cost(group), now)
        moved = previous is not None and previous != group
        self.reassignments += int(moved)
        self.borrowed += int(reason in ("borrow", "gain", "affinity_borrow"))
        self.dispatches += 1
        self.last_group[key] = group
        return dict(
            kind="lease",
            epoch=self.pool_epochs[key[0]],
            pool=key[0],
            slot=key[1],
            group=group,
            previous_group=previous,
            reassigned=moved,
            reason=reason,
            **(self.residency.decision if self.residency else {}),
        )

    def summary(self):
        return dict(
            config=asdict(self.config),
            epochs=self.epoch,
            targets=dict(self.targets),
            seconds_per_row=dict(self.cost),
            rate_samples=self.rate_samples,
            cold_samples_excluded=self.cold_samples,
            dispatches=self.dispatches,
            reassignments=self.reassignments,
            borrowed=self.borrowed,
            **(self.residency.summary() if self.residency else {}),
            authority="idle actor group leases; actor-local batch state is untouched",
            live_actor_resize=False,
        )


@dataclass(frozen=True)
class ComputeFlowOptions:
    """Resident execution settings shared by both Ray executors."""

    enabled: bool = False
    workers: Union[int, Literal["auto"]] = 1
    actors_per_gpu: int = 1
    max_resident_models: int = 0
    batch_size: Union[int, Literal["auto"]] = "auto"
    max_inflight_batches: Union[int, Literal["auto"]] = 8
    max_batch_bytes: int = 128 * 1024**2
    memory_fraction_limit: float = 0.8
    mode: str = "dynamic"
    stage_slots: tuple = ()
    interval_seconds: float = 0.5
    ewma_alpha: float = 0.25
    starvation_seconds: float = 5.0
    hysteresis_workers: int = 1
    startup_timeout_seconds: float = 120
    task_timeout_seconds: float = 600

    lookahead: bool = False
    switch_policy: str = "legacy"
    cold_switch_seconds: Optional[float] = None
    reload_switch_seconds: Optional[float] = None
    min_gain_seconds: float = 0.0

    auto_plan: bool = False
    max_gpus: Optional[int] = None
    probe_rows: int = 32
    probe_policy: Literal["auto", "always", "off"] = "auto"
    probe_min_rows: int = 32768
    reuse_profile: bool = True
    profile_cache_dir: Optional[str] = None
    account_for_donor: bool = True

    @classmethod
    def parse(cls, value):
        if value is None:
            return cls()
        if hasattr(value, "as_dict"):
            value = value.as_dict()
        if not isinstance(value, dict):
            raise ComputeFlowError("compute_flow must be a mapping")
        if value.get("auto_plan") is True:
            defaults = dict(
                enabled=True,
                workers="auto",
                max_inflight_batches="auto",
                lookahead=True,
                max_resident_models=1,
                switch_policy="legacy" if value.get("mode") == "static" else "cost_aware",
            )
            value = {**defaults, **value}
        try:
            result = cls(**value)
        except TypeError as error:
            raise ComputeFlowError(f"invalid compute_flow option: {error}") from error
        if type(result.enabled) is not bool:
            raise ComputeFlowError("compute_flow.enabled must be a boolean", field="enabled")
        if type(result.auto_plan) is not bool or (result.auto_plan and not result.enabled):
            raise ComputeFlowError("auto_plan must be a boolean and requires enabled compute flow", field="auto_plan")
        if result.max_gpus is not None and (
            not result.auto_plan or type(result.max_gpus) is not int or result.max_gpus < 1
        ):
            raise ComputeFlowError("max_gpus requires auto_plan and a positive integer budget", field="max_gpus")
        if type(result.probe_rows) is not int or result.probe_rows < 1:
            raise ComputeFlowError("probe_rows must be a positive integer", field="probe_rows")
        if result.probe_policy not in ("auto", "always", "off"):
            raise ComputeFlowError("probe_policy must be auto, always or off", field="probe_policy")
        if type(result.probe_min_rows) is not int or result.probe_min_rows < 0:
            raise ComputeFlowError("probe_min_rows must be a nonnegative integer", field="probe_min_rows")
        if not result.auto_plan and any(key in value for key in ("probe_policy", "probe_min_rows")):
            raise ComputeFlowError(
                "probe_policy and probe_min_rows require auto_plan",
                field="probe_policy" if "probe_policy" in value else "probe_min_rows",
            )
        if type(result.account_for_donor) is not bool:
            raise ComputeFlowError("account_for_donor must be a boolean", field="account_for_donor")
        if type(result.reuse_profile) is not bool or ("reuse_profile" in value and not result.auto_plan):
            raise ComputeFlowError("reuse_profile requires auto_plan and a boolean", field="reuse_profile")
        if result.profile_cache_dir is not None and not result.reuse_profile:
            raise ComputeFlowError("profile_cache_dir requires reuse_profile=true", field="profile_cache_dir")
        if result.profile_cache_dir is not None and (
            not result.auto_plan
            or not isinstance(result.profile_cache_dir, str)
            or not result.profile_cache_dir.strip()
        ):
            raise ComputeFlowError(
                "profile_cache_dir requires auto_plan and a directory path", field="profile_cache_dir"
            )
        if result.auto_plan and result.max_resident_models != 1:
            raise ComputeFlowError(
                "automatic profiling requires the single-model lazy load/release contract", field="max_resident_models"
            )
        if type(result.max_resident_models) is not int or result.max_resident_models not in (0, 1):
            raise ComputeFlowError(
                "max_resident_models must be 0 (all) or 1 (explicit lazy-model contract)", field="max_resident_models"
            )
        if (
            not isinstance(result.stage_slots, (tuple, list))
            or any(type(n) is not int or n < 1 for n in result.stage_slots)
            or (result.stage_slots and result.workers != "auto" and sum(result.stage_slots) != result.workers)
        ):
            raise ComputeFlowError("stage_slots must be positive integers summing to workers", field="stage_slots")
        if result.batch_size != "auto" and (type(result.batch_size) is not int or result.batch_size < 1):
            raise ComputeFlowError("compute_flow.batch_size must be 'auto' or a positive integer", field="batch_size")
        for name in ("workers", "actors_per_gpu", "max_inflight_batches", "max_batch_bytes"):
            if result.auto_plan and name in ("workers", "max_inflight_batches") and getattr(result, name) == "auto":
                continue
            if type(getattr(result, name)) is not int or getattr(result, name) < 1:
                raise ComputeFlowError(f"compute_flow.{name} must be a positive integer", field=name)
        for name in ("memory_fraction_limit", "startup_timeout_seconds", "task_timeout_seconds"):
            number = getattr(result, name)
            if type(number) not in (int, float) or not math.isfinite(number) or number <= 0:
                raise ComputeFlowError(f"compute_flow.{name} must be positive and finite", field=name)
        if result.memory_fraction_limit > 1:
            raise ComputeFlowError(
                "compute_flow.memory_fraction_limit must be at most 1", field="memory_fraction_limit"
            )
        result.controller_config().validate()
        if result.switch_policy != "legacy" and result.max_resident_models != 1:
            raise ComputeFlowError("affinity and cost_aware require max_resident_models=1")
        return result

    def controller_config(self):
        return ComputeFlowConfig(
            mode=self.mode,
            lookahead=self.lookahead,
            switch_policy=self.switch_policy,
            cold_switch_seconds=self.cold_switch_seconds,
            reload_switch_seconds=self.reload_switch_seconds,
            min_gain_seconds=self.min_gain_seconds,
            pools=("gpu",),
            interval_seconds=self.interval_seconds,
            ewma_alpha=self.ewma_alpha,
            starvation_seconds=self.starvation_seconds,
            hysteresis_workers=self.hysteresis_workers,
        )


def compute_flow_config(cfg):
    """Normalize at the point of use, leaving the original recipe intact for resume."""
    from data_juicer.utils.config_utils import ConfigAccessor

    get = ConfigAccessor.get
    top = get(cfg, "compute_flow")
    if hasattr(top, "as_dict"):
        top = top.as_dict()
    if isinstance(top, dict) and top.get("enabled") is False:
        # Keep the budget and other settings in the recipe for easy A/B runs.
        # Validate their types, but expose no active planning or probe policy.
        ComputeFlowOptions.parse({"auto_plan": True, **top, "enabled": True})
        return ComputeFlowOptions()
    if isinstance(top, dict) and top.get("enabled") is True:
        top = {"auto_plan": True, **top}
    result = ComputeFlowOptions.parse(top)
    if result.enabled:
        executor = get(cfg, "executor_type")
        if executor not in ("ray", "ray_partitioned"):
            raise ComputeFlowError("compute_flow requires ray or ray_partitioned")
        if not result.auto_plan and not get(cfg, "elastic_juicer_adaptive_batching", False):
            raise ComputeFlowError("manual compute_flow requires elastic_juicer_adaptive_batching=true")
        if get(cfg, "op_fusion", False):
            raise ComputeFlowError("compute_flow currently requires op_fusion=false")
        if get(cfg, "elastic_juicer_profile_seed", False):
            raise ComputeFlowError("compute_flow does not yet support shared stage-profile seeding")
        if get(cfg, "open_tracer", False):
            raise ComputeFlowError("compute_flow does not support sample tracing")
    return result
