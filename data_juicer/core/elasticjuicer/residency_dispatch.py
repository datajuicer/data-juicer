"""Idle-slot dispatch for a single-model resident pool, with optional setup cost."""

import heapq
from collections import Counter
from math import fsum


class ResidencyDispatch:
    def __init__(self, config):
        self.config = config
        self.seen = set()
        self.actor_transitions = {}
        self.transitions = {}
        self.setup_priors = {}
        self.reservations = {}
        self.upstream_rows = {}
        self.arrivals = {}  # Destination -> (estimated release time, expected independent rows).
        self.destination_costs = {}
        self.release_costs = {}
        self.load_costs = {}
        self.wait_counts = Counter()
        self.last_wait = {}
        self.decision = {}

    def observe(self, key, group, metadata):
        self.reservations.pop(key, None)
        if not metadata["model_switched"]:
            return
        first = (key, group) not in self.seen
        self.seen.add((key, group))
        donor = metadata["previous_resident"]
        if donor is not None and "release_seconds" in metadata:
            sample = metadata["release_seconds"]
            previous = self.release_costs.get(donor, sample)
            self.release_costs[donor] = previous + self.config.ewma_alpha * (sample - previous)
        if "load_seconds" in metadata:
            sample = metadata["load_seconds"]
            previous = self.load_costs.get((group, first), sample)
            self.load_costs[group, first] = previous + self.config.ewma_alpha * (sample - previous)
        transition = (donor, group, first)
        for estimates, identity in (
            (self.actor_transitions, (key, *transition)),
            (self.transitions, transition),
            (self.destination_costs, (group, first)),
        ):
            sample = metadata["switch_seconds"]
            previous = estimates.get(identity, sample)
            estimates[identity] = previous + self.config.ewma_alpha * (sample - previous)

    def _latency(self, key, previous, group):
        first = (key, group) not in self.seen
        prior = self.config.cold_switch_seconds if first else self.config.reload_switch_seconds
        if prior is None and group in self.setup_priors:
            release = self.release_costs.get(previous, self.setup_priors.get(previous, {}).get("release", 0))
            prior = release + self.setup_priors[group]["cold" if first else "reload"]
        pooled = self.destination_costs.get((group, first), prior)
        if (group, first) in self.load_costs:
            release = self.release_costs.get(previous, self.setup_priors.get(previous, {}).get("release", 0))
            pooled = self.load_costs[group, first] + release
        seconds = self.actor_transitions.get(
            (key, previous, group, first), self.transitions.get((previous, group, first), pooled)
        )
        # A first visit supplies a conservative starting estimate for an unseen reload.
        if seconds is None and not first:
            seconds = self.destination_costs.get((group, True), self.config.cold_switch_seconds)
        return seconds, first

    def reserve(self, key, group, previous, rows, seconds_per_row, now):
        """Retain predicted availability only for the profile-seeded policy."""
        if self.setup_priors:
            setup = 0 if previous == group else self._latency(key, previous, group)[0]
            self.reservations[key] = (group, now + (setup or 0) + rows * seconds_per_row)

    def forecast(self, edges, pending, rates):
        self.arrivals = {}
        for task in pending:
            parent = task.get("stage")
            if parent not in edges or parent not in rates:
                continue
            reservation = self.reservations.get(task["key"])
            if not reservation:
                continue
            for child, share in edges[parent].items():
                rows = task["rows"] * share
                if rows > 0:
                    self.arrivals.setdefault(child, []).append((reservation[1], rows))

    @staticmethod
    def _completion(available, jobs):
        heap = list(available)
        heapq.heapify(heap)
        for release, cost in jobs:
            heapq.heapreplace(heap, max(heap[0], release) + cost)
        return max(heap)

    @staticmethod
    def _finish(available, costs):
        heap = list(available)
        heapq.heapify(heap)
        for cost in costs:
            heapq.heapreplace(heap, heap[0] + cost)
        return max(heap)

    def choose(self, flow, idle, groups, ready, counts, now):
        last = flow.last_group
        owners = Counter(last.values()) if self.upstream_rows else {}
        self.decision = {}

        def oldest(group):
            return ready[group][0].since

        hot = {g: [key for key in idle if last.get(key) == g] for g in groups}
        uncovered = [g for g in groups if not counts.get(g) and not hot[g]]
        overdue = [g for g in uncovered if now - oldest(g) >= self.config.starvation_seconds]
        if not overdue:
            resident = [g for g in groups if hot[g]]
            if resident:
                group = min(resident, key=oldest)
                return hot[group][0], group, "resident"
        # A zero-server queue must be able to dispatch even a single final unit.
        # After the age limit it can also claim a slot from a continuously busy donor.
        if uncovered:
            group = min(overdue or uncovered, key=oldest)

            def donor_order(key):
                donor = last.get(key)
                protects_work = donor in groups
                last_server = protects_work and not counts.get(donor) and len(hot[donor]) == 1
                seconds, _ = self._latency(key, donor, group)
                # Affinity-only has no measured-cost ordering.
                setup = seconds if seconds is not None else float("inf")
                expected_back = owners.get(donor) == 1 and self.upstream_rows.get(donor, 0) >= 1
                return (
                    last_server,
                    expected_back,
                    protects_work,
                    setup if self.config.switch_policy == "cost_aware" else 0,
                )

            key = min(idle, key=donor_order)
            latency, first = self._latency(key, last.get(key), group)
            self.decision = dict(servers=0, switch_estimate_seconds=latency, first_visit=first)
            return key, group, "first_server"
        # Reuse the planner's soft targets for extra capacity in both ablations.
        # A target is a preference, never permission to pay an unprofitable setup.
        rows = {g: sum(item.rows for item in ready[g]) for g in groups}
        order = sorted(
            groups,
            key=lambda g: (
                counts[g] < flow.targets[g],
                rows[g] * flow._cost(g) / (counts[g] + 1),
                flow.compiled["group_order"].index(g),
            ),
            reverse=True,
        )
        if self.config.switch_policy == "affinity":
            return idle[0], order[0], "affinity_borrow"
        for group in order:
            k = counts[group]  # Includes previously granted but still loading slots.
            info = dict(servers=k, ready_units=len(ready[group]))
            reason = "missing_service_rate"
            if group in flow.cost:
                costs = [item.rows * flow.cost[group] for item in ready[group]]
                work = fsum(costs)
                info["ready_worker_seconds"] = work
                # The least expensive available setup gives the greatest drain gain.
                estimates = [(self._latency(key, last.get(key), group), key) for key in idle]
                known = [(estimate, key) for estimate, key in estimates if estimate[0] is not None]
                reason = "missing_switch_estimate"
                if known:
                    drain = work / k
                    available = [max(0, end - now) for stage, end in self.reservations.values() if stage == group]
                    if len(available) == k:
                        drain = self._finish(available, costs)
                        info["estimated_drain_seconds"] = drain

                    def gain_after_return(candidate):
                        (latency, _), key = candidate
                        joined = max(max(costs), (work + latency) / (k + 1))
                        if len(available) == k:
                            joined = self._finish([*available, latency + costs[0]], costs[1:])
                        ready_gain = drain - joined
                        arrivals = sorted(
                            (max(0, end - now), rows * flow.cost[group])
                            for end, rows in self.arrivals.get(group, ())
                            if end <= now + latency
                        )
                        effective_drain = drain
                        if arrivals:
                            # No speculative dispatch: the first unit is ready now.
                            # Charge this borrower for loading and its first real unit.
                            servers = available if len(available) == k else [0] * k
                            jobs = [(0, c) for c in costs]
                            effective_drain = self._completion(servers, jobs + arrivals)
                            joined = self._completion([*servers, latency + costs[0]], jobs[1:] + arrivals)
                        donor = last.get(key)
                        restore = 0
                        if owners.get(donor) == 1 and self.upstream_rows.get(donor, 0) >= 1:
                            # The actor already visited its donor. Charge a return only when
                            # admitted upstream work is expected to need that last resident.
                            restore = self._latency(key, group, donor)[0] or 0
                        return (
                            effective_drain - joined - restore,
                            -latency,
                            restore,
                            candidate,
                            sum(c for _, c in arrivals),
                            effective_drain,
                            ready_gain - restore,
                        )

                    scores = [gain_after_return(candidate) for candidate in known]
                    gain, _, restore, candidate, forecast, predicted_drain, ready_gain = max(
                        scores, key=lambda score: score[:2]
                    )
                    best_ready_gain = max(score[-1] for score in scores)
                    (latency, first), key = candidate
                    info.update(
                        switch_estimate_seconds=latency,
                        first_visit=first,
                        estimated_gain_seconds=gain,
                        forecast_worker_seconds=forecast,
                        ready_only_net_gain_seconds=ready_gain,
                        max_ready_only_net_gain_seconds=best_ready_gain,
                        forecast_needed_for_destination=best_ready_gain <= self.config.min_gain_seconds < gain,
                        effective_worker_seconds=work + forecast,
                        estimated_drain_seconds=predicted_drain,
                        donor_return_seconds=restore,
                    )
                    if gain > self.config.min_gain_seconds:
                        self.decision = info
                        return key, group, "gain"
                    reason = "queue_drains_during_setup" if drain <= latency else "insufficient_gain"
            self.last_wait[group] = dict(at=now, reason=reason, **info)
            self.wait_counts[reason] += 1
        return None

    def summary(self):
        return dict(
            switch_estimates=[
                dict(previous_group=a, group=b, first_visit=first, seconds=seconds)
                for (a, b, first), seconds in self.transitions.items()
            ],
            observed_release_seconds=dict(self.release_costs),
            wait_evaluations=dict(self.wait_counts),
            last_wait_by_group=dict(self.last_wait),
        )
