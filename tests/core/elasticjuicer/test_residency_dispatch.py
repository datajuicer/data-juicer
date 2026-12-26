import unittest

from data_juicer.core.elasticjuicer.compute_flow import ComputeFlowConfig
from data_juicer.core.elasticjuicer.residency_dispatch import ResidencyDispatch


class ResidencyDispatchTest(unittest.TestCase):
    def setUp(self):
        self.dispatch = ResidencyDispatch(ComputeFlowConfig(switch_policy="cost_aware"))

    def test_forecast_includes_switch_cost_and_expires_on_completion(self):
        key = ("gpu", 0)
        self.dispatch.setup_priors = {
            "a": dict(cold=3, reload=1, release=0.5),
            "b": dict(cold=2, reload=1, release=0),
        }
        self.dispatch.reserve(key, "b", previous="a", rows=4, seconds_per_row=0.25, now=10)
        edges = {"b": {"c": 0.5, "skipped": 0}}
        pending = [dict(key=key, stage="b", rows=4)]
        self.dispatch.forecast(edges, pending, {"b": 0.25})
        self.assertEqual(self.dispatch.arrivals, {"c": [(13.5, 2)]})

        self.dispatch.observe(key, "b", dict(model_switched=True, previous_resident="a", switch_seconds=2.5))
        self.dispatch.forecast(edges, pending, {"b": 0.25})
        self.assertEqual(self.dispatch.arrivals, {})

    def test_resident_work_has_no_setup_cost_and_requires_a_profile_for_forecasting(self):
        key = ("gpu", 0)
        self.dispatch.reserve(key, "a", previous="a", rows=4, seconds_per_row=0.25, now=10)
        self.assertNotIn(key, self.dispatch.reservations)
        self.dispatch.setup_priors = {"a": dict(cold=3, reload=1, release=0.5)}
        self.dispatch.reserve(key, "a", previous="a", rows=4, seconds_per_row=0.25, now=10)
        self.assertEqual(self.dispatch.reservations[key], ("a", 11))
        self.dispatch.observe(key, "a", dict(model_switched=False))
        self.assertNotIn(key, self.dispatch.reservations)

    def test_observed_release_transfers_to_new_destination_without_charging_startup_twice(self):
        r = self.dispatch
        r.setup_priors = {g: dict(cold=5, reload=2, release=0.0) for g in ("a", "b", "c")}
        self.assertEqual(r._latency(("gpu", 2), "a", "c"), (5, True))
        r.observe(
            ("gpu", 0),
            "b",
            dict(model_switched=True, previous_resident="a", release_seconds=0.25, load_seconds=5.75, switch_seconds=6),
        )
        self.assertEqual(r._latency(("gpu", 2), "a", "c"), (5.25, True))
        self.assertEqual(r._latency(("gpu", 2), "a", "b"), (6, True))
        r.observe(
            ("gpu", 1),
            "a",
            dict(model_switched=True, previous_resident="c", release_seconds=1.25, load_seconds=3, switch_seconds=4.25),
        )
        self.assertEqual(r._latency(("gpu", 2), "c", "b"), (7, True))
