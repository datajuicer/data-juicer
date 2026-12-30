"""Unit tests for AgentBadCaseSignalMapper."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from data_juicer.ops.mapper.agent_bad_case_signal_mapper import (
    AgentBadCaseSignalMapper,
    _load_calibration_json,
    _normalize_recommendation,
)
from data_juicer.utils.constant import Fields, MetaKeys, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestAgentBadCaseSignalMapper(DataJuicerTestCaseBase):

    def test_tool_fail_is_high_precision(self):
        op = AgentBadCaseSignalMapper()
        sample = {
            Fields.meta: {
                MetaKeys.tool_fail_count: 1,
                MetaKeys.total_tokens: 100,
            },
            Fields.stats: {},
            "query": "short",
            "response": "ok",
        }
        out = op.process_single(sample)
        sigs = out[Fields.meta][MetaKeys.agent_bad_case_signals]
        self.assertTrue(any(s["code"] == "tool_message_error_pattern" for s in sigs))
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "high_precision")

    def test_empty_response_medium_watchlist(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            min_query_len_for_empty_check=10,
            max_response_len_for_empty_check=5,
            min_medium_signals_for_watchlist=1,
        )
        sample = {
            Fields.meta: {MetaKeys.tool_fail_count: 0},
            Fields.stats: {},
            "query": "x" * 50,
            "response": "",
        }
        out = op.process_single(sample)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_llm_discard_strict_low_score_high_tier(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            signal_on_suspect_empty_response=False,
            llm_analysis_score_max_for_bad=0.5,
            high_precision_llm_analysis_discard_threshold=0.5,
        )
        sample = {
            Fields.meta: {},
            Fields.stats: {
                StatsKeys.llm_analysis_score: 0.2,
                StatsKeys.llm_analysis_record: json.dumps({
                    "recommendation": "discard",
                    "dimension_scores": {},
                }),
            },
            "query": "q",
            "response": "r",
        }
        out = op.process_single(sample)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "high_precision")

    def test_calibration_json_tokens_and_perplexity(self):
        cal = {
            "version": 1,
            "percentile": 95,
            "default": {
                "max_total_tokens": 100,
                "max_latency_ms": 1000,
                "perplexity_high_threshold": 50.0,
            },
            "by_request_model": {
                "m-big": {"max_total_tokens": 200},
            },
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            path.write_text(json.dumps(cal), encoding="utf-8")
            op = AgentBadCaseSignalMapper(
                signal_on_tool_fail=False,
                auto_calibrate_thresholds=True,
                calibration_json_path=str(path),
                signal_on_high_perplexity=False,
                auto_enable_perplexity_from_calibration=True,
            )
            s1 = {
                Fields.meta: {
                    MetaKeys.agent_request_model: "m-small",
                    MetaKeys.total_tokens: 150,
                },
                Fields.stats: {StatsKeys.perplexity: 60.0},
                "query": "q",
                "response": "r",
            }
            out1 = op.process_single(dict(s1))
            codes1 = [x["code"] for x in out1[Fields.meta][MetaKeys.agent_bad_case_signals]]
            self.assertIn("high_token_usage", codes1)
            self.assertIn("high_perplexity", codes1)

            s2 = {
                Fields.meta: {
                    MetaKeys.agent_request_model: "m-big",
                    MetaKeys.total_tokens: 150,
                },
                Fields.stats: {},
                "query": "q",
                "response": "r",
            }
            out2 = op.process_single(dict(s2))
            codes2 = [x["code"] for x in out2[Fields.meta][MetaKeys.agent_bad_case_signals]]
            self.assertNotIn("high_token_usage", codes2)

    def test_manual_max_tokens_overrides_calibration(self):
        cal = {
            "version": 1,
            "default": {"max_total_tokens": 50},
            "by_request_model": {},
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            path.write_text(json.dumps(cal), encoding="utf-8")
            op = AgentBadCaseSignalMapper(
                signal_on_tool_fail=False,
                max_total_tokens=200,
                auto_calibrate_thresholds=True,
                calibration_json_path=str(path),
                calibration_manual_overrides_auto=True,
            )
            sample = {
                Fields.meta: {
                    MetaKeys.total_tokens: 100,
                },
                Fields.stats: {},
                "query": "q",
                "response": "r",
            }
            out = op.process_single(sample)
            codes = [x["code"] for x in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
            self.assertNotIn("high_token_usage", codes)

    def test_dialog_quality_meta_low_watchlist(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            signal_on_suspect_empty_response=False,
            signal_on_negative_sentiment_hint=False,
            signal_on_llm_analysis_low=False,
            signal_on_llm_text_quality_low=False,
            signal_hard_query_poor_reply=False,
            signal_on_low_dialog_quality_meta=True,
            dialog_quality_low_score_threshold=2.0,
            min_dialog_quality_low_axes_for_signal=1,
        )
        sample = {
            Fields.meta: {
                MetaKeys.dialog_memory_consistency: {"score": 1.5, "reason": "x"},
            },
            Fields.stats: {},
            "query": "q",
            "response": "r",
        }
        out = op.process_single(sample)
        codes = [s["code"] for s in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
        self.assertIn("dialog_turn_quality_meta_low", codes)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_dialog_quality_meta_signal_disabled(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            signal_on_suspect_empty_response=False,
            signal_on_negative_sentiment_hint=False,
            signal_on_llm_analysis_low=False,
            signal_on_llm_text_quality_low=False,
            signal_hard_query_poor_reply=False,
            signal_on_low_dialog_quality_meta=False,
        )
        sample = {
            Fields.meta: {
                MetaKeys.dialog_memory_consistency: {"score": 1.0, "reason": "x"},
            },
            Fields.stats: {},
            "query": "q",
            "response": "r",
        }
        out = op.process_single(sample)
        codes = [s["code"] for s in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
        self.assertNotIn("dialog_turn_quality_meta_low", codes)

    def test_calibration_loader_and_recommendation_normalization_edges(self):
        self.assertIsNone(_load_calibration_json(""))

        with tempfile.TemporaryDirectory() as td:
            missing_path = os.path.join(td, "data-juicer-calibration-missing.json")
            self.assertIsNone(_load_calibration_json(missing_path))

            invalid = Path(td) / "invalid.json"
            invalid.write_text("{not-json", encoding="utf-8")
            self.assertIsNone(_load_calibration_json(str(invalid)))

            not_dict = Path(td) / "list.json"
            not_dict.write_text("[]", encoding="utf-8")
            self.assertIsNone(_load_calibration_json(str(not_dict)))

            valid = Path(td) / "valid.json"
            valid.write_text(json.dumps({"default": {"max_total_tokens": 10}}), encoding="utf-8")
            self.assertEqual(_load_calibration_json(str(valid)), {"default": {"max_total_tokens": 10}})

        self.assertEqual(_normalize_recommendation({"recommendation": ["discard", "keep"]}), "discard")
        self.assertEqual(_normalize_recommendation({"recommendation": np.array(["review"])}), "review")
        self.assertEqual(_normalize_recommendation('{"recommendation": "\\"Discard\\""}'), "discard")
        self.assertEqual(_normalize_recommendation("not-json"), "")

    def test_auto_calibration_prefers_json_when_manual_override_disabled(self):
        cal = {
            "default": {
                "max_total_tokens": "80",
                "max_latency_ms": "20",
                "perplexity_high_threshold": "30",
            },
            "by_request_model": {
                "m-small": {
                    "max_total_tokens": "90",
                },
            },
        }
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            path.write_text(json.dumps(cal), encoding="utf-8")
            op = AgentBadCaseSignalMapper(
                signal_on_tool_fail=False,
                signal_on_suspect_empty_response=False,
                auto_calibrate_thresholds=True,
                calibration_json_path=str(path),
                calibration_manual_overrides_auto=False,
                max_total_tokens=200,
                max_latency_ms=200,
                signal_on_high_perplexity=True,
                perplexity_high_threshold=999,
                min_medium_signals_for_watchlist=1,
            )
            sample = {
                Fields.meta: {
                    MetaKeys.agent_request_model: "m-small",
                    MetaKeys.total_tokens: 100,
                    MetaKeys.agent_total_cost_time_ms: 25,
                },
                Fields.stats: {StatsKeys.perplexity: 35},
                "query": "q",
                "response": "r",
            }

            out = op.process_single(sample)

        codes = [s["code"] for s in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
        self.assertIn("high_token_usage", codes)
        self.assertIn("high_latency_ms", codes)
        self.assertIn("high_perplexity", codes)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_llm_eval_non_strict_recommendation_is_medium_signal(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            signal_on_suspect_empty_response=False,
            signal_on_llm_text_quality_low=False,
            llm_analysis_discard_must_be_strict=False,
            high_precision_llm_analysis_discard_threshold=0.1,
            min_medium_signals_for_watchlist=1,
        )
        sample = {
            Fields.meta: {},
            Fields.stats: {
                StatsKeys.llm_analysis_score: 0.2,
                StatsKeys.llm_analysis_record: {"recommendation": "review"},
            },
            "query": "q",
            "response": "r",
        }

        out = op.process_single(sample)

        signals = out[Fields.meta][MetaKeys.agent_bad_case_signals]
        self.assertEqual(signals[0]["code"], "llm_agent_analysis_eval_low")
        self.assertEqual(signals[0]["weight"], "medium")
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_negative_latency_hard_query_and_dialog_quality_edges(self):
        op = AgentBadCaseSignalMapper(
            signal_on_tool_fail=False,
            signal_on_suspect_empty_response=False,
            signal_on_llm_analysis_low=False,
            signal_on_llm_text_quality_low=False,
            signal_on_negative_sentiment_hint=True,
            max_latency_ms=5,
            signal_hard_query_poor_reply=True,
            hard_query_difficulty_min=0.6,
            poor_reply_quality_max=0.4,
            dialog_quality_low_score_threshold=2.0,
            min_dialog_quality_low_axes_for_signal=1,
            min_medium_signals_for_watchlist=1,
        )
        sample = {
            Fields.meta: {
                MetaKeys.agent_total_cost_time_ms: 10,
                MetaKeys.dialog_sentiment_labels: ["unhappy"],
                MetaKeys.dialog_memory_consistency: {"skipped": True},
                MetaKeys.dialog_coreference: {"error": "bad json"},
                MetaKeys.dialog_topic_shift: {"score": "bad"},
                MetaKeys.dialog_error_recovery: {"score": 1.5},
            },
            Fields.stats: {
                StatsKeys.llm_difficulty_score: 0.7,
                StatsKeys.llm_quality_score: 0.3,
            },
            "query": "q",
            "response": "r",
        }

        out = op.process_single(sample)

        codes = [s["code"] for s in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
        self.assertIn("high_latency_ms", codes)
        self.assertIn("negative_sentiment_label_hint", codes)
        self.assertIn("hard_query_low_reply_quality_conjunction", codes)
        self.assertIn("dialog_turn_quality_meta_low", codes)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_tool_fail_alone_can_be_watchlist(self):
        op = AgentBadCaseSignalMapper(high_precision_on_tool_fail_alone=False)
        sample = {
            Fields.meta: {MetaKeys.tool_fail_count: 1},
            Fields.stats: {},
            "query": "short",
            "response": "ok",
        }

        out = op.process_single(sample)

        self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], "watchlist")

    def test_tool_failures_do_not_lower_llm_tier(self):
        op = AgentBadCaseSignalMapper(min_tool_fail_count_for_signal=5, high_precision_on_tool_fail_alone=False)
        cases = [
            (4, 0.2, "discard", "high_precision"),
            (5, 0.2, "discard", "high_precision"),
            (5, 1.0, "keep", "watchlist"),
            (0, 1.0, "keep", "none"),
        ]
        for fail_count, score, recommendation, tier in cases:
            with self.subTest(fail_count=fail_count, score=score):
                sample = {
                    Fields.meta: {MetaKeys.tool_fail_count: fail_count},
                    Fields.stats: {
                        StatsKeys.llm_analysis_score: score,
                        StatsKeys.llm_analysis_record: json.dumps({"recommendation": [recommendation]}),
                    },
                    "query": "q",
                    "response": "r",
                }
                out = op.process_single(sample)
                self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], tier)

    def test_failed_quality_eval_is_not_poor_reply(self):
        op = AgentBadCaseSignalMapper(signal_hard_query_poor_reply=True)
        for score, tier in [(0.0, "none"), (0.2, "watchlist")]:
            with self.subTest(score=score):
                sample = {
                    Fields.meta: {},
                    Fields.stats: {StatsKeys.llm_difficulty_score: 0.9, StatsKeys.llm_quality_score: score},
                    "query": "q",
                    "response": "r",
                }
                out = op.process_single(sample)
                self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], tier)

    def test_missing_llm_scores_are_not_low_scores(self):
        """Filters store 0 for a reply without dimension scores, even if it says discard."""
        op = AgentBadCaseSignalMapper(min_tool_fail_count_for_signal=5, high_precision_on_tool_fail_alone=False)
        record = json.dumps({"recommendation": ["discard"]})
        for fail_count, tier in [(0, "none"), (5, "watchlist")]:
            with self.subTest(fail_count=fail_count):
                sample = {
                    Fields.meta: {MetaKeys.tool_fail_count: fail_count},
                    Fields.stats: {
                        StatsKeys.llm_analysis_score: 0.0,
                        StatsKeys.llm_analysis_record: record,
                        StatsKeys.llm_quality_score: 0.0,
                        StatsKeys.llm_quality_record: record,
                    },
                    "query": "q",
                    "response": "r",
                }
                out = op.process_single(sample)
                self.assertEqual(out[Fields.meta][MetaKeys.agent_bad_case_tier], tier)

    def test_latency_above_threshold_by_a_fraction_is_high_latency(self):
        """agent_dialog_normalize_mapper copies total_cost_time without converting it."""
        op = AgentBadCaseSignalMapper(signal_on_tool_fail=False, max_latency_ms=8)
        for latency, flagged in [(7.9, False), (8, False), (8.0, False), (8.7, True), ("8.7", True), (9, True)]:
            with self.subTest(latency=latency):
                sample = {
                    Fields.meta: {MetaKeys.agent_total_cost_time_ms: latency},
                    Fields.stats: {},
                    "query": "q",
                    "response": "r",
                }
                out = op.process_single(sample)
                codes = [s["code"] for s in out[Fields.meta][MetaKeys.agent_bad_case_signals]]
                self.assertEqual("high_latency_ms" in codes, flagged)

    INVALID_NUMBERS = (None, "", "N/A", "nan", float("nan"), float("inf"), float("-inf"), 10**400, [1])

    def run_op(self, meta=None, stats=None, **kwargs):
        sample = {Fields.meta: dict(meta or {}), Fields.stats: dict(stats or {}), "query": "q", "response": "r"}
        meta = AgentBadCaseSignalMapper(**kwargs).process_single(sample)[Fields.meta]
        codes = [signal["code"] for signal in meta[MetaKeys.agent_bad_case_signals]]
        return codes, meta[MetaKeys.agent_bad_case_tier]

    def test_invalid_numbers_are_not_evidence(self):
        record = json.dumps({"recommendation": ["discard"]})
        for value in self.INVALID_NUMBERS:
            meta = {
                MetaKeys.tool_fail_count: value,
                MetaKeys.tool_success_count: value,
                MetaKeys.tool_success_ratio: value,
                MetaKeys.total_tokens: value,
                MetaKeys.agent_total_cost_time_ms: value,
                MetaKeys.dialog_memory_consistency: {"score": value},
            }
            stats = {
                StatsKeys.llm_analysis_score: value,
                StatsKeys.llm_analysis_record: record,
                StatsKeys.llm_quality_score: value,
                StatsKeys.llm_quality_record: record,
                StatsKeys.llm_difficulty_score: value,
                StatsKeys.perplexity: value,
            }
            options = {
                "max_total_tokens": 10,
                "max_latency_ms": 10,
                "signal_on_high_perplexity": True,
                "signal_hard_query_poor_reply": True,
            }
            with self.subTest(value=value):
                self.assertEqual(self.run_op(meta, stats, **options), ([], "none"))

    def test_invalid_number_does_not_hide_other_signals(self):
        meta = {MetaKeys.agent_total_cost_time_ms: "N/A", MetaKeys.tool_fail_count: 1, MetaKeys.total_tokens: "20"}
        codes, tier = self.run_op(meta, max_latency_ms=10, max_total_tokens=10)
        self.assertEqual(codes, ["tool_message_error_pattern", "high_token_usage"])
        self.assertEqual(tier, "high_precision")

    def test_invalid_model_thresholds_use_the_default(self):
        keys = ("max_total_tokens", "max_latency_ms", "perplexity_high_threshold")
        meta = {
            MetaKeys.agent_request_model: "m",
            MetaKeys.total_tokens: 150,
            MetaKeys.agent_total_cost_time_ms: 150,
        }
        stats = {StatsKeys.perplexity: 150.0}
        flagged = ["high_token_usage", "high_latency_ms", "high_perplexity"]
        cases = [(value, 100, flagged) for value in self.INVALID_NUMBERS]
        cases += [(200, 100, []), ("200.0", 100, []), (100, 200, flagged)]
        cases += [(value, value, []) for value in self.INVALID_NUMBERS]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "cal.json"
            for model_value, default_value, expected in cases:
                calibration = {
                    "default": dict.fromkeys(keys, default_value),
                    "by_request_model": {"m": dict.fromkeys(keys, model_value)},
                }
                path.write_text(json.dumps(calibration), encoding="utf-8")
                with self.subTest(model=model_value, default=default_value):
                    codes, _ = self.run_op(
                        meta, stats, auto_calibrate_thresholds=True, calibration_json_path=str(path)
                    )
                    self.assertEqual(codes, expected)


if __name__ == "__main__":
    unittest.main()
