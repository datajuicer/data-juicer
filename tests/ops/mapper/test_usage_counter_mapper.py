# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from data_juicer.ops.mapper.usage_counter_mapper import UsageCounterMapper
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestUsageCounterMapper(DataJuicerTestCaseBase):
    def test_dedupes_identical_top_level_and_choice_usage(self):
        """Same usage in response_usage and choices[0] must not double-count."""
        op = UsageCounterMapper(
            choices_key="response_choices",
            usage_key="response_usage",
            dedupe_identical_usage=True,
        )
        sample = {
            "response_usage": {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "total_tokens": 150,
            },
            "response_choices": [
                {
                    "message": {"role": "assistant", "content": "hi"},
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 50,
                        "total_tokens": 150,
                    },
                }
            ],
            Fields.meta: {},
        }
        out = op.process_single(sample)
        meta = out[Fields.meta]
        self.assertEqual(meta[MetaKeys.prompt_tokens], 100)
        self.assertEqual(meta[MetaKeys.completion_tokens], 50)
        self.assertEqual(meta[MetaKeys.total_tokens], 150)

    def test_response_metadata_token_usage(self):
        usage = {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
        cases = [
            {"response_metadata": {"token_usage": usage}},
            {"response_metadata": {"token_usage": usage}, "usage": usage},
            {"response_metadata": {"usage": None, "token_usage": usage}},
        ]
        for sample in cases:
            with self.subTest(sample=sample):
                meta = UsageCounterMapper().process_single(sample)[Fields.meta]
                self.assertEqual(
                    (meta[MetaKeys.prompt_tokens], meta[MetaKeys.completion_tokens], meta[MetaKeys.total_tokens]),
                    (8, 3, 11),
                )

    def test_response_metadata_usage_takes_precedence(self):
        sample = {"response_metadata": {"usage": {"input_tokens": 2}, "token_usage": {"prompt_tokens": 9}}}
        meta = UsageCounterMapper(dedupe_identical_usage=False).process_single(sample)[Fields.meta]
        self.assertEqual(meta[MetaKeys.prompt_tokens], 2)

    def test_sums_distinct_usage_blocks(self):
        op = UsageCounterMapper(
            choices_key="choices",
            usage_key="usage",
            dedupe_identical_usage=True,
        )
        sample = {
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            "choices": [
                {
                    "usage": {"prompt_tokens": 20, "completion_tokens": 8},
                }
            ],
            Fields.meta: {},
        }
        out = op.process_single(sample)
        meta = out[Fields.meta]
        self.assertEqual(meta[MetaKeys.prompt_tokens], 30)
        self.assertEqual(meta[MetaKeys.completion_tokens], 13)
        self.assertEqual(meta[MetaKeys.total_tokens], 43)

    def test_sums_total_tokens_across_multiple_usage_blocks(self):
        """Distinct usage blocks with explicit or mixed total_tokens must all be summed."""
        op = UsageCounterMapper(choices_key="choices", usage_key="usage", dedupe_identical_usage=True)
        cases = [
            (
                # All blocks report explicit total_tokens (including extra reasoning/cached tokens)
                {
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 170},
                    "choices": [{"usage": {"prompt_tokens": 200, "completion_tokens": 80, "total_tokens": 280}}],
                    Fields.meta: {},
                },
                (300, 130, 450),
            ),
            (
                # Mixed: one block has total_tokens, the other omits it and falls back to prompt+completion
                {
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 170},
                    "choices": [{"usage": {"input_tokens": 20, "output_tokens": 8}}],
                    Fields.meta: {},
                },
                (120, 58, 198),
            ),
            (
                # Explicit zero total_tokens is preserved rather than coerced to None
                {
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    Fields.meta: {},
                },
                (0, 0, 0),
            ),
        ]
        for sample, expected in cases:
            with self.subTest(expected=expected):
                meta = op.process_single(sample)[Fields.meta]
                self.assertEqual(
                    (meta[MetaKeys.prompt_tokens], meta[MetaKeys.completion_tokens], meta[MetaKeys.total_tokens]),
                    expected,
                )

    def test_normalizes_string_and_invalid_token_values(self):
        """Numeric string counts/totals are coerced to int; invalid totals fall back to prompt+completion."""
        op = UsageCounterMapper(choices_key="choices", usage_key="usage", dedupe_identical_usage=True)
        cases = [
            (
                # Single block with numeric string total_tokens
                {
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": "15"},
                    Fields.meta: {},
                },
                (10, 5, 15),
            ),
            (
                # Multiple blocks with numeric strings across fields
                {
                    "usage": {"prompt_tokens": "10", "completion_tokens": "5", "total_tokens": "17"},
                    "choices": [{"usage": {"prompt_tokens": "20", "completion_tokens": "8", "total_tokens": "28"}}],
                    Fields.meta: {},
                },
                (30, 13, 45),
            ),
            (
                # Invalid total_tokens falls back to prompt_tokens + completion_tokens
                {
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": "not-a-number"},
                    "choices": [{"usage": {"prompt_tokens": 20, "completion_tokens": 8, "total_tokens": "30"}}],
                    Fields.meta: {},
                },
                (30, 13, 45),
            ),
            (
                # Invalid total_tokens with zero counts yields None
                {
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": "not-a-number"},
                    Fields.meta: {},
                },
                (0, 0, None),
            ),
            (
                # Explicit numeric string zero total_tokens is preserved as 0
                {
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": "0"},
                    Fields.meta: {},
                },
                (0, 0, 0),
            ),
        ]
        for sample, expected in cases:
            with self.subTest(expected=expected):
                meta = op.process_single(sample)[Fields.meta]
                self.assertEqual(
                    (meta[MetaKeys.prompt_tokens], meta[MetaKeys.completion_tokens], meta[MetaKeys.total_tokens]),
                    expected,
                )

    def test_dedupe_off_preserves_double_count(self):
        op = UsageCounterMapper(
            choices_key="response_choices",
            usage_key="response_usage",
            dedupe_identical_usage=False,
        )
        u = {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
        }
        sample = {
            "response_usage": dict(u),
            "response_choices": [{"usage": dict(u)}],
            Fields.meta: {},
        }
        out = op.process_single(sample)
        meta = out[Fields.meta]
        self.assertEqual(meta[MetaKeys.prompt_tokens], 200)
        self.assertEqual(meta[MetaKeys.completion_tokens], 100)
        self.assertEqual(meta[MetaKeys.total_tokens], 300)

    def test_input_output_token_names_given_directly(self):
        """Anthropic / LangChain name the counts input_tokens and output_tokens."""
        cases = [
            # Anthropic Messages API response: usage sits under the default usage_key
            ("usage", {"input_tokens": 12, "output_tokens": 7}, (12, 7, 19)),
            # LangChain AIMessage.usage_metadata
            ("usage_metadata", {"input_tokens": 12, "output_tokens": 7, "total_tokens": 19}, (12, 7, 19)),
            # no counts at all
            ("usage", {"input_tokens": None, "output_tokens": None}, (0, 0, None)),
        ]
        for usage_key, usage, expected in cases:
            with self.subTest(usage_key=usage_key, usage=usage):
                op = UsageCounterMapper(usage_key=usage_key)
                meta = op.process_single({usage_key: usage, Fields.meta: {}})[Fields.meta]
                self.assertEqual(
                    (meta[MetaKeys.prompt_tokens], meta[MetaKeys.completion_tokens], meta[MetaKeys.total_tokens]),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
