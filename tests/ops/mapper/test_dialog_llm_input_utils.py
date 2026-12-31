# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from data_juicer.ops.mapper.dialog_llm_input_utils import (
    TRUNCATION_MODES,
    build_dialog_turns_for_prompt,
    clip_query_response_pair,
    clip_text_for_dialog_prompt,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestBuildDialogTurnsForPrompt(DataJuicerTestCaseBase):
    def test_short_prompt_caps(self):
        self.assertEqual(clip_query_response_pair("hello", "abcdef", 1, 4), ("…", "abc…"))
        self.assertEqual(clip_query_response_pair("hello", "abcdef", 0, 6), ("hello", "abcdef"))

    def test_clip_modes(self):
        text = "a" * 50 + "b" * 50
        self.assertEqual(clip_text_for_dialog_prompt(text, 40, "cut"), "a" * 32 + "\n…[cut]…")
        self.assertEqual(clip_text_for_dialog_prompt(text, 40, "cut", "tail"), "\n…[cut]…\n" + "b" * 31)
        self.assertEqual(
            clip_text_for_dialog_prompt(text, 40, "cut", "head_tail"), "a" * 15 + "\n…[cut]…\n" + "b" * 16
        )

    def test_clip_modes_respect_limit(self):
        for mode in TRUNCATION_MODES:
            for limit in range(1, 12):
                with self.subTest(mode=mode, limit=limit):
                    self.assertEqual(len(clip_text_for_dialog_prompt("abcdefghijkl", limit, "cut", mode)), limit)
            self.assertEqual(clip_text_for_dialog_prompt("abcdefghijkl", 12, "cut", mode), "abcdefghijkl")
            self.assertEqual(clip_text_for_dialog_prompt("abcdefghijkl", 0, "cut", mode), "abcdefghijkl")

    def test_dedupes_last_turn_when_same_as_query_response(self):
        sample = {
            "dialog_history": [("u1", "a1"), ("u2", "a2")],
            "query": "u2",
            "response": "a2",
        }
        turns = build_dialog_turns_for_prompt(
            sample,
            history_key="dialog_history",
            query_key="query",
            response_key="response",
        )
        self.assertEqual(turns, [("u1", "a1"), ("u2", "a2")])

    def test_does_not_mutate_sample_dialog_history(self):
        hist = [("u1", "a1")]
        sample = {
            "dialog_history": hist,
            "query": "q",
            "response": "r",
        }
        build_dialog_turns_for_prompt(
            sample,
            history_key="dialog_history",
            query_key="query",
            response_key="response",
        )
        self.assertEqual(hist, [("u1", "a1")])

    def test_appends_when_query_differs_from_last_user(self):
        sample = {
            "dialog_history": [("u1", "a1")],
            "query": "u2",
            "response": "a2",
        }
        turns = build_dialog_turns_for_prompt(
            sample,
            history_key="dialog_history",
            query_key="query",
            response_key="response",
        )
        self.assertEqual(turns, [("u1", "a1"), ("u2", "a2")])


if __name__ == "__main__":
    unittest.main()
