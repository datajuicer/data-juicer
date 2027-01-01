# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import unittest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper.agent_dialog_normalize_mapper import (
    AgentDialogNormalizeMapper,
    _choices_to_text,
    _compress_head_tail,
    _content_to_text,
    _extract_skill_types,
    _extract_tool_types,
    _first_non_empty_str,
    _flatten_history_to_text,
    _get_tool_name_from_call,
    _last_user_assistant_msg_indices,
    _list_str_for_hf_meta,
    _messages_to_history,
    _tool_calls_summary,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AgentDialogNormalizeMapperTest(DataJuicerTestCaseBase):

    def test_empty_history_before_populated_history_in_worker(self):
        rows = [
            {"messages": [{"role": "user", "content": "First"}]},
            {"messages": []},
            {"messages": []},
            {"messages": [{"role": "user", "content": "Last"}, {"role": "tool", "content": "Done"}]},
        ]
        options = dict(text_key="normalized.text", history_key="normalized.history", query_key="prompt")
        dataset = NestedDataset.from_list(rows)
        serial = AgentDialogNormalizeMapper(num_proc=1, **options).run(dataset)
        parallel = AgentDialogNormalizeMapper(num_proc=2, **options).run(dataset)

        self.assertEqual(parallel.to_list(), serial.to_list())
        self.assertEqual(
            list(parallel["normalized.history"]),
            [[["First", ""]], [], [], [["Last", "[Tool result]\nDone"]]],
        )

    def test_schema_retains_existing_metadata_and_mapper_lineage(self):
        rows = [
            {"id": 1, "messages": [], Fields.meta: {"source": {"batch": 7}}},
            {
                "id": 2,
                "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello"}],
                "request_model": "local-model",
                "pt": "20261203",
                "total_cost_time": 2.5,
                Fields.meta: {"source": {"batch": 8}},
            },
        ]
        # from_list reads the input column names from the first row.
        rows[0].update(request_model=None, pt=None, total_cost_time=None)
        dataset = NestedDataset.from_list(rows)
        serial = AgentDialogNormalizeMapper(num_proc=1).run(dataset)
        parallel = AgentDialogNormalizeMapper(num_proc=2).run(dataset)
        self.assertEqual(parallel.to_list(), serial.to_list())
        empty, dialogue = parallel[Fields.meta]
        self.assertEqual(empty["source"], {"batch": 7})
        self.assertIsNone(empty[MetaKeys.agent_last_user_msg_idx])
        self.assertEqual(dialogue["source"], {"batch": 8})
        self.assertEqual(dialogue[MetaKeys.agent_request_id], "2")
        self.assertEqual(dialogue[MetaKeys.agent_request_model], "local-model")
        self.assertEqual(dialogue[MetaKeys.agent_pt], "20261203")
        self.assertEqual(dialogue[MetaKeys.agent_total_cost_time_ms], 2.5)
        self.assertEqual(dialogue[MetaKeys.agent_last_user_msg_idx], 0)
        self.assertEqual(dialogue[MetaKeys.agent_last_assistant_msg_idx], 1)

    def test_content_to_text_handles_multimodal_nested_and_reasoning_blocks(self):
        content = [
            {"type": "text", "text": {"value": " hello "}},
            {"type": "input_text", "text": [" world ", {"content": "!"}]},
            {"type": "thinking", "thinking": {"text": "plan"}},
            {"reasoning_content": ["step", {"value": "two"}]},
            {"type": "image_url", "image_url": "ignored"},
            " tail ",
        ]

        self.assertEqual(_content_to_text(content), "hello\nworld\n!\nplan\nstep\ntwo\ntail")
        self.assertEqual(_content_to_text({"content": {"text": "dict text"}}), "dict text")
        self.assertEqual(_content_to_text(None), "")
        self.assertEqual(_content_to_text(7), "7")

    def test_arrow_null_text_does_not_hide_reasoning_blocks(self):
        blocks = [{"reasoning_content": "plan"}, {"type": "text", "text": "answer"}]
        row = {
            "messages": [
                {"role": "user", "content": [{"type": "text", "text": "question"}]},
                {"role": "assistant", "content": blocks},
            ]
        }
        dataset = NestedDataset.from_list([row])
        result = AgentDialogNormalizeMapper().run(dataset)
        self.assertEqual(result[0]["dialog_history"], [["question", "plan\nanswer"]])

    def test_tool_name_and_summary_support_multiple_tool_formats(self):
        calls = [
            {"function": {"name": "search"}},
            {"function_call": {"name": "read_file"}},
            {"name": "search"},
            {"name": "write_file"},
            {"name": "extra"},
        ]

        self.assertEqual(_get_tool_name_from_call(calls[0]), "search")
        self.assertEqual(_get_tool_name_from_call(calls[1]), "read_file")
        self.assertIsNone(_get_tool_name_from_call("not a dict"))
        self.assertEqual(_tool_calls_summary(calls, max_names=2), "[Tool calls: search, read_file, ...+2]")
        self.assertEqual(_tool_calls_summary([], max_names=2), "")

    def test_process_single_keeps_tool_names_after_assistant_text(self):
        messages = [
            {"role": "user", "content": "Check my booking."},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {"id": "call_1", "function": {"name": "lookup", "arguments": '{"ref":"private"}'}},
                    {"function": {"name": "lookup"}},
                ],
            },
            {"role": "tool", "content": "Confirmed."},
        ]

        out = AgentDialogNormalizeMapper().process_single({"messages": messages})

        expected = "Checking.\n[Tool calls: lookup]\n[Tool result]\nConfirmed."
        self.assertEqual(out["response"], expected)
        self.assertEqual(out["dialog_history"], [("Check my booking.", expected)])
        self.assertEqual(out["text"], f"User: Check my booking.\n\nAssistant: {expected}")

    def test_process_single_keeps_repeated_tools_on_their_own_turns(self):
        mapper = AgentDialogNormalizeMapper()
        tools = ["get_reservation_details", "get_flight_status"]
        for last_tool in tools:
            with self.subTest(last_tool=last_tool):
                messages = [
                    {"role": "user", "content": "Check my booking."},
                    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_reservation_details"}]},
                    {"role": "tool", "content": "Confirmed."},
                    {"role": "user", "content": "Check my flight."},
                    {"role": "assistant", "content": "", "tool_calls": [{"name": "get_flight_status"}]},
                    {"role": "tool", "content": "On time."},
                    {"role": "user", "content": "Check my booking again."},
                    {"role": "assistant", "content": "Checking.", "tool_calls": [{"name": last_tool}]},
                ]

                out = mapper.process_single({"messages": messages})

                self.assertEqual(out[Fields.meta][MetaKeys.agent_tool_types], tools)
                expected = f"Checking.\n[Tool calls: {last_tool}]"
                self.assertEqual(out["dialog_history"][-1], ("Check my booking again.", expected))
                self.assertEqual(out["response"], expected)
                self.assertTrue(out["text"].endswith(f"Assistant: {expected}"))

    def test_choice_completes_the_last_turn_after_parallel_tool_results(self):
        messages = [
            {"role": "user", "content": "Start"},
            {"role": "assistant", "content": "Ready"},
            {"role": "user", "content": "Compare"},
            {
                "role": "assistant",
                "tool_calls": [{"id": "a", "function": {"name": "left"}}, {"id": "b", "function": {"name": "right"}}],
            },
            {"role": "tool", "tool_call_id": "b", "content": "7"},
            {"role": "tool", "tool_call_id": "a", "content": "3"},
        ]
        reply = {"role": "assistant", "content": "Right is larger."}
        op = AgentDialogNormalizeMapper(choices_key="response_choices", num_proc=1)
        expected = "[Tool calls: left, right]\n[Tool result]\n7\n[Tool result]\n3\n\nRight is larger."
        for inline in (False, True):
            with self.subTest(inline=inline):
                row = {
                    "messages": messages + ([reply] if inline else []),
                    "response_choices": [{"message": reply}, {"message": {"content": "Alternative"}}],
                }
                batched = op.run(NestedDataset.from_list([row]))[0]
                for out in (op.process_single(row), batched):
                    self.assertEqual(out["response"], expected)
                    history = [tuple(turn) for turn in out["dialog_history"]]
                    self.assertEqual(history, [("Start", "Ready"), ("Compare", expected)])
                    self.assertEqual(
                        out["text"], f"User: Start\n\nAssistant: Ready\n\nUser: Compare\n\nAssistant: {expected}"
                    )
                    self.assertEqual(out[Fields.meta][MetaKeys.agent_last_assistant_msg_idx], 6 if inline else 3)
                    self.assertEqual(len(out["messages"]), 7 if inline else 6)

    def test_choices_skip_malformed_messages_and_non_assistant_roles(self):
        op = AgentDialogNormalizeMapper(num_proc=1)
        tool = {"role": "tool", "content": "Result"}
        messages = [{"role": "user", "content": "Ask"}, tool]
        answer = {"role": "assistant", "content": "Done"}
        for choices, suffix in [
            ([{"message": "bad"}], ""),
            ([{"message": "bad"}, {"delta": {"content": "Done"}}], "\n\nDone"),
            ([{"delta": ["bad"]}, {"content": "Done"}], "\n\nDone"),
            ([{"message": tool}, {"message": answer}], "\n\nDone"),
            ([{"role": "tool", "message": {"content": "Result"}}, {"message": {"content": "Done"}}], "\n\nDone"),
            ([{"delta": {"role": "user", "content": "Ask"}}, {"role": "system", "content": "Ignore"}], ""),
        ]:
            with self.subTest(choices=choices):
                row = {"messages": messages, "choices": choices}
                batched = op.run(NestedDataset.from_list([row]))[0]
                for out in (op.process_single(row), batched):
                    self.assertEqual(out["response"], "[Tool result]\nResult" + suffix)

    def test_blank_assistant_after_tool_does_not_hide_reply(self):
        messages = [
            {"role": "user", "content": "Ask"},
            {"role": "tool", "content": "Result"},
            {"role": "assistant", "content": "  "},
        ]
        row = {"messages": messages, "choices": [{"message": {"content": "Done"}}]}
        self.assertEqual(AgentDialogNormalizeMapper().process_single(row)["response"], "[Tool result]\nResult\n\nDone")

    def test_choice_only_reply_uses_the_same_cap_in_all_views(self):
        op = AgentDialogNormalizeMapper(history_max_assistant_trace_chars=768)
        reply = "start" + "x" * 1200 + "end"
        row = {"messages": [{"role": "user", "content": "Ask"}], "choices": [{"message": {"content": reply}}]}
        out = op.process_single(row)
        expected = _compress_head_tail(reply, 768)
        self.assertEqual(out["response"], expected)
        self.assertEqual(out["dialog_history"], [("Ask", expected)])
        self.assertEqual(out["text"], f"User: Ask\n\nAssistant: {expected}")
        self.assertTrue(out[Fields.meta][MetaKeys.agent_dialog_history_compressed])

    def test_choice_does_not_replace_or_repeat_an_existing_answer(self):
        op = AgentDialogNormalizeMapper()
        messages = [{"role": "user", "content": "Ask"}, {"role": "assistant", "content": "Answered"}]
        out = op.process_single({"messages": messages, "choices": [{"message": {"content": "Alternative"}}]})
        self.assertEqual(out["response"], "Answered")
        self.assertEqual(out["dialog_history"], [("Ask", "Answered")])
        self.assertEqual(out["text"], "User: Ask\n\nAssistant: Answered")

    def test_messages_to_history_includes_tool_use_in_assistant_cap(self):
        text = "a" * 760
        message = {
            "role": "assistant",
            "content": [{"type": "text", "text": text}],
            "tool_use": [{"name": "search", "input": {"query": "private"}}],
        }
        flag = [False]

        history = _messages_to_history([message], history_max_assistant_trace_chars=768, compressed_ref=flag)

        self.assertTrue(flag[0])
        self.assertEqual(history, [("", _compress_head_tail(text + "\n[Tool calls: search]", 768))])

    def test_messages_to_history_skips_existing_or_empty_tool_summary(self):
        messages = [
            {"role": "assistant", "content": "Checking.\n[Tool calls: lookup]", "tool_calls": [{"name": "lookup"}]},
            {
                "role": "assistant",
                "content": "Done.",
                "tool_calls": [{"function": {"arguments": "private"}}, {"name": " "}, {"name": 7}],
            },
        ]

        self.assertEqual(_messages_to_history(messages), [("", "Checking.\n[Tool calls: lookup]\n\nDone.")])

    def test_messages_to_history_accumulates_multiple_assistant_turns(self):
        messages = [
            {"role": "user", "content": "List the folder"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "ls", "arguments": "{}"}}],
            },
            {"role": "tool", "content": "Error: not found"},
            {"role": "assistant", "content": "Retrying with another path."},
            {"role": "tool", "content": "file.txt"},
            {"role": "assistant", "content": "Found file.txt."},
        ]

        history = _messages_to_history(messages)

        self.assertEqual(len(history), 1)
        q, r = history[0]
        self.assertEqual(q, "List the folder")
        self.assertIn("[Tool calls:", r)
        self.assertIn("Retrying with another path.", r)
        self.assertIn("Found file.txt.", r)
        self.assertIn("[Tool result]", r)
        self.assertIn("not found", r)

    def test_messages_to_history_preserves_long_response_and_turn_boundaries(self):
        messages = [{"role": "tool", "content": "no open turn"}, {"role": "user", "content": ""}]
        response_parts = []
        for index in range(256):
            assistant = f"检查 {index}"
            result = f"结果 {index}"
            messages.extend(
                [
                    {"role": "assistant", "content": assistant},
                    {"role": "assistant", "content": ""},
                    {"role": "tool", "content": result},
                ]
            )
            response_parts.append(f"{assistant}\n[Tool result]\n{result}")
        messages.extend([{"role": "user", "content": "Next"}, {"role": "tool", "content": "Done"}])

        self.assertEqual(
            _messages_to_history(messages),
            [("", "\n\n".join(response_parts)), ("Next", "[Tool result]\nDone")],
        )

    def test_messages_to_history_caps_each_fragment_before_the_next_append(self):
        cap = 768
        first, second, third = "a" * 900, "b" * 500, "c" * 120
        before_tool = _compress_head_tail(first, cap)
        before_assistant = _compress_head_tail(before_tool + "\n[Tool result]\n" + second, cap)
        expected = _compress_head_tail(before_assistant + "\n\n" + third, cap)
        flag = [False]

        history = _messages_to_history(
            [
                {"role": "assistant", "content": first},
                {"role": "tool", "content": second},
                {"role": "assistant", "content": third},
            ],
            history_max_assistant_trace_chars=cap,
            compressed_ref=flag,
        )

        self.assertEqual(history, [("", expected)])
        self.assertTrue(flag[0])

    def test_messages_to_history_system_lone_assistant_tool_and_caps(self):
        flag = [False]
        history = _messages_to_history(
            [
                {"role": "system", "content": "You are terse."},
                {"role": "user", "content": "U" * 500},
                {"role": "assistant", "content": "A" * 500},
                {"role": "tool", "content": "T" * 500},
                {"role": "assistant", "content": "standalone assistant"},
                {"role": "tool", "content": "orphan tool"},
            ],
            include_system_in_first_user=True,
            history_tool_result_max_chars=120,
            history_max_assistant_trace_chars=180,
            history_max_user_chars=140,
            compressed_ref=flag,
        )

        self.assertTrue(flag[0])
        self.assertEqual(len(history), 1)
        self.assertIn("You are terse.", history[0][0])
        self.assertLessEqual(len(history[0][0]), 140)
        self.assertLessEqual(len(history[0][1]), 180)
        self.assertTrue("omitted" in history[0][1] or "truncated" in history[0][1])

    def test_messages_to_history_tool_result_head_tail_cap(self):
        head = "ERROR: upstream timeout\n"
        mid = "x" * 5000
        tail = "\nstack: final line"
        payload = head + mid + tail
        messages = [
            {"role": "user", "content": "run"},
            {"role": "assistant", "content": "ok", "tool_calls": []},
            {"role": "tool", "content": payload},
        ]
        flag = [False]

        history = _messages_to_history(messages, history_tool_result_max_chars=800, compressed_ref=flag)

        self.assertTrue(flag[0])
        _q, r = history[0]
        self.assertTrue(head.strip() in r or head[:20] in r)
        self.assertIn("final line", r)
        self.assertIn("omitted from middle", r)

    def test_history_caps_smaller_than_truncation_marker(self):
        messages = [
            {"role": "user", "content": "abcdefghijk"},
            {"role": "assistant", "content": "123456789"},
        ]
        history = _messages_to_history(messages, history_max_user_chars=5, history_max_assistant_trace_chars=1)
        self.assertEqual(history, [("abcd…", "…")])

    def test_compress_head_tail_small_budget_uses_short_marker(self):
        text = "abcdef" * 100
        out = _compress_head_tail(text, max_chars=80)

        self.assertLessEqual(len(out), 120)
        self.assertTrue(out.startswith("abcdef"))
        self.assertIn("truncated", out)

    def test_extract_tool_and_skill_types_are_unique_and_ordered(self):
        messages = [
            {
                "role": "assistant",
                "content": "Check tools/search/SKILL.md\n## browser.search\n## 123ignore",
                "tool_calls": [{"function": {"name": "search"}}, {"name": "search"}, {"name": "read"}],
            },
            {"role": "assistant", "content": "More docs: c:\\agents\\review\\SKILL.md\n## review"},
        ]

        self.assertEqual(_extract_tool_types(messages), ["search", "read"])
        self.assertEqual(_extract_skill_types(messages), ["search", "browser.search", "review"])

    def test_choices_indices_first_non_empty_and_flatten_helpers(self):
        messages = [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            "bad",
        ]
        choices = [
            {"message": {"content": ""}},
            {"delta": {"content": [{"type": "text", "text": "from delta"}]}},
        ]

        self.assertEqual(_last_user_assistant_msg_indices(messages), (3, 2))
        self.assertEqual(_first_non_empty_str({"a": " ", "b": 3}, ["a", "b"]), "3")
        self.assertIsNone(_first_non_empty_str({"a": None}, ["a"]))
        self.assertEqual(_choices_to_text(choices), "from delta")
        self.assertEqual(_choices_to_text([{"message": {"content": " final "}}]), "final")
        self.assertEqual(_choices_to_text("bad"), "")
        self.assertEqual(
            _flatten_history_to_text([("q", "r"), ("q2", "")], "Human", "Bot"),
            "Human: q\n\nBot: r\n\nHuman: q2",
        )

    def test_list_str_for_hf_meta_empty_uses_string_placeholder(self):
        self.assertEqual(_list_str_for_hf_meta([]), [""])
        self.assertEqual(_list_str_for_hf_meta(["", None, "  "]), [""])
        self.assertEqual(_list_str_for_hf_meta(["a", " b "]), ["a", "b"])

    def test_process_single_populates_text_history_meta_lineage_and_choices_fallback(self):
        op = AgentDialogNormalizeMapper(
            text_key="text",
            history_key="dialog_history",
            query_key="query",
            response_key="response",
            include_system_in_first_user=True,
            user_label="Human",
            assistant_label="Bot",
        )
        sample = {
            "id": "root-id",
            "request_id": " req-1 ",
            "request_model": "m1",
            "pt": "2026-06-29",
            "total_cost_time": 321,
            "messages": [
                {"role": "system", "content": "system prompt"},
                {"role": "user", "content": "question"},
                {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "search"}}]},
                {"role": "tool", "content": "ok"},
                {"role": "user", "content": "final question"},
            ],
            "choices": [{"message": {"content": "final answer"}}],
        }

        out = op.process_single(sample)
        meta = out[Fields.meta]

        self.assertEqual(out["query"], "final question")
        self.assertEqual(out["response"], "final answer")
        self.assertEqual(out["dialog_history"][0][0], "system prompt\n\nquestion")
        self.assertIn("Human: system prompt", out["text"])
        self.assertIn("Bot: [Tool calls: search]", out["text"])
        self.assertFalse(meta[MetaKeys.agent_dialog_history_compressed])
        self.assertEqual(meta[MetaKeys.agent_turn_count], 2)
        self.assertEqual(meta[MetaKeys.agent_tool_types], ["search"])
        self.assertEqual(meta[MetaKeys.agent_skill_types], [""])
        self.assertEqual(meta[MetaKeys.agent_last_user_msg_idx], 4)
        self.assertEqual(meta[MetaKeys.agent_last_assistant_msg_idx], 2)
        self.assertEqual(meta[MetaKeys.agent_request_id], "req-1")
        self.assertEqual(meta[MetaKeys.agent_request_model], "m1")
        self.assertEqual(meta[MetaKeys.agent_pt], "2026-06-29")
        self.assertEqual(meta[MetaKeys.agent_total_cost_time_ms], 321)

    def test_process_single_sets_compression_bool_and_can_disable_tag_extraction(self):
        op = AgentDialogNormalizeMapper(
            text_key="text",
            history_key="dialog_history",
            query_key="query",
            response_key="response",
            extract_tool_skill_tags=False,
            copy_lineage_fields=False,
            copy_request_id=False,
            history_tool_result_max_chars=120,
        )
        sample = {
            "id": "1",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "calling"},
                {"role": "tool", "content": "A" * 400},
            ],
        }

        out = op.process_single(sample)

        self.assertTrue(out[Fields.meta][MetaKeys.agent_dialog_history_compressed])
        self.assertNotIn(MetaKeys.agent_tool_types, out[Fields.meta])
        self.assertNotIn(MetaKeys.agent_skill_types, out[Fields.meta])
        self.assertNotIn(MetaKeys.agent_request_id, out[Fields.meta])
        self.assertTrue("omitted from middle" in out["response"] or "truncated" in out["response"])

    def test_process_single_non_list_messages_still_sets_stable_meta_defaults(self):
        op = AgentDialogNormalizeMapper()

        out = op.process_single({"messages": "bad"})

        self.assertEqual(out["text"], "")
        self.assertEqual(out["dialog_history"], [])
        self.assertEqual(out["query"], "")
        self.assertEqual(out["response"], "")
        self.assertEqual(out[Fields.meta][MetaKeys.agent_dialog_history_compressed], False)
        self.assertEqual(out[Fields.meta][MetaKeys.agent_tool_types], [""])
        self.assertEqual(out[Fields.meta][MetaKeys.agent_skill_types], [""])


if __name__ == "__main__":
    unittest.main()
