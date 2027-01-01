# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import unittest

from data_juicer.ops.mapper.pii_redaction_mapper import (
    PLACEHOLDER_BANK_CARD,
    PLACEHOLDER_IP,
    PLACEHOLDER_JWT,
    PLACEHOLDER_MAC,
    PLACEHOLDER_PEM,
    PLACEHOLDER_URL,
    PiiRedactionMapper,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestPiiRedactionExtended(DataJuicerTestCaseBase):
    def _m(self, **kwargs):
        return PiiRedactionMapper(text_key="text", **kwargs)

    def test_extended_url_jwt_ip(self):
        m = self._m(mask_urls=True)  # URL off by default, explicitly enable
        raw = (
            "see https://api.example.com/v1?token=secret "
            "and eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.sig "
            "host 203.0.113.5 ok"
        )
        out = m._redact_text(raw)
        self.assertIn(PLACEHOLDER_URL, out)
        self.assertIn(PLACEHOLDER_JWT, out)
        self.assertIn(PLACEHOLDER_IP, out)

    def test_cn_phone_and_id_card_next_to_cjk_text(self):
        m = self._m()
        out = m._redact_text("我的手机号是13812345678，身份证号110101199003071234。")
        self.assertEqual(out, "我的手机号是[PHONE_REDACTED]，身份证号[ID_CARD_REDACTED]。")
        # still not matched inside longer ASCII tokens such as hashes
        self.assertEqual(m._redact_text("sha deadbeef13812345678cafe"), "sha deadbeef13812345678cafe")

    def test_international_phones_in_groups(self):
        m = self._m()
        for phone in [
            "+1 415 555 0100",
            "+1 (415) 555-0100",
            "+1-415-555-0100",
            "+1.415.555.0100",
            "+44 20 7946 0958",
            "+44 (0)20 7946 0958",
            "+44 7911 123456",
            "+49 30 12345678",
            "+33 1 23 45 67 89",
            "+7 495 123-45-67",
            "+91 98765 43210",
            "+86 138 0013 8000",
        ]:
            self.assertEqual(m._redact_text(f"call {phone}, thanks"), "call [PHONE_REDACTED], thanks")
            self.assertEqual(m._redact_text(f"电话{phone}请回电"), "电话[PHONE_REDACTED]请回电")
        self.assertEqual(m._redact_text("+44 20 7946 0958 3 times"), "[PHONE_REDACTED] 3 times")
        # numbers that only look like grouped phones stay
        for raw in [
            "UTC+8 2024-01-15 10:30",
            "prices +12.5 13.25 14.75",
            "+40.6894-074.0447/",
            "Wed Oct 10 20:19:24 +1000 2018",
            "+1 234 567 users",
            "+5 10-20 mg",
        ]:
            self.assertEqual(m._redact_text(raw), raw)

    def test_tokens_next_to_cjk_text(self):
        m = self._m()
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln"
        cases = {
            f"令牌是{jwt}，已过期": "令牌是[JWT_REDACTED]，已过期",
            "电话+8613812345678请回电": "电话[PHONE_REDACTED]请回电",
            "MAC地址00:1A:2B:3C:4D:5E的设备": "MAC地址[MAC_REDACTED]的设备",
            "用户ou_0123456789abcdef0123456789abcdef发来消息": "用户[CHANNEL_ID_REDACTED]发来消息",
            "用户uid_abcdef0123456789xyz发来消息": "用户[CHANNEL_ID_REDACTED]发来消息",
            "当前channel: feishu通知": "当前channel: [CHANNEL_ID_REDACTED]通知",
            "当前的channel: 飞书发送": "当前的channel: [CHANNEL_ID_REDACTED]发送",
        }
        for raw, expected in cases.items():
            self.assertEqual(m._redact_text(raw), expected)
        # still not matched inside longer ASCII tokens
        self.assertEqual(m._redact_text("abcuid_abcdef0123456789xyz"), "abcuid_abcdef0123456789xyz")

    def test_extended_ipv6_mac_pem(self):
        m = self._m()  # PEM/IP/MAC on by default
        raw = (
            "addr [2001:db8::1]:443 mac aa:bb:cc:dd:ee:ff key:\n"
            "-----BEGIN PRIVATE KEY-----\nMIIE\n-----END PRIVATE KEY-----"
        )
        out = m._redact_text(raw)
        self.assertIn(PLACEHOLDER_IP, out)
        self.assertIn(PLACEHOLDER_MAC, out)
        self.assertIn(PLACEHOLDER_PEM, out)

    def test_bracketed_ipv6_without_port(self):
        m = self._m()
        self.assertEqual(m._redact_text("[2001:db8::1] is up"), "[IP_REDACTED] is up")
        self.assertEqual(m._redact_text("ping [fe80::1]."), "ping [IP_REDACTED].")
        self.assertEqual(m._redact_text("http://[2001:db8::1]/x"), "http://[IP_REDACTED]/x")
        self.assertEqual(m._redact_text("地址[2001:db8::1]:8080的服务"), "地址[IP_REDACTED]的服务")
        self.assertEqual(m._redact_text("[1:2:3:4:5:6:7:8]"), "[IP_REDACTED]")
        # brackets that do not hold an IPv6 address are left alone
        for text in ("[123]x", "[cafe]x", "[12:01:33]INFO", "[...]", "listen [::]:80"):
            self.assertEqual(m._redact_text(text), text)

    def test_extended_url_off_by_default(self):
        """URL masking is off by default, but JWT and IP are on."""
        m = self._m()
        raw = "https://x.com eyJh.eyJh.sig 1.2.3.4"
        out = m._redact_text(raw)
        # URL not replaced (mask_urls=False by default)
        self.assertIn("https://x.com", out)
        # JWT and IP are replaced by default
        self.assertIn(PLACEHOLDER_JWT, out)
        self.assertIn(PLACEHOLDER_IP, out)

    def test_extra_patterns_reject_invalid_regex(self):
        # a typo in a custom pattern must not silently turn its redaction off
        with self.assertRaisesRegex(ValueError, r"EMP-"):
            self._m(extra_patterns=[(r"ticket-\d+", "[TICKET]"), (r"(?P<id>EMP-\d+", "[EMP]")])

    def test_redact_text_empty_and_disabled_masks(self):
        m = self._m(mask_emails=False, mask_paths=False, mask_secrets=False)
        self.assertEqual(m._redact_text(""), "")
        self.assertIsNone(m._redact_text(None))
        raw = "mail dev@example.com path /home/alice/a.txt token=abc"
        self.assertEqual(m._redact_text(raw), raw)

    def test_redact_value_recurses_nested_dicts_and_lists(self):
        m = self._m()
        payload = {
            "safe": "dev@example.com",
            "tool": {
                "arguments": "open /tmp/secret.txt",
                "nested": [{"path": "C:\\Users\\alice\\secret.txt"}],
            },
            "items": ["call 13800138000", {"file_path": "/home/bob/data.json"}],
            "meta": {"file_paths": ["/home/carol/a.txt"]},
        }
        m._redact_value(payload)
        self.assertIn("dev@example.com", payload["safe"])
        self.assertIn("[PATH_REDACTED]", payload["tool"]["arguments"])
        self.assertIn("[PATH_REDACTED]", payload["tool"]["nested"][0]["path"])
        self.assertEqual(payload["items"][0], "call 13800138000")
        self.assertIn("[PATH_REDACTED]", payload["items"][1]["file_path"])
        self.assertIn("[PATH_REDACTED]", payload["meta"]["file_paths"][0])

    def test_process_single_keeps_media_paths(self):
        m = self._m()
        out = m.process_single(
            {
                "text": "contact dev@example.com",
                "images": ["/home/alice/photos/cat.jpg", "/data/imgs/dog.png"],
                "videos": ["/tmp/clip.mp4"],
                "audios": ["/Users/bob/a.wav"],
                "tags": ["user_id: 42"],
            }
        )
        self.assertIn("[EMAIL_REDACTED]", out["text"])
        self.assertEqual(out["images"], ["/home/alice/photos/cat.jpg", "/data/imgs/dog.png"])
        self.assertEqual(out["videos"], ["/tmp/clip.mp4"])
        self.assertEqual(out["audios"], ["/Users/bob/a.wav"])
        self.assertEqual(out["tags"], ["user_id: 42"])

    def test_process_single_redacts_list_in_redact_keys(self):
        m = self._m(redact_keys=["notes"], messages_key=None)
        out = m.process_single({"notes": ["call 13800138000", "plain", "/home/alice/a.txt"]})
        self.assertIn("[PHONE_REDACTED]", out["notes"][0])
        self.assertEqual(out["notes"][1], "plain")
        self.assertIn("[PATH_REDACTED]", out["notes"][2])

    def test_process_single_redacts_nested_lists(self):
        m = self._m()
        out = m.process_single({"tool": {"arguments": {"files": ["/home/alice/a.txt"]}}})
        self.assertEqual(out["tool"]["arguments"]["files"], ["[PATH_REDACTED]"])
        out = m.process_single({"tool": {"arguments": {"commands": ["token=abc"]}}})
        self.assertEqual(out["tool"]["arguments"]["commands"], ["token=[REDACTED]"])

        m = self._m(redact_keys=["notes"], messages_key=None)
        out = m.process_single({"notes": [{"commands": ["token=abc"]}]})
        self.assertEqual(out["notes"][0]["commands"], ["token=[REDACTED]"])
        out = m.process_single({"notes": [{"commands": ["token=abc"]}, ["call 13800138000"]]})
        self.assertEqual(out["notes"], [{"commands": ["token=[REDACTED]"]}, ["call [PHONE_REDACTED]"]])
        out = m.process_single({"notes": {"commands": ["token=abc"]}})
        self.assertEqual(out["notes"], {"commands": ["token=[REDACTED]"]})

    def test_redact_messages_handles_content_blocks_and_tool_calls(self):
        m = self._m(mask_urls=True)
        messages = [
            "ignore",
            {
                "content": [
                    {"text": "email dev@example.com"},
                    {"content": "url https://example.com/a?token=x"},
                    "phone +1 5551234567",
                ],
                "tool_calls": [
                    {"function": {"arguments": "path=/home/alice/file.txt"}},
                    {"arguments": {"path": "\\\\server\\share\\file.txt"}},
                    "ignore",
                ],
                "tool_use": [
                    {"function_call": {"arguments": {"file": "/tmp/x.txt"}}},
                    {"arguments": "token=abc"},
                ],
            },
            {"content": "id session_id=abc123"},
        ]
        m._redact_messages(messages)
        msg = messages[1]
        self.assertIn("[EMAIL_REDACTED]", msg["content"][0]["text"])
        self.assertIn("[URL_REDACTED]", msg["content"][1]["content"])
        self.assertIn("[PHONE_REDACTED]", msg["content"][2])
        self.assertIn("[PATH_REDACTED]", msg["tool_calls"][0]["function"]["arguments"])
        self.assertIn("[PATH_REDACTED]", msg["tool_calls"][1]["arguments"]["path"])
        self.assertIn("[PATH_REDACTED]", msg["tool_use"][0]["function_call"]["arguments"]["file"])
        self.assertIn("[REDACTED]", msg["tool_use"][1]["arguments"])
        self.assertIn("[ID_REDACTED]", messages[2]["content"])

    def test_default_redact_keys_follow_messages_key(self):
        sample = {
            "text": "hi",
            "conversations": [{"role": "user", "content": "Email alice@example.com"}],
        }
        m = self._m(messages_key="conversations")
        out = m.process_single(sample)
        self.assertNotIn("alice@example.com", out["conversations"][0]["content"])
        self.assertIn("conversations", m.redact_keys)
        # with the default messages_key the default keys are unchanged
        self.assertEqual(
            self._m().redact_keys, ["text", "query", "response", "dialog_history", "messages"]
        )

    def test_custom_messages_key_keeps_default_messages_redacted(self):
        sample = {
            "text": "hi",
            "messages": [{"role": "user", "content": "Email bob@example.com"}],
            "conversations": [{"role": "user", "content": "Email alice@example.com"}],
        }
        out = self._m(messages_key="conversations").process_single(sample)
        self.assertNotIn("alice@example.com", out["conversations"][0]["content"])
        self.assertNotIn("bob@example.com", out["messages"][0]["content"])

    def test_redact_messages_ignores_non_list(self):
        m = self._m()
        self.assertIsNone(m._redact_messages({"content": "dev@example.com"}))

    def test_tool_arguments_dict_redacted_like_json_string(self):
        args = {
            "to": "dev@example.com",
            "body": "call 13800138000",
            "api_key": "sk-abc123",
            "user_id": "u-42",
            "pad_token": "<pad>",
            "count": 3,
        }
        messages = [
            {"role": "assistant", "tool_calls": [{"function": {"arguments": json.dumps(args)}}]},
            {"role": "assistant", "tool_calls": [{"function": {"arguments": dict(args)}}]},
        ]
        out = self._m().process_single({"messages": messages})
        expected = {
            "to": "[EMAIL_REDACTED]",
            "body": "call [PHONE_REDACTED]",
            "api_key": "[REDACTED]",
            "user_id": "[ID_REDACTED]",
            "pad_token": "<pad>",
            "count": 3,
        }
        self.assertEqual(json.loads(out["messages"][0]["tool_calls"][0]["function"]["arguments"]), expected)
        self.assertEqual(out["messages"][1]["tool_calls"][0]["function"]["arguments"], expected)

        m = self._m(mask_secrets=False, mask_ids=False)
        out = m.process_single({"tool": {"arguments": {"api_key": "sk-abc123", "user_id": "u-42"}}})
        self.assertEqual(out["tool"]["arguments"], {"api_key": "sk-abc123", "user_id": "u-42"})

    def test_json_string_arguments_redacted_after_escapes(self):
        # In JSON text, escapes such as \n and \u624b sit right before the next token.
        args = {
            "body": "Hi,\n13800138000\n110101199003071234\npassword: hunter2\n/home/alice/a.txt",
            "note": "我的手机13800138000, 邮箱dev@example.com",
            "log": "user_id=u-42\tdev@example.com",
            "quote": 'he said "token: abc"',
        }
        expected = {
            "body": "Hi,\n[PHONE_REDACTED]\n[ID_CARD_REDACTED]\npassword: [REDACTED]\n[PATH_REDACTED]",
            "note": "我的手机[PHONE_REDACTED], 邮箱[EMAIL_REDACTED]",
            "log": "user_id=[ID_REDACTED]\t[EMAIL_REDACTED]",
            "quote": 'he said "token: [REDACTED]"',
        }
        for ensure_ascii in (True, False):
            arguments = json.dumps(args, ensure_ascii=ensure_ascii)
            sample = {
                "messages": [
                    {"role": "assistant", "tool_calls": [{"function": {"arguments": arguments}}]},
                    {"role": "assistant", "tool_use": [{"arguments": arguments}]},
                    {"role": "assistant", "content": [{"type": "tool_use", "input": arguments}]},
                ],
                "tool": {"arguments": arguments},
            }
            out = self._m().process_single(sample)
            messages = out["messages"]
            for redacted in (
                messages[0]["tool_calls"][0]["function"]["arguments"],
                messages[1]["tool_use"][0]["arguments"],
                messages[2]["content"][0]["input"],
                out["tool"]["arguments"],
            ):
                self.assertEqual(json.loads(redacted), expected)
                self.assertEqual(redacted.isascii(), ensure_ascii)

    def test_json_string_arguments_stay_valid_json(self):
        m = self._m()
        arguments = '{"user_id":42,"phone":13800138000,"count":3,"ok":true,"tags":["dev@example.com",7]}'
        out = m.process_single({"tool": {"arguments": arguments}})
        self.assertEqual(
            out["tool"]["arguments"],
            '{"user_id":"[ID_REDACTED]","phone":"[PHONE_REDACTED]","count":3,"ok":true,'
            '"tags":["[EMAIL_REDACTED]",7]}',
        )
        # Unchanged JSON keeps its layout, and other text is redacted as plain text.
        for arguments, expected in (
            ('{ "count" : 3 }', '{ "count" : 3 }'),
            ("[1, 2", "[1, 2"),
            ("path=/home/alice/a.txt", "path=[PATH_REDACTED]"),
            ('"dev@example.com"', '"[EMAIL_REDACTED]"'),
        ):
            out = m.process_single({"tool": {"arguments": arguments}})
            self.assertEqual(out["tool"]["arguments"], expected)

    def test_redact_messages_tool_use_input_and_tool_result_content(self):
        messages = [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_01",
                        "name": "send",
                        "input": {"to": "dev@example.com", "password": "hunter2"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "toolu_01",
                        "content": [{"type": "text", "text": "sent from 13800138000"}],
                    }
                ],
            },
        ]
        self._m()._redact_messages(messages)
        tool_use = messages[0]["content"][0]
        self.assertEqual(tool_use["input"], {"to": "[EMAIL_REDACTED]", "password": "[REDACTED]"})
        self.assertEqual(tool_use["id"], "toolu_01")
        self.assertEqual(messages[1]["content"][0]["content"][0]["text"], "sent from [PHONE_REDACTED]")

    def test_json_tool_results_redacted_after_escapes(self):
        # Tool output is often json.dumps text, where \n and 手 sit right before the next token.
        record = {"note": "我的手机13800138000", "address": "Line 1\ndev@example.com\n110101199003071234"}
        expected = {"note": "我的手机[PHONE_REDACTED]", "address": "Line 1\n[EMAIL_REDACTED]\n[ID_CARD_REDACTED]"}
        for ensure_ascii in (True, False):
            result = json.dumps(record, ensure_ascii=ensure_ascii)
            messages = [
                {"role": "tool", "tool_call_id": "call_1", "content": result},
                {"role": "tool", "tool_call_id": "call_2", "content": [{"type": "text", "text": result}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": result}]},
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "content": [{"type": "text", "text": result}]}],
                },
            ]
            out = self._m().process_single({"messages": messages})["messages"]
            for redacted in (
                out[0]["content"],
                out[1]["content"][0]["text"],
                out[2]["content"][0]["content"],
                out[3]["content"][0]["content"][0]["text"],
            ):
                self.assertEqual(json.loads(redacted), expected)
                self.assertEqual(redacted.isascii(), ensure_ascii)
        # tool output that is not JSON is redacted as plain text
        out = self._m().process_single({"messages": [{"role": "tool", "content": "sent to dev@example.com"}]})
        self.assertEqual(out["messages"][0]["content"], "sent to [EMAIL_REDACTED]")

    def test_json_object_keys_redacted(self):
        m = self._m()
        arguments = json.dumps({"scores": {"dev@example.com": 3, "ops@example.com": 4, "手机13800138000": 1}})
        out = m.process_single({"tool": {"arguments": arguments}})
        # keys that end up equal stay separate entries
        self.assertEqual(
            out["tool"]["arguments"],
            '{"scores": {"[EMAIL_REDACTED]": 3, "[EMAIL_REDACTED]": 4, "\\u624b\\u673a[PHONE_REDACTED]": 1}}',
        )
        result = json.dumps({"dev@example.com": {"plan": "pro"}}, ensure_ascii=False)
        out = m.process_single({"messages": [{"role": "tool", "content": result}]})
        self.assertEqual(out["messages"][0]["content"], '{"[EMAIL_REDACTED]": {"plan": "pro"}}')

    def test_json_tool_result_keeps_layout(self):
        record = {"user": {"email": "dev@example.com", "plan": "专业版"}, "count": 2}
        expected = {"user": {"email": "[EMAIL_REDACTED]", "plan": "专业版"}, "count": 2}
        for indent in (2, 4):
            result = json.dumps(record, indent=indent, ensure_ascii=False) + "\n"
            out = self._m().process_single({"messages": [{"role": "tool", "content": result}]})
            self.assertEqual(out["messages"][0]["content"], json.dumps(expected, indent=indent, ensure_ascii=False) + "\n")

    def test_process_single_redacts_dict_values_in_redact_keys_only(self):
        out = self._m().process_single(
            {
                "response": {"answer": "mail dev@example.com", "session_id": "abc"},
                "meta": {"author": "dev@example.com"},
            }
        )
        self.assertEqual(out["response"], {"answer": "mail [EMAIL_REDACTED]", "session_id": "[ID_REDACTED]"})
        self.assertEqual(out["meta"], {"author": "dev@example.com"})

    def test_process_single_redacts_default_keys_and_dialog_history(self):
        m = self._m(mask_urls=True)
        sample = {
            "text": "path /home/alice/a.txt",
            "query": "mail dev@example.com",
            "response": "url https://example.com/x",
            "dialog_history": [
                ("phone 13800138000", "token=secret"),
                ["keep", "/tmp/path.txt"],
                "bad-shape",
            ],
            "messages": [{"content": "trace_id=abc"}],
            "nested": {"arguments": "file /var/log/a.log"},
        }
        out = m.process_single(sample)
        self.assertIn("[PATH_REDACTED]", out["text"])
        self.assertIn("[EMAIL_REDACTED]", out["query"])
        self.assertIn("[URL_REDACTED]", out["response"])
        self.assertIn("[PHONE_REDACTED]", out["dialog_history"][0][0])
        self.assertIn("[REDACTED]", out["dialog_history"][0][1])
        self.assertIsInstance(out["dialog_history"][1], tuple)
        self.assertIn("[PATH_REDACTED]", out["dialog_history"][1][1])
        self.assertEqual(out["dialog_history"][2], "bad-shape")
        self.assertIn("[ID_REDACTED]", out["messages"][0]["content"])
        self.assertIn("[PATH_REDACTED]", out["nested"]["arguments"])

    def test_process_single_preserves_pair_container_type(self):
        m = self._m(redact_keys=["pair_list", "pair_tuple"], messages_key=None)
        out = m.process_single(
            {
                "pair_list": ["dev@example.com", "/home/alice/a.txt"],
                "pair_tuple": ("token=abc", 3),
            }
        )
        self.assertIsInstance(out["pair_list"], list)
        self.assertIn("[EMAIL_REDACTED]", out["pair_list"][0])
        self.assertIsInstance(out["pair_tuple"], tuple)
        self.assertIn("[REDACTED]", out["pair_tuple"][0])

    def test_secret_after_auth_scheme(self):
        m = self._m()
        self.assertEqual(
            m._redact_text("Authorization: Bearer sk-live-abc123def456"),
            "Authorization: Bearer [REDACTED]",
        )
        self.assertEqual(m._redact_text("authorization: Basic dXNlcjpwYXNz"), "authorization: Basic [REDACTED]")
        self.assertEqual(m._redact_text("password: basic"), "password: [REDACTED]")

    def test_secret_scheme_not_kept_for_other_keys_or_across_lines(self):
        m = self._m()
        self.assertEqual(m._redact_text("password=basic\nstatus=ok"), "password=[REDACTED]\nstatus=ok")
        self.assertEqual(m._redact_text("password=basic # comment"), "password=[REDACTED] # comment")
        self.assertEqual(m._redact_text("Authorization: Basic\nstatus=ok"), "Authorization: [REDACTED]\nstatus=ok")
        self.assertEqual(m._redact_text("auth=basic # comment"), "auth=[REDACTED] # comment")

    def test_secret_quoted_value_redacted_up_to_closing_quote(self):
        m = self._m()
        self.assertEqual(
            m._redact_text('password: "correct horse battery staple" ok'),
            'password: "[REDACTED]" ok',
        )
        self.assertEqual(m._redact_text("secret='a, b} c'"), "secret='[REDACTED]'")
        self.assertEqual(m._redact_text('password="it\'s \\"quoted\\""'), 'password="[REDACTED]"')
        self.assertEqual(m._redact_text('password: ""'), 'password: ""')

    def test_secret_with_quoted_key(self):
        m = self._m()
        self.assertEqual(
            m._redact_text('{"api_key": "sk-abc123", "model": "gpt-4"}'),
            '{"api_key": "[REDACTED]", "model": "gpt-4"}',
        )
        self.assertEqual(m._redact_text("{'password': 'hunter2'}"), "{'password': '[REDACTED]'}")
        self.assertEqual(
            m._redact_text('{"Authorization": "Bearer sk-live-abc123"}'),
            '{"Authorization": "[REDACTED]"}',
        )

    def test_secret_value_already_masked_as_jwt(self):
        m = self._m()
        jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxIn0.c2ln"
        self.assertEqual(m._redact_text(f"token={jwt}"), "token=[REDACTED]")
        self.assertEqual(m._redact_text(f"Authorization: Bearer {jwt}"), "Authorization: Bearer [REDACTED]")

    def test_id_keeps_separator_and_quotes(self):
        m = self._m()
        self.assertEqual(m._redact_text("user_id: 42"), "user_id: [ID_REDACTED]")
        self.assertEqual(m._redact_text("request-id = r-9"), "request-id = [ID_REDACTED]")
        self.assertEqual(m._redact_text("trace_id:'t1'"), "trace_id:'[ID_REDACTED]'")
        self.assertEqual(m._redact_text('user_id: ""'), 'user_id: ""')

    def test_id_with_quoted_key_and_value(self):
        m = self._m()
        self.assertEqual(
            m._redact_text('{"user_id": "u-123", "name": "x"}'),
            '{"user_id": "[ID_REDACTED]", "name": "x"}',
        )
        self.assertEqual(m._redact_text("{'session_id': 'abc:def'}"), "{'session_id': '[ID_REDACTED]'}")

    def test_kv_key_after_underscore_or_cjk(self):
        m = self._m()
        self.assertEqual(m._redact_text("db_password=hunter2"), "db_password=[REDACTED]")
        self.assertEqual(m._redact_text("GITHUB_TOKEN=ghp_abc123"), "GITHUB_TOKEN=[REDACTED]")
        self.assertEqual(m._redact_text('{"client_secret": "s3cr3t"}'), '{"client_secret": "[REDACTED]"}')
        self.assertEqual(m._redact_text("我的password=hunter2"), "我的password=[REDACTED]")
        self.assertEqual(m._redact_text("parent_user_id: 42"), "parent_user_id: [ID_REDACTED]")
        self.assertEqual(m._redact_text('{"parent_user_id": "u-123"}'), '{"parent_user_id": "[ID_REDACTED]"}')
        self.assertEqual(m._redact_text("用户user_id: 42"), "用户user_id: [ID_REDACTED]")
        # still not matched after an ASCII letter or digit
        self.assertEqual(m._redact_text("mypassword=x"), "mypassword=x")
        self.assertEqual(m._redact_text('{"myuser_id": "u1"}'), '{"myuser_id": "u1"}')

    def test_ambiguous_secret_keys_after_underscore(self):
        m = self._m()
        for text in [
            "tokenizer.pad_token = tokenizer.eos_token",
            '{"eos_token": "</s>", "pad_token": "<pad>"}',
            "is_secret=False",
            "use_auth=True",
            "max_token=512",
        ]:
            self.assertEqual(m._redact_text(text), text)
        self.assertEqual(m._redact_text("HF_TOKEN=hf_abc123"), "HF_TOKEN=[REDACTED]")
        self.assertEqual(m._redact_text('{"access_token": "abc"}'), '{"access_token": "[REDACTED]"}')
        self.assertEqual(m._redact_text("refresh_token: abc"), "refresh_token: [REDACTED]")
        self.assertEqual(m._redact_text("我的token=abc"), "我的token=[REDACTED]")

    def test_kv_with_fullwidth_colon(self):
        m = self._m()
        self.assertEqual(m._redact_text("password：hunter2"), "password：[REDACTED]")
        self.assertEqual(m._redact_text("api_key： sk-abc123"), "api_key： [REDACTED]")
        self.assertEqual(m._redact_text("user_id：12345"), "user_id：[ID_REDACTED]")

    def test_kv_value_does_not_run_onto_the_next_line(self):
        m = self._m()
        self.assertEqual(m._redact_text("password=\nstatus=ok"), "password=\nstatus=ok")
        self.assertEqual(m._redact_text("token:\nnext line text"), "token:\nnext line text")
        self.assertEqual(m._redact_text("user_id=\nstatus=ok"), "user_id=\nstatus=ok")
        self.assertEqual(m._redact_text("password=\r\nstatus=ok"), "password=\r\nstatus=ok")

    def test_kv_with_unicode_whitespace_after_the_separator(self):
        m = self._m()
        self.assertEqual(m._redact_text("password:\u3000hunter2"), "password:\u3000[REDACTED]")
        self.assertEqual(m._redact_text("user_id:\u00a0u-42"), "user_id:\u00a0[ID_REDACTED]")
        self.assertEqual(m._redact_text("password:\n\u3000hunter2"), "password:\n\u3000[REDACTED]")

    def test_kv_value_on_an_indented_next_line(self):
        m = self._m()
        self.assertEqual(m._redact_text("password:\n  hunter2"), "password:\n  [REDACTED]")
        self.assertEqual(
            m._redact_text('{\n  "password":\n    "s3cret"\n}'),
            '{\n  "password":\n    "[REDACTED]"\n}',
        )
        self.assertEqual(m._redact_text("user_id:\n  u-42"), "user_id:\n  [ID_REDACTED]")

    def test_json_text_with_duplicate_keys_is_still_redacted(self):
        # Duplicate keys are kept as ordered pairs: decoded keys and values are
        # redacted, so an escape cannot hide a token or break the JSON. The raw
        # output and the decoded pairs are both checked, since decoding into a
        # dict would hide a dropped entry.
        cases = {
            r'{"x":"dev\u0040example.com","x":"safe"}': (
                '{"x": "[EMAIL_REDACTED]", "x": "safe"}',
                [("x", "[EMAIL_REDACTED]"), ("x", "safe")],
            ),
            r'{"x":"\nbob@x.com","x":"safe"}': (
                r'{"x":"\n[EMAIL_REDACTED]","x":"safe"}',
                [("x", "\n[EMAIL_REDACTED]"), ("x", "safe")],
            ),
            '[{"a":1,"a":"dev@example.com"},{"b":{"c":"\\nbob@x.com","c":2}}]': (
                '[{"a":1,"a":"[EMAIL_REDACTED]"},{"b":{"c":"\\n[EMAIL_REDACTED]","c":2}}]',
                [[("a", 1), ("a", "[EMAIL_REDACTED]")], [("b", [("c", "\n[EMAIL_REDACTED]"), ("c", 2)])]],
            ),
            '{"dev@example.com":1,"dev@example.com":2}': (
                '{"[EMAIL_REDACTED]":1,"[EMAIL_REDACTED]":2}',
                [("[EMAIL_REDACTED]", 1), ("[EMAIL_REDACTED]", 2)],
            ),
            '{"password":"hunter2","password":"safe"}': (
                '{"password":"[REDACTED]","password":"[REDACTED]"}',
                [("password", "[REDACTED]"), ("password", "[REDACTED]")],
            ),
            '{\n  "x": "dev@example.com",\n  "x": "safe"\n}': (
                '{\n  "x": "[EMAIL_REDACTED]",\n  "x": "safe"\n}',
                [("x", "[EMAIL_REDACTED]"), ("x", "safe")],
            ),
        }
        for content, (expected, pairs) in cases.items():
            out = self._m().process_single({"messages": [{"role": "tool", "content": content}]})
            redacted = out["messages"][0]["content"]
            self.assertEqual(redacted, expected)
            self.assertEqual(json.loads(redacted, object_pairs_hook=lambda p: p), pairs)
        # nothing to redact: the original text, escapes included, is kept
        content = r'{"x":"A","x":"safe"}'
        out = self._m().process_single({"messages": [{"role": "tool", "content": content}]})
        self.assertEqual(out["messages"][0]["content"], content)

    def test_bank_card_numbers(self):
        m = self._m()
        cases = {
            "我的卡号是6222021234567890128，请退款": f"我的卡号是{PLACEHOLDER_BANK_CARD}，请退款",
            "card: 4111 1111 1111 1111": f"card: {PLACEHOLDER_BANK_CARD}",
            "card_no=5500-0000-0000-0004": f"card_no={PLACEHOLDER_BANK_CARD}",
            "amex 3782 822463 10005 on file": f"amex {PLACEHOLDER_BANK_CARD} on file",
            "银行卡 6217 0000 0000 0000 004": f"银行卡 {PLACEHOLDER_BANK_CARD}",
        }
        for raw, expected in cases.items():
            self.assertEqual(m._redact_text(raw), expected)

    def test_bank_card_keeps_other_numbers(self):
        m = self._m()
        for raw in (
            "order 20261206123456789 shipped",  # no card prefix
            "card: 4111 1111 1111 1112",  # fails Luhn
            "4111 1111-1111 1111",  # mixed separators
            "sha deadbeef4111111111111111cafe",  # inside a longer token
        ):
            self.assertEqual(m._redact_text(raw), raw)
        # an 18-digit ID number that would also pass as a card keeps its own placeholder
        self.assertEqual(m._redact_text("身份证号620102199003071232"), "身份证号[ID_CARD_REDACTED]")
        self.assertEqual(
            self._m(mask_bank_cards=False)._redact_text("card: 4111 1111 1111 1111"),
            "card: 4111 1111 1111 1111",
        )

    def test_bank_card_custom_replacement(self):
        m = self._m(bank_card_replacement="<CARD>")
        self.assertEqual(m._redact_text("pay with 4111111111111111"), "pay with <CARD>")


if __name__ == "__main__":
    unittest.main()
