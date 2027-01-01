# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

from data_juicer.ops.mapper.pii_llm_suspect_mapper import (
    DEFAULT_REDACTION_PLACEHOLDER,
    PiiLlmSuspectMapper,
    _extract_json_object,
    _heuristic_trigger,
    _name_like_rule_trigger,
    _normalize_spacy_ner_model_names,
    _resolve_spacy_auto_download_flag,
    ensure_spacy_pipeline_installed,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TestPiiLlmSuspectHelpers(DataJuicerTestCaseBase):
    def test_heuristic_long_digits(self):
        self.assertTrue(_heuristic_trigger("call me 13812345678"))

    def test_heuristic_email_at(self):
        self.assertTrue(_heuristic_trigger("not redacted a@b.co"))

    def test_heuristic_secret_keyword(self):
        self.assertTrue(_heuristic_trigger("api_key: something"))

    def test_heuristic_negative(self):
        self.assertFalse(_heuristic_trigger("hello world only"))

    def test_heuristic_cues_next_to_cjk(self):
        for text in ("我的password是hunter2", "请帮我登录公司内网的管理后台", "先连上vpn再访问"):
            self.assertTrue(_heuristic_trigger(text), text)
        for text in ("the tokenizer config", "openvpn client setup", "这些国内网站访问很快"):
            self.assertFalse(_heuristic_trigger(text), text)

    def test_name_rule_zh_intro(self):
        self.assertTrue(_name_like_rule_trigger("我叫张三想咨询流程"))

    def test_name_rule_zh_suffix(self):
        self.assertTrue(_name_like_rule_trigger("经办人李四"))

    def test_name_rule_en_title(self):
        self.assertTrue(_name_like_rule_trigger("Seen with Dr. Watson yesterday."))

    def test_name_rule_negative_plain(self):
        self.assertFalse(_name_like_rule_trigger("hello world only generic text"))

    def test_name_rule_en_title_next_to_cjk(self):
        self.assertTrue(_name_like_rule_trigger("请联系Dr. Wang处理"))

    def test_normalize_spacy_models_list_and_legacy(self):
        self.assertEqual(
            _normalize_spacy_ner_model_names("en_core_web_sm", ["zh_core_web_sm"]),
            ["zh_core_web_sm", "en_core_web_sm"],
        )

    def test_normalize_spacy_models_dedup(self):
        self.assertEqual(
            _normalize_spacy_ner_model_names(
                "zh_core_web_sm",
                ["zh_core_web_sm", "en_core_web_sm"],
            ),
            ["zh_core_web_sm", "en_core_web_sm"],
        )

    def test_resolve_spacy_auto_download_env_off(self):
        with patch.dict(os.environ, {"PII_SPACY_AUTO_DOWNLOAD": "0"}):
            self.assertFalse(_resolve_spacy_auto_download_flag(True))

    def test_resolve_spacy_auto_download_env_on(self):
        with patch.dict(os.environ, {"PII_SPACY_AUTO_DOWNLOAD": "1"}):
            self.assertTrue(_resolve_spacy_auto_download_flag(False))

    @patch(
        "spacy.util.is_package",
        return_value=False,
    )
    @patch("spacy.cli.download")
    def test_ensure_spacy_calls_download(self, mock_download, _mock_pkg):
        ensure_spacy_pipeline_installed("en_core_web_sm", auto_download=True)
        mock_download.assert_called_once_with("en_core_web_sm")

    @patch("spacy.util.is_package", return_value=True)
    @patch("spacy.cli.download")
    def test_ensure_spacy_skips_when_installed(self, mock_download, _mock_pkg):
        ensure_spacy_pipeline_installed("en_core_web_sm", auto_download=True)
        mock_download.assert_not_called()

    def test_extract_json_object(self):
        raw = 'prefix {"suspected": [], "likely_clean": true} suffix'
        obj = _extract_json_object(raw)
        self.assertIsNotNone(obj)
        self.assertEqual(obj["suspected"], [])
        self.assertTrue(obj["likely_clean"])

    def test_extract_json_fenced(self):
        raw = '```json\n{"a": 1}\n```'
        obj = _extract_json_object(raw)
        self.assertEqual(obj, {"a": 1})


class TestPiiLlmSuspectMapper(DataJuicerTestCaseBase):
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_heuristic_gate_skips(self, mock_get, mock_prepare):
        mock_prepare.return_value = lambda device="cpu": None

        m = PiiLlmSuspectMapper(api_model="qwen-turbo", gate_mode="heuristic")
        sample = {Fields.meta: {}, "text": "short"}
        out = m.process_single(sample)
        self.assertFalse(mock_get.called)
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertTrue(meta.get("skipped"))
        self.assertEqual(meta.get("reason"), "heuristic_gate")

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_heuristic_name_rules_opens_gate(self, mock_get, mock_prepare):
        """Person-only prose should call LLM when heuristic_name_rules is on (default)."""

        def fake_client(messages, **kwargs):
            return '{"suspected": [], "likely_clean": true}'

        mock_prepare.return_value = lambda device="cpu": None
        mock_get.return_value = fake_client

        m = PiiLlmSuspectMapper(
            api_model="qwen-turbo",
            gate_mode="heuristic",
            heuristic_name_rules=True,
        )
        sample = {
            Fields.meta: {},
            "query": "我叫王五彩想询问订单状态，没有任何数字电话",
        }
        out = m.process_single(sample)
        self.assertTrue(mock_get.called)
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertFalse(meta.get("skipped"))

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_heuristic_name_rules_disabled_skips(self, mock_get, mock_prepare):
        mock_prepare.return_value = lambda device="cpu": None

        m = PiiLlmSuspectMapper(
            api_model="qwen-turbo",
            gate_mode="heuristic",
            heuristic_name_rules=False,
        )
        sample = {
            Fields.meta: {},
            "query": "我叫王五彩想询问订单状态，没有任何数字电话",
        }
        out = m.process_single(sample)
        self.assertFalse(mock_get.called)
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertTrue(meta.get("skipped"))
        self.assertEqual(meta.get("reason"), "heuristic_gate")

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_heuristic_gate_opens_on_secret_next_to_cjk(self, mock_get, mock_prepare):
        def fake_client(messages, **kwargs):
            return '{"suspected": [], "likely_clean": true}'

        mock_prepare.return_value = lambda device="cpu": None
        mock_get.return_value = fake_client

        m = PiiLlmSuspectMapper(
            api_model="qwen-turbo",
            gate_mode="heuristic",
            heuristic_name_rules=False,
        )
        sample = {Fields.meta: {}, "query": "数据库password为Abc12345"}
        out = m.process_single(sample)
        self.assertTrue(mock_get.called)
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertFalse(meta.get("skipped"))

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_spacy_ner_models_zh_then_en(self, mock_get, mock_prepare):
        """Both pipelines run order; English model can open gate after Chinese miss."""

        class Ent:
            label_ = "PERSON"

        class DocHit:
            ents = [Ent()]

        class DocMiss:
            ents = []

        def make_nlp(hit: bool):
            class Nlp:
                def __call__(self, text):
                    return DocHit() if hit else DocMiss()

            return Nlp()

        loads = {
            "zh_core_web_sm": make_nlp(False),
            "en_core_web_sm": make_nlp(True),
        }

        def fake_load(name):
            return loads[name]

        fake_spacy = MagicMock()
        fake_spacy.load.side_effect = fake_load
        with patch.dict(sys.modules, {"spacy": fake_spacy}):

            def fake_client(messages, **kwargs):
                return '{"suspected": [], "likely_clean": true}'

            mock_prepare.return_value = lambda device="cpu": None
            mock_get.return_value = fake_client

            m = PiiLlmSuspectMapper(
                api_model="qwen-turbo",
                gate_mode="heuristic",
                heuristic_name_rules=False,
                spacy_ner_models=["zh_core_web_sm", "en_core_web_sm"],
            )
            sample = {
                Fields.meta: {},
                "query": "John Smith only no zh cue no digits at all xxxx",
            }
            out = m.process_single(sample)
            self.assertTrue(mock_get.called)
            meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
            self.assertFalse(meta.get("skipped"))
            self.assertEqual(fake_spacy.load.call_count, 2)

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_llm_writes_meta(self, mock_get, mock_prepare):
        def fake_client(messages, **kwargs):
            return (
                '{"suspected":[{"field":"query","category":"phone",'
                '"evidence":"138****"}], "likely_clean": false}'
            )

        mock_prepare.return_value = lambda device="cpu": fake_client
        mock_get.return_value = fake_client

        m = PiiLlmSuspectMapper(api_model="qwen-turbo", gate_mode="always")
        sample = {
            Fields.meta: {},
            "query": "phone 13812345678 here",
        }
        out = m.process_single(sample)
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertEqual(len(meta.get("suspected", [])), 1)
        self.assertEqual(meta["suspected"][0]["field"], "query")
        self.assertFalse(meta.get("likely_clean", True))

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_no_overwrite(self, mock_get, mock_prepare):
        mock_prepare.return_value = lambda device="cpu": None
        existing = {"suspected": [], "likely_clean": True}
        m = PiiLlmSuspectMapper(api_model="qwen-turbo", overwrite=False)
        sample = {
            Fields.meta: {MetaKeys.pii_llm_suspect: existing},
            "query": "13812345678",
        }
        out = m.process_single(sample)
        self.assertIs(out[Fields.meta][MetaKeys.pii_llm_suspect], existing)
        self.assertFalse(mock_get.called)

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_redaction_evidence_substrings(self, mock_get, mock_prepare):
        def fake_client(messages, **kwargs):
            return (
                '{"suspected":[{"field":"query","category":"phone",'
                '"evidence":"13812345678"}], "likely_clean": false}'
            )

        mock_prepare.return_value = lambda device="cpu": fake_client
        mock_get.return_value = fake_client

        m = PiiLlmSuspectMapper(
            api_model="qwen-turbo",
            gate_mode="always",
            redaction_mode="evidence",
        )
        sample = {
            Fields.meta: {},
            "query": "phone 13812345678 here",
        }
        out = m.process_single(sample)
        self.assertIn(DEFAULT_REDACTION_PLACEHOLDER, out["query"])
        self.assertNotIn("13812345678", out["query"])
        meta = out[Fields.meta][MetaKeys.pii_llm_suspect]
        self.assertEqual(meta.get("redaction_mode"), "evidence")
        self.assertTrue(meta.get("redaction_applied"))

    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model")
    @patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model")
    def test_redaction_whole_field(self, mock_get, mock_prepare):
        def fake_client(messages, **kwargs):
            return (
                '{"suspected":[{"field":"query","category":"risk",'
                '"evidence":""}], "likely_clean": false}'
            )

        mock_prepare.return_value = lambda device="cpu": fake_client
        mock_get.return_value = fake_client

        m = PiiLlmSuspectMapper(
            api_model="qwen-turbo",
            gate_mode="always",
            redaction_mode="whole_field",
        )
        sample = {
            Fields.meta: {},
            "query": "sensitive entire field",
        }
        out = m.process_single(sample)
        self.assertEqual(out["query"], DEFAULT_REDACTION_PLACEHOLDER)

    def _redact(self, sample, suspected, prefix="", **kwargs):
        """Run the mapper in a redaction mode with a fixed LLM reply."""
        reply = prefix + json.dumps({"suspected": suspected, "likely_clean": False})
        with patch("data_juicer.ops.mapper.pii_llm_suspect_mapper.prepare_model"), patch(
            "data_juicer.ops.mapper.pii_llm_suspect_mapper.get_model",
            return_value=lambda messages, **kw: reply,
        ):
            m = PiiLlmSuspectMapper(gate_mode="always", **kwargs)
            return m.process_single({Fields.meta: {}, **sample})

    def _dialog_sample(self, name):
        """One exchange as agent_dialog_normalize_mapper leaves it: every field repeats the name."""
        args = {"customer": name}
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": f"I am {name}"},
                        {"type": "image_url", "image_url": {"url": f"images/{name}.png"}},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "thinking", "thinking": f"{name} wants the order"}],
                    "tool_calls": [{"id": "c1", "function": {"name": "find", "arguments": json.dumps(args)}}],
                    "tool_use": [{"id": "c2", "name": "find", "input": args}],
                },
                {"role": "tool", "content": [{"type": "tool_result", "content": [{"text": json.dumps(args)}]}]},
                {"role": "assistant", "content": f"Shipped, {name}"},
            ],
            "response_choices": [{"message": {"role": "assistant", "content": f"Shipped, {name}"}}],
            "text": f"User: I am {name}\n\nAssistant: Shipped, {name}",
            "dialog_history": [(f"I am {name}", f"Shipped, {name}")],
            "query": f"I am {name}",
            "response": f"Shipped, {name}",
        }

    def test_redaction_evidence_covers_every_copy(self):
        ph = DEFAULT_REDACTION_PLACEHOLDER
        for name in ("Alice Johnson", "王小明"):
            # the LLM names one field only
            suspected = [{"field": "text", "category": "name", "evidence": name}]
            out = self._redact(self._dialog_sample(name), suspected, redaction_mode="evidence")
            meta = out.pop(Fields.meta)[MetaKeys.pii_llm_suspect]
            expected = self._dialog_sample(ph)
            # media paths are not text
            expected["messages"][0]["content"][1]["image_url"]["url"] = f"images/{name}.png"
            self.assertEqual(out, expected)
            self.assertEqual(meta["suspected"], suspected)

    def test_redaction_whole_field_covers_copies(self):
        name = "Alice Johnson"
        suspected = [{"field": "query", "category": "name", "evidence": name}]
        out = self._redact(self._dialog_sample(name), suspected, redaction_mode="whole_field")
        ph = DEFAULT_REDACTION_PLACEHOLDER
        self.assertEqual(out["query"], ph)
        self.assertEqual(out["response"], f"Shipped, {ph}")
        self.assertEqual(out["dialog_history"], [(f"I am {ph}", f"Shipped, {ph}")])

    def test_redaction_extra_redact_keys(self):
        sample = {"query": "I am Alice Johnson", "summary": "Alice Johnson called", "note": "Alice Johnson"}
        suspected = [{"field": "query", "category": "name", "evidence": "Alice Johnson"}]
        out = self._redact(sample, suspected, redaction_mode="evidence", extra_redact_keys=["summary"])
        self.assertEqual(out["summary"], f"{DEFAULT_REDACTION_PLACEHOLDER} called")
        self.assertEqual(out["note"], "Alice Johnson")

    def test_redaction_uses_full_evidence(self):
        token = "tk-" + "a1B2" * 40
        suspected = [{"field": "query", "category": "secret", "evidence": token}]
        out = self._redact({"query": f"use {token} now"}, suspected, redaction_mode="evidence")
        self.assertEqual(out["query"], f"use {DEFAULT_REDACTION_PLACEHOLDER} now")

    def test_redaction_when_reply_has_extra_braces(self):
        suspected = [{"field": "query", "category": "name", "evidence": "Zhang San"}]
        for prefix in ("The text contains {name}.\n", '<think>Maybe {"suspected": []}?</think>\n'):
            with self.subTest(prefix=prefix):
                out = self._redact({"query": "Contact Zhang San"}, suspected, prefix=prefix, redaction_mode="evidence")
                self.assertEqual(out["query"], f"Contact {DEFAULT_REDACTION_PLACEHOLDER}")

    def test_redaction_ignores_missing_evidence(self):
        suspected = [{"field": "query", "category": "name", "evidence": None}, "not a finding"]
        out = self._redact({"query": "None of this"}, suspected, redaction_mode="evidence")
        self.assertEqual(out["query"], "None of this")


if __name__ == "__main__":
    unittest.main()
