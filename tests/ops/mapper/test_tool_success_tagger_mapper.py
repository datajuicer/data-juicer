import unittest
from unittest.mock import patch

from data_juicer.ops.mapper.tool_success_tagger_mapper import (
    ToolSuccessTaggerMapper,
    _classify_tool_content,
    _content_to_str,
)
from data_juicer.utils.constant import Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ToolSuccessTaggerMapperTest(DataJuicerTestCaseBase):

    def test_explicit_error_flag_scores_runtime_outcome(self):
        text = "denied from the desk: owner denied the echo."
        message = {
            "role": "toolResult",
            "content": [{"type": "text", "text": text}],
            "isError": True,
        }
        op = ToolSuccessTaggerMapper(tool_role_names=["toolresult"], tool_error_flag_key="isError")
        meta = op.process_single({"messages": [message]})[Fields.meta]

        self.assertEqual(meta[MetaKeys.tool_fail_count], 1)
        self.assertEqual(meta[MetaKeys.tool_success_count], 0)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 0)
        self.assertEqual(meta[MetaKeys.tool_success_ratio], 0.0)
        self.assertEqual(meta[MetaKeys.tool_results], [{"content_preview": text, "result": "error"}])

    def test_error_flag_takes_precedence_over_message_text(self):
        op = ToolSuccessTaggerMapper(tool_error_flag_key="isError")
        messages = [
            {"role": "tool", "content": "owner denied the echo", "isError": True},
            {"role": "tool", "content": "Error: historical entry", "isError": False},
        ]
        meta = op.process_single({"messages": messages})[Fields.meta]

        self.assertEqual([r["result"] for r in meta[MetaKeys.tool_results]], ["error", "success"])
        self.assertEqual(meta[MetaKeys.tool_success_count], 1)
        self.assertEqual(meta[MetaKeys.tool_fail_count], 1)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 0)
        self.assertEqual(meta[MetaKeys.tool_success_ratio], 0.5)

    def test_missing_or_non_boolean_flag_uses_custom_text_patterns(self):
        op = ToolSuccessTaggerMapper(tool_error_flag_key="isError", error_patterns=["^blocked$"])
        for fields in ({}, {"isError": None}, {"isError": "false"}, {"isError": 0}, {"isError": 1}):
            with self.subTest(fields=fields):
                messages = [{"role": "tool", "content": text, **fields} for text in ("blocked", "OK", "")]
                meta = op.process_single({"messages": messages})[Fields.meta]

                self.assertEqual([r["result"] for r in meta[MetaKeys.tool_results]], ["error", "success", "unknown"])
                self.assertEqual(meta[MetaKeys.tool_success_count], 1)
                self.assertEqual(meta[MetaKeys.tool_fail_count], 1)
                self.assertEqual(meta[MetaKeys.tool_unknown_count], 1)
                self.assertEqual(meta[MetaKeys.tool_success_ratio], 0.5)

    def test_flag_inside_content_is_treated_as_tool_output(self):
        op = ToolSuccessTaggerMapper(tool_error_flag_key="isError")
        messages = [
            {"role": "tool", "content": {"isError": True}},
            {"role": "tool", "content": '{"isError": true}'},
        ]
        meta = op.process_single({"messages": messages})[Fields.meta]

        self.assertEqual([r["result"] for r in meta[MetaKeys.tool_results]], ["success", "success"])
        self.assertEqual(meta[MetaKeys.tool_success_count], 2)

    def test_top_level_flag_is_ignored_by_default(self):
        message = {"role": "tool", "content": "OK", "isError": True}
        meta = ToolSuccessTaggerMapper().process_single({"messages": [message]})[Fields.meta]

        self.assertEqual(meta[MetaKeys.tool_results][0]["result"], "success")
        self.assertEqual(meta[MetaKeys.tool_fail_count], 0)

    def test_custom_flag_key_marks_failures_even_with_empty_content(self):
        op = ToolSuccessTaggerMapper(tool_error_flag_key="execution_failed")
        messages = [
            {"role": "tool", "content": "", "execution_failed": True},
            {"role": "tool", "content": "OK", "execution_failed": True},
        ]
        meta = op.process_single({"messages": messages})[Fields.meta]

        self.assertEqual([r["result"] for r in meta[MetaKeys.tool_results]], ["error", "error"])
        self.assertEqual(meta[MetaKeys.tool_fail_count], 2)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 0)

    def test_content_to_str_normalizes_runtime_payload_shapes(self):
        self.assertEqual(_content_to_str(None), "")
        self.assertEqual(_content_to_str(" ok "), "ok")
        self.assertEqual(_content_to_str({"a": 1}), '{"a": 1}')
        self.assertEqual(
            _content_to_str(
                [
                    {"type": "text", "text": " first "},
                    {"type": "text", "text": {"nested": "value"}},
                    " second ",
                    {"other": "field"},
                ]
            ),
            'first\n{"nested": "value"}\nsecond\n{"other": "field"}',
        )

    def test_classify_tool_content_prefers_error_over_success(self):
        op = ToolSuccessTaggerMapper()

        self.assertEqual(_classify_tool_content("", op._success_pats, op._error_pats), "unknown")
        self.assertEqual(_classify_tool_content("OK", op._success_pats, op._error_pats), "success")
        self.assertEqual(_classify_tool_content("Wrote 12 bytes", op._success_pats, op._error_pats), "success")
        self.assertEqual(
            _classify_tool_content("successfully wrote file but Error: denied", op._success_pats, op._error_pats),
            "error",
        )
        self.assertEqual(_classify_tool_content("plain output rows", op._success_pats, op._error_pats), "success")

    def test_process_single_counts_success_error_unknown_and_stores_results(self):
        op = ToolSuccessTaggerMapper()
        sample = {
            "messages": [
                {"role": "user", "content": "run"},
                {"role": "tool", "content": "OK"},
                {"role": "tool", "content": {"error": "not found"}},
                {"role": "tool", "content": ""},
                {"role": "tool_use", "content": [{"type": "text", "text": "data rows"}]},
            ]
        }

        out = op.process_single(sample)
        meta = out[Fields.meta]

        self.assertEqual(meta[MetaKeys.tool_success_count], 2)
        self.assertEqual(meta[MetaKeys.tool_fail_count], 1)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 1)
        self.assertEqual(meta[MetaKeys.tool_success_ratio], 2 / 3)
        self.assertEqual([r["result"] for r in meta[MetaKeys.tool_results]], ["success", "error", "unknown", "success"])
        self.assertEqual(meta[MetaKeys.tool_results][1]["content_preview"], '{"error": "not found"}')

    def test_process_single_can_disable_per_tool_results_and_custom_roles(self):
        op = ToolSuccessTaggerMapper(
            tool_role_names=["function"],
            success_patterns=[r"^done$"],
            error_patterns=[r"^bad$"],
            store_per_tool_results=False,
        )
        sample = {
            Fields.meta: {"kept": True},
            "messages": [
                {"role": "tool", "content": "bad"},
                {"role": "function", "content": "done"},
                {"role": "function", "content": "bad"},
            ],
        }

        out = op.process_single(sample)
        meta = out[Fields.meta]

        self.assertTrue(meta["kept"])
        self.assertEqual(meta[MetaKeys.tool_success_count], 1)
        self.assertEqual(meta[MetaKeys.tool_fail_count], 1)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 0)
        self.assertEqual(meta[MetaKeys.tool_success_ratio], 0.5)
        self.assertNotIn(MetaKeys.tool_results, meta)

    def test_counts_only_reads_content_when_needed_for_classification(self):
        messages = [
            {"role": "tool", "isError": False, "content": {"log": "Error: handled"}},
            {"role": "tool", "isError": True, "content": [{"type": "text", "text": "ok"}]},
            {"role": "tool", "isError": "unknown", "content": "error: failed"},
        ]
        detailed = ToolSuccessTaggerMapper(tool_error_flag_key="isError")
        expected = detailed.process_single({"messages": messages})[Fields.meta]
        del expected[MetaKeys.tool_results]

        counts = ToolSuccessTaggerMapper(tool_error_flag_key="isError", store_per_tool_results=False)
        with patch(
            "data_juicer.ops.mapper.tool_success_tagger_mapper._content_to_str", wraps=_content_to_str
        ) as normalize:
            meta = counts.process_single({"messages": messages})[Fields.meta]

        self.assertEqual(meta, expected)
        normalize.assert_called_once_with("error: failed")

    def test_process_single_non_list_messages_yields_zero_counts(self):
        out = ToolSuccessTaggerMapper().process_single({"messages": "bad"})
        meta = out[Fields.meta]

        self.assertEqual(meta[MetaKeys.tool_success_count], 0)
        self.assertEqual(meta[MetaKeys.tool_fail_count], 0)
        self.assertEqual(meta[MetaKeys.tool_unknown_count], 0)
        self.assertIsNone(meta[MetaKeys.tool_success_ratio])
        self.assertEqual(meta[MetaKeys.tool_results], [])


if __name__ == "__main__":
    unittest.main()
