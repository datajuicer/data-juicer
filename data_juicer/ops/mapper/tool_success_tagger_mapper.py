# Copyright 2025 The Data-Juicer Authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Tag tool call success/failure from messages (role=tool content).
# Configurable success/error patterns for multi-agent and multi-language.

import json
import re
from typing import Any, List, Optional

from data_juicer.ops.base_op import OPERATORS, TAGGING_OPS, Mapper
from data_juicer.utils.constant import Fields, MetaKeys

OP_NAME = "tool_success_tagger_mapper"

# Default: success = Wrote/Success/OK; error = Error/Exception/failed
DEFAULT_SUCCESS_PATTERNS = [
    r"(?i)wrote\s+\d+\s*bytes",
    r"(?i)^(?:success|ok)(?:\s|$)",
    r"(?i)\bsuccessfully\b",
    r"(?i)^ok$",
]
DEFAULT_ERROR_PATTERNS = [
    r"(?i)\berror\s*:",
    r"(?i)\bexception\b",
    r"(?i)\bfailed\b",
    r"(?i)\bfailure\b",
    r"(?i)not\s+found",
    r"(?i)permission\s+denied",
    # Chinese agent/tool logs (avoid bare「失败」— matches「未失败」等)
    r"(?:执行|操作|请求|调用|接口)失败",
    r"(?:发生|出现)错误",
    r"错误码",
    r"无法访问",
    r"权限不足",
    r"无权限",
    r"找不到(?:文件|路径)?",
]


def _content_to_str(content: Any) -> str:
    """Normalize tool message content to string.

    Some runtimes return JSON objects or multimodal lists; regex classifiers
    need a stable string form.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, dict):
        try:
            return json.dumps(content, ensure_ascii=False)[:10000]
        except (TypeError, ValueError):
            return str(content).strip()
    if isinstance(content, list):
        if not content:
            return ""
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                t = block.get("text")
                if isinstance(t, str):
                    parts.append(t.strip())
                elif isinstance(t, dict):
                    parts.append(_content_to_str(t))
                else:
                    parts.append(_content_to_str(t))
            elif isinstance(block, str):
                parts.append(block.strip())
            elif isinstance(block, dict):
                parts.append(_content_to_str(block))
        return "\n".join(parts).strip()
    return str(content).strip()


def _drop_empty_fields(value: Any) -> Any:
    """Remove object fields that are null, false, zero or empty, at any depth."""
    if isinstance(value, dict):
        fields = {key: _drop_empty_fields(item) for key, item in value.items()}
        return {key: item for key, item in fields.items() if item}
    if isinstance(value, list):
        return [_drop_empty_fields(item) for item in value]
    return value


def _reports_failure(result: dict) -> bool:
    """Check the top-level status fields of a JSON tool result."""
    if result.get("success") is False or result.get("ok") is False:
        return True
    error = result.get("error")
    if isinstance(error, str):
        return error.strip().lower() not in ("", "none", "null")
    # A number may be a measurement, such as an estimation error.
    return error is True or (isinstance(error, (dict, list)) and bool(_drop_empty_fields(error)))


def _classify_json_content(raw: Any, content: str, error_patterns: List[re.Pattern]) -> Optional[str]:
    """Return 'success' or 'error' for a JSON tool result, or None for other content."""
    if not isinstance(raw, dict) and content[:1] not in ("{", "["):
        return None
    try:
        result = raw if isinstance(raw, dict) else json.loads(content)
        if isinstance(result, dict) and _reports_failure(result):
            return "error"
        if not any(pat.search(content) for pat in error_patterns):
            return "success"
        # Ignore matches on the name of a field such as "failed": 0 or "exception": null.
        text = json.dumps(_drop_empty_fields(result), ensure_ascii=False)
    except (TypeError, ValueError, RecursionError):
        return None
    return "error" if any(pat.search(text) for pat in error_patterns) else "success"


def _classify_tool_content(
    content: str,
    success_patterns: List[re.Pattern],
    error_patterns: List[re.Pattern],
) -> str:
    """Return 'success', 'error', or 'unknown'."""
    if not content:
        return "unknown"
    for pat in error_patterns:
        if pat.search(content):
            return "error"
    for pat in success_patterns:
        if pat.search(content):
            return "success"
    # Non-empty content without error often means success (e.g. tool returned data)
    return "success"


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
class ToolSuccessTaggerMapper(Mapper):
    """Set meta tool_success_count, tool_fail_count, tool_success_ratio.

    Scans messages for role=tool; configurable success/error patterns.
    """

    def __init__(
        self,
        messages_key: str = "messages",
        tool_role_names: Optional[List[str]] = None,
        success_patterns: Optional[List[str]] = None,
        error_patterns: Optional[List[str]] = None,
        store_per_tool_results: bool = True,
        tool_error_flag_key: Optional[str] = None,
        **kwargs,
    ):
        """
        :param error_patterns: Regular expressions that mark a tool result as failed.
            The default patterns ignore null, false, zero and empty fields of JSON results. By default, a JSON object
            also fails if its top-level "success" or "ok" is false or its "error" field describes an error.
            Custom patterns replace these rules and match the unmodified text.
        :param tool_error_flag_key: Optional top-level field on each tool message.
            A boolean value takes precedence over text patterns: True marks failure and False marks success.
            With the default of None, or if the field is missing or non-boolean, use the text patterns.
        """
        super().__init__(**kwargs)
        self.messages_key = messages_key
        self.tool_role_names = tool_role_names or ["tool", "tool_use"]
        self.store_per_tool_results = store_per_tool_results
        self.tool_error_flag_key = tool_error_flag_key
        self._success_pats = [re.compile(p) for p in (success_patterns or DEFAULT_SUCCESS_PATTERNS)]
        self._use_json_status = not error_patterns
        self._error_pats = [re.compile(p) for p in (error_patterns or DEFAULT_ERROR_PATTERNS)]

    def process_single(self, sample):
        messages = sample.get(self.messages_key) or []
        if not isinstance(messages, list):
            messages = []

        results = []
        success_count = 0
        fail_count = 0
        unknown_count = 0

        for m in messages:
            role = (m.get("role") or "").lower()
            if role not in self.tool_role_names:
                continue
            flag = m.get(self.tool_error_flag_key) if self.tool_error_flag_key else None
            has_flag = isinstance(flag, bool)
            content = _content_to_str(m.get("content")) if self.store_per_tool_results or not has_flag else ""
            if has_flag:
                label = "error" if flag else "success"
            else:
                label = None
                if self._use_json_status:
                    label = _classify_json_content(m.get("content"), content, self._error_pats)
                if label is None:
                    label = _classify_tool_content(content, self._success_pats, self._error_pats)
            if self.store_per_tool_results:
                results.append({"content_preview": content[:200], "result": label})
            if label == "success":
                success_count += 1
            elif label == "error":
                fail_count += 1
            else:
                unknown_count += 1

        total = success_count + fail_count
        ratio = (success_count / total) if total else None

        if Fields.meta not in sample:
            sample[Fields.meta] = {}
        meta = sample[Fields.meta]
        meta[MetaKeys.tool_success_count] = success_count
        meta[MetaKeys.tool_fail_count] = fail_count
        meta[MetaKeys.tool_unknown_count] = unknown_count
        meta[MetaKeys.tool_success_ratio] = ratio
        if self.store_per_tool_results:
            meta[MetaKeys.tool_results] = results
        return sample
