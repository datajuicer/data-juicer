# tool_success_tagger_mapper

Set meta tool_success_count, tool_fail_count, tool_success_ratio.

Scans messages for role=tool; configurable success/error patterns.

设置 meta 中的 tool_success_count、tool_fail_count、tool_success_ratio。

扫描 messages 中 role=tool 的内容；可配置成功/错误模式。

Type 算子类型: **mapper**

Tags 标签: cpu

## 🔧 Parameter Configuration 参数配置
| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|--------|------|--------|------|
| `messages_key` | <class 'str'> | `'messages'` |  |
| `tool_role_names` | typing.Optional[typing.List[str]] | `None` |  |
| `success_patterns` | typing.Optional[typing.List[str]] | `None` |  |
| `error_patterns` | typing.Optional[typing.List[str]] | `None` | Regular expressions that mark a tool result as failed. Custom patterns replace the default rules for JSON results. 判定工具结果失败的正则表达式。自定义规则会替代 JSON 结果的默认判定规则。 |
| `store_per_tool_results` | <class 'bool'> | `True` |  |
| `tool_error_flag_key` | typing.Optional[str] | `None` | Top-level boolean error field on a tool message. 消息顶层表示本次调用是否失败的布尔字段。 |
| `kwargs` |  | `` |  |

### JSON tool results JSON 工具结果

With the default error patterns, a JSON object counts as a failure if its top-level `success` or `ok` is `false`, or if its top-level `error` is `true`, a non-empty object or list, or text other than `none` or `null`. A numeric `error` is not a failure because it may be a measurement. The patterns are then applied without fields that are null, false, zero or empty, so `"failed": 0` and `"exception": null` do not count as failures. Setting `error_patterns` turns these rules off and matches the original text.

使用默认错误规则时，JSON 对象顶层的 `success` 或 `ok` 为 `false`，或顶层 `error` 为 `true`、非空对象或列表、`none` 和 `null` 以外的文本，均判为失败。数值型 `error` 可能是测量误差，不据此判为失败。随后匹配文本规则时会忽略值为 null、false、0 或空的字段，因此 `"failed": 0` 和 `"exception": null` 不会判为失败。设置 `error_patterns` 后不再使用这些规则，直接匹配原始文本。

| Result 结果 | Label 标签 |
|--------|------|
| `{"changed": true, "failed": false}` | success |
| `{"_shards": {"successful": 5, "failed": 0}}` | success |
| `{"_shards": {"successful": 3, "failed": 2}}` | error |
| `{"ok": false, "error": "channel_not_found"}` | error |

### Use a runtime error flag 使用运行时错误标志

A boolean in the configured field takes precedence over text patterns. `true` counts as failure and `false` as success, even if the tool returned a historical error message. With the default configuration, or if the field is missing or non-boolean, the mapper uses the configured text patterns.

指定字段的布尔值优先于文本规则。例如，工具成功查到一条历史错误记录时，消息顶层的 `isError: false` 表示本次调用成功。未配置字段名、字段缺失或值为非布尔类型时，算子使用原有文本规则。

For Pi messages with `role: toolResult` and a top-level `isError` field:

```yaml
process:
  - tool_success_tagger_mapper:
      tool_role_names: ["toolresult"]
      tool_error_flag_key: isError
```

## 🔗 related links 相关链接
- [source code 源代码](../../../data_juicer/ops/mapper/tool_success_tagger_mapper.py)
- [unit test 单元测试](../../../tests/ops/mapper/test_tool_success_tagger_mapper.py)
- [Return operator list 返回算子列表](../../Operators.md)
