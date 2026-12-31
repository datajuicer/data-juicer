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
| `error_patterns` | typing.Optional[typing.List[str]] | `None` |  |
| `store_per_tool_results` | <class 'bool'> | `True` |  |
| `tool_error_flag_key` | typing.Optional[str] | `None` | Top-level boolean error field on a tool message. 消息顶层表示本次调用是否失败的布尔字段。 |
| `kwargs` |  | `` |  |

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
