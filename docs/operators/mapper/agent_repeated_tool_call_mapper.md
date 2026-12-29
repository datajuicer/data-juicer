# agent_repeated_tool_call_mapper

Locate repeated tool requests within individual agent turns.

按工具名称和规范化 JSON 参数定位同一轮中的重复请求。

## Usage

Group calls by tool name and JSON object arguments within each turn from agent_trace_to_trajectory_mapper. Object key order and whitespace are ignored. Arrays retain their order. Missing names and malformed or non-object arguments are skipped. A repeated request may be intentional. Each record points to the first and repeated call without copying the payload.

Example input row

```json
{"messages":[{"tool_calls":[{"function":{"name":"read","arguments":"{}"}},{"function":{"name":"read","arguments":"{}"}}]}],"trajectory":{"turns":[{"tool_calls":[{"call_message_index":0,"call_index":0},{"call_message_index":0,"call_index":1}]}]}}
```

```yaml
process:
  - agent_repeated_tool_call_mapper:
      messages_field: "messages"
      trajectory_field: "trajectory"
      output_field: "repeated_tool_calls"
```

The second call refers back to call 0 in message 0. A new user turn starts a fresh group.

- [Source code](../../../data_juicer/ops/mapper/agent_repeated_tool_call_mapper.py)
- [Tests](../../../tests/ops/mapper/test_agent_repeated_tool_call_mapper.py)
- [Operator list](../../Operators.md)
