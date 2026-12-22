# agent_tool_latency_mapper

Measure tool call latency from paired agent trajectory events.

根据已配对的 Agent 轨迹事件计算工具调用延迟。

Run after agent_trace_to_trajectory_mapper. Parallel calls are measured independently using their matched result message. Each call retains the turn and source indices. Unpaired calls or missing/backwards timestamps have null latency; valid_count and missing_count distinguish measured and unmeasured calls.

## Example

Input JSONL row:

```json
{"messages": [{"timestamp_ms": 100}, {"timestamp_ms": 150}, {"timestamp_ms": 120}], "trajectory": {"turns": [{"tool_calls": [{"call_message_index": 0, "call_index": 0, "result_message_index": 1}, {"call_message_index": 0, "call_index": 1, "result_message_index": 2}, {"call_message_index": 0, "call_index": 2, "result_message_index": null}]}]}}
```

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - agent_tool_latency_mapper:
      messages_field: "messages"
      trajectory_field: "trajectory"
      timestamp_key: "timestamp_ms"
      output_field: "tool_latency"
```

- [Source code](../../../data_juicer/ops/mapper/agent_tool_latency_mapper.py)
- [Tests](../../../tests/ops/mapper/test_agent_tool_latency_mapper.py)
- [Operator list](../../Operators.md)
