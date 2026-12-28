# agent_trace_to_trajectory_mapper

Reconstruct agent turns and pair tool calls with their results.

按用户消息划分对话轮次，用工具调用 ID 匹配同一轮中的结果，并输出配对统计和轨迹完整性。

## Input and recipe

Each row contains one trace in OpenAI-style message format. Message order must reflect the order in which events occurred. Assistant tool calls have `id`, `function.name`, and optionally `function.arguments`. Tool messages identify the corresponding call with `tool_call_id`. Parallel calls may receive results in a different order. Original messages remain in the row.

```json
{"messages":[{"role":"user","content":"Find the status"},{"role":"assistant","tool_calls":[{"id":"call-1","function":{"name":"lookup","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call-1","content":"ready"},{"role":"assistant","content":"It is ready."}]}
```

```yaml
dataset_path: traces.jsonl
export_path: trajectories.jsonl
text_keys: []
process:
  - agent_trace_to_trajectory_mapper:
      messages_field: messages
      trajectory_field: trajectory
```

The output contains `turns`. In this example, the turn has user index `0`, response index `3`, and one entry referring to call `0` in message `1` and its result in message `2`. The indices are zero-based. The original tool arguments, outputs, and assistant text can be retrieved by these references.

Each turn is complete when it ends with an assistant response, all calls are paired, and there are no orphan results. Duplicate call or result IDs within a turn remain unpaired. An ID may be reused in a later turn. Missing matches or responses have null indices. A trace is complete when it has at least one turn, all turns are complete, and every tool event belongs to a valid pair.

`pairing_rate` is `paired_call_count / tool_call_count`, or null for a trace without calls. For a dataset, sum the counts before dividing to get the overall pairing rate. Average `trajectory.complete` across rows to get the complete-trajectory yield. On labeled data, compare the output indices to the reference pairings to measure correctness.

- [Source code](../../../data_juicer/ops/mapper/agent_trace_to_trajectory_mapper.py)
- [Tests](../../../tests/ops/mapper/test_agent_trace_to_trajectory_mapper.py)
- [Operator list](../../Operators.md)
