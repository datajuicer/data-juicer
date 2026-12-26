# agent_trajectory_trim_mapper

Keep the complete turns at the start of an agent trajectory.

保留 Agent 轨迹开头连续完整的对话轮次，移除首个不完整轮次及其后的消息。

## When to use it

Run after agent_trace_to_trajectory_mapper. Agent traces often end in the middle of a turn, for example when a session is interrupted while a tool is running. Filtering on `trajectory.complete` removes the whole trace, including earlier turns that are usable for training. This operator keeps those turns.

The first incomplete turn and everything after it are removed, even if a later turn is complete. The later turn was generated from a context that contains the incomplete one. A tool result that arrives after the next user message leaves both turns incomplete.

## Input and recipe

This trace has one complete turn. The second turn has a call without a result.

```json
{"messages":[{"role":"user","content":"Is build 7 ready?"},{"role":"assistant","content":null,"tool_calls":[{"id":"call-1","type":"function","function":{"name":"build_status","arguments":"{\"id\": 7}"}}]},{"role":"tool","tool_call_id":"call-1","content":"ready"},{"role":"assistant","content":"Build 7 is ready."},{"role":"user","content":"Deploy it."},{"role":"assistant","content":null,"tool_calls":[{"id":"call-2","type":"function","function":{"name":"deploy","arguments":"{\"id\": 7}"}}]}]}
```

```yaml
dataset_path: traces.jsonl
export_path: train.jsonl
text_keys: []
process:
  - agent_trace_to_trajectory_mapper:
  - agent_trajectory_trim_mapper:
      messages_field: messages
      trajectory_field: trajectory
  - specified_field_filter:
      field_key: trajectory.complete
      target_value: [true]
```

## Output

`messages` contains the first four messages, ending with `Build 7 is ready.`. `trajectory` describes only the remaining turn, with one call, one paired call, and `complete` set to true. The message indices still refer to the row because only trailing messages are removed.

These traces are left unchanged with `trajectory.complete` set to false. The last step of the recipe removes them.

- The first turn is incomplete.
- There are no messages or no user messages.
- Tool calls or tool results occur before the first user message.

Fields derived from the original messages, such as `text` or `dialog_history`, are not updated. Create them after this operator.

- [Source code](../../../data_juicer/ops/mapper/agent_trajectory_trim_mapper.py)
- [Tests](../../../tests/ops/mapper/test_agent_trajectory_trim_mapper.py)
- [Operator list](../../Operators.md)

Both source fields are required. Rebuild the trajectory after reordering
messages. Invalid turn boundaries raise a `ValueError` before any messages
are removed. Compute other per-message annotations after trimming so that
their indices refer to the retained prefix.
