# agent_tool_arguments_mapper

Inspect OpenAI-style function calls in training data without running a tool or model.

在训练前检查助手调用工具时的参数格式、函数名及必填字段。不会执行工具。

## Example

```json
{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"search","arguments":"{}"}}]}],"tools":[{"type":"function","function":{"name":"search","parameters":{"required":["query"]}}}]}
```

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - agent_tool_arguments_mapper:
      tools_field: tools
```

The example adds the following report under `tool_arguments`:

```json
{"valid_count":0,"invalid_count":1,"calls":[{"message_index":0,"call_index":0,"status":"missing_required","missing_keys":["query"]}]}
```

Both indices are zero-based. A row without calls has two zero counts and an
empty list. To retain rows with no invalid calls, append:

```yaml
  - specified_numeric_field_filter:
      field_key: tool_arguments.invalid_count
      max_value: 0
```

## Checks

Each call has one status. A missing function or blank name gives `invalid_call`.
Arguments must be a raw JSON string encoding an object. Missing values give
`missing_arguments`, decoded structures give `not_string`, malformed JSON,
duplicate keys and non-standard numeric constants give `invalid_json`, and
arrays or scalars give `not_object`. Keeping the raw JSON avoids confusing
absent keys with nulls introduced when Arrow unifies structs.

By default the check stops there. Set `tools_field` to check declarations.
Missing declarations give `missing_tools`, an undeclared function gives
`unknown_tool`, and absent top-level required keys give `missing_required`.
A present key with a null value counts as present. Malformed required-key
lists and ambiguous function names raise an error. The check does not
validate nested schemas, value types or tool execution results.
Calls that pass the enabled checks receive `ok`.

Run after any step that removes or reorders messages. Keep the argument
format consistent across input rows. Mixing strings and objects may cause
the dataset reader to infer a different type before auditing. When present,
`tools` and `tool_calls` must be lists. An empty declaration list means
there are no known functions, while a null declaration list means the
declarations are unavailable.
