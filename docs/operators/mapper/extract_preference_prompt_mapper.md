# extract_preference_prompt_mapper

Extract a shared prompt from a pair of conversations before preference training.

从偏好数据的两条完整对话中提取共同上下文，保留完整的候选回复和原始顺序。

## Example

```json
{"chosen":[{"role":"user","content":"Add 1 and 2."},{"role":"assistant","content":"The answer is 3."}],"rejected":[{"role":"user","content":"Add 1 and 2."},{"role":"assistant","content":"The answer is 4."}]}
```

```yaml
dataset_path: pairs.jsonl
export_path: train.jsonl
text_keys: []
process:
  - extract_preference_prompt_mapper:
      prompt_key: prompt
  - specified_field_filter:
      field_key: preference_status
      target_value: [ok]
```

The prompt contains the user message. Each completion keeps its full assistant
message, including the shared words "The answer is". Concatenating the prompt
with each completion restores its input conversation. Text transcripts with
`\n\nHuman:` and `\n\nAssistant:` delimiters are supported too. For those
transcripts the final assistant marker is part of the prompt.

## Status and output fields

- `ok` indicates a shared context with assistant completions.
- `multi_turn` indicates a shared prompt with additional non-assistant turns
  in at least one completion. Keep these rows only if the training format
  supports them.
- `identical`, `context_mismatch`, `no_prompt`, `empty_response` and `invalid`
  leave the original pair intact and set the prompt to null. Remove the
  filter step to inspect the statuses before selecting training rows.

The mapper replaces the `chosen` and `rejected` fields for split pairs.
Set `chosen_key`, `rejected_key` and `status_key` for other schemas. Use a
different `prompt_key` if a prompt field already exists. Set
`overwrite_prompt: true` only when the existing field can be replaced.
