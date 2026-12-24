# robot_episode_quality_mapper

Summarize observation coverage and alignment delays in robot episodes.

汇总机器人 episode 的观测覆盖率和对齐延迟。

The step format comes from robot_episode_alignment_mapper. A camera absent from some steps counts as missing in those steps. Complete steps require a valid state and every camera observed anywhere in the episode. Empty episodes have null coverage. Delay summaries use valid matches.

## Example

Input JSONL row:

```json
{"steps": [{"state": {"valid": true, "delay_ms": 2}, "cameras": [{"name": "front", "valid": true, "delay_ms": 4}, {"name": "wrist", "valid": true, "delay_ms": 1}]}, {"state": {"valid": true, "delay_ms": 3}, "cameras": [{"name": "front", "valid": true, "delay_ms": 9}]}, {"state": {"valid": false, "delay_ms": null}, "cameras": [{"name": "front", "valid": false, "delay_ms": null}, {"name": "wrist", "valid": true, "delay_ms": 5}]}]}
```

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - robot_episode_quality_mapper:
      steps_field: "steps"
      output_field: "episode_quality"
```

- [Source code](../../../data_juicer/ops/mapper/robot_episode_quality_mapper.py)
- [Tests](../../../tests/ops/mapper/test_robot_episode_quality_mapper.py)
- [Operator list](../../Operators.md)
