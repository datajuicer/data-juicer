# robot_valid_segment_mapper

Find contiguous robot episode segments with valid observations.

查找具有有效观测的连续机器人 episode 片段。

Use aligned steps from robot_episode_alignment_mapper. State validity is required. By default, all named cameras appearing in the episode must be valid; required_cameras=[] allows state-only segments. start_index and end_index define a half-open slice; end_ms is the timestamp of the last included action.

## Example

Input JSONL row:

```json
{"steps": [{"timestamp_ms": 0, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}, {"timestamp_ms": 10, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}, {"timestamp_ms": 20, "state": {"valid": true}, "cameras": [{"name": "front", "valid": false}]}, {"timestamp_ms": 30, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}, {"timestamp_ms": 40, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}, {"timestamp_ms": 2000, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}, {"timestamp_ms": 2010, "state": {"valid": true}, "cameras": [{"name": "front", "valid": true}]}]}
```

Recipe:

```yaml
dataset_path: input.jsonl
export_path: output.jsonl
text_keys: []
process:
  - robot_valid_segment_mapper:
      steps_field: "steps"
      output_field: "valid_segments"
      max_gap_ms: 1000.0
      min_steps: 2
      required_cameras: null
```

- [Source code](../../../data_juicer/ops/mapper/robot_valid_segment_mapper.py)
- [Tests](../../../tests/ops/mapper/test_robot_valid_segment_mapper.py)
- [Operator list](../../Operators.md)
