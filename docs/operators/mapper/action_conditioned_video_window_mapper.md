# action_conditioned_video_window_mapper

Build action-conditioned video windows from aligned robot episode steps.

从同一 episode 中生成历史帧、动作序列和未来目标帧，每个动作对应下一控制步的目标帧。

## Input and recipe

Each input row represents one episode and contains a `steps` list. A step has a finite `timestamp_ms`, an `action` payload, and a list of camera observations with `name`, `frame_index`, and `valid`. Step timestamps must strictly increase. When step-level `episode_id` values are present, they must agree across the row. Keep the camera's original video reference alongside the steps so consumers can retrieve frames by index.

```json
{"episode_id":"demo","steps":[{"timestamp_ms":0,"action":[0.1],"cameras":[{"name":"wrist","frame_index":4,"valid":true}]},{"timestamp_ms":50,"action":[0.2],"cameras":[{"name":"wrist","frame_index":6,"valid":true}]},{"timestamp_ms":100,"action":null,"cameras":[{"name":"wrist","frame_index":9,"valid":true}]}]}
```

```yaml
dataset_path: episodes.jsonl
export_path: action_windows.jsonl
text_keys: []
process:
  - action_conditioned_video_window_mapper:
      camera_name: wrist
      history_length: 2
      prediction_length: 1
      stride: 1
```

The example emits history frame indices `[4, 6]`, the action `[0.2]` at step 1, and target frame index `9` at step 2. `source_step_index` and `target_step_index` make the transition explicit. The final target step can omit its action. Frame references contain the episode step index, original camera frame index, and step timestamp.

Candidates advance by `stride` within each episode. A candidate with a missing selected-camera frame is counted in `missing_frame_count`. A remaining candidate with a missing required action is counted in `missing_action_count`. Check `candidate_count` and `emitted_count` to measure retention. Short episodes yield zero windows. Quality checks can compare each action's target index to its future frame step index and confirm that every window uses a single episode.

- [Source code](../../../data_juicer/ops/mapper/action_conditioned_video_window_mapper.py)
- [Tests](../../../tests/ops/mapper/test_action_conditioned_video_window_mapper.py)
- [Operator list](../../Operators.md)
