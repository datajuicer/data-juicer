# robot_episode_alignment_mapper

Align timestamped robot observations to the actions of an episode.

将机器人状态和多路相机帧对齐到动作时间轴。每个动作保留一条记录。观测缺失或超过容差时，`valid` 为 `false`。

## Parameters 参数

| Name | Type | Default | Description |
| --- | --- | --- | --- |
| `episode_field` | `str` | `episode` | Top-level input field containing the action, state, and camera streams. |
| `steps_field` | `str` | `steps` | Top-level field for the aligned steps. |
| `max_delay_ms` | `float` | `50` | Maximum allowed observation age in milliseconds, inclusive. |

## Example 示例

Each dataset row contains one episode. Convert timestamps to milliseconds on a shared clock before running the mapper. Each camera name is unique within the episode. Use the original non-negative integer frame indices, including gaps where frames were dropped.

```json
{
  "episode": {
    "actions": [{"timestamp_ms": 100, "action": [0.2, 0.0]}],
    "states": [{"timestamp_ms": 97, "state": [0.3, 0.1]}],
    "cameras": [
      {"name": "wrist", "frames": [{"timestamp_ms": 94, "frame_index": 17}]},
      {"name": "front", "frames": [{"timestamp_ms": 101, "frame_index": 21}]}
    ]
  }
}
```

```yaml
dataset_path: episodes.jsonl
export_path: aligned.jsonl
text_keys: episode
process:
  - robot_episode_alignment_mapper:
      max_delay_ms: 10
```

In this recipe, `text_keys` points to an existing field for the dataset loader. The mapper reads the stream data from `episode_field`.

The mapper adds `steps` to the row. It keeps the original action order and camera order. Each match uses the latest observation at or before the action. Ties select the last record in the input stream. Empty observation streams yield missing matches, and an empty action stream yields an empty `steps` list.

```json
{
  "steps": [
    {
      "timestamp_ms": 100,
      "action": [0.2, 0.0],
      "state": {"state": [0.3, 0.1], "timestamp_ms": 97, "delay_ms": 3.0, "valid": true},
      "cameras": [
        {"name": "wrist", "frame_index": 17, "timestamp_ms": 94, "delay_ms": 6.0, "valid": true},
        {"name": "front", "frame_index": null, "timestamp_ms": null, "delay_ms": null, "valid": false}
      ]
    }
  ]
}
```

The frame indices can be used to retrieve images from their original video files. When converting a trajectory into the input format, verify that each timestamp refers to the same frame as its video index. A trajectory row number can differ from the encoded frame index. Alignment itself operates on timestamps and indices.

- [Source code 源代码](../../../data_juicer/ops/mapper/robot_episode_alignment_mapper.py)
- [Tests 单元测试](../../../tests/ops/mapper/test_robot_episode_alignment_mapper.py)
- [Operator list 算子列表](../../Operators.md)
