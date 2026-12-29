# robot_action_chunk_mapper

Build masked action chunk indices within valid robot segments.

在机器人有效片段内构建固定长度的动作索引块和有效掩码。

## Usage

Read aligned steps and the ordered ranges produced by robot_valid_segment_mapper. Each control step selected by stride anchors a fixed-length chunk for action prediction. A null action or a slot beyond the segment end gets a null index and false mask. Source actions remain in steps so vectors of any dimension can be gathered without copying them into overlapping chunks.

Example input row

```json
{"steps":[{"action":[0]},{"action":[1]},{"action":[2]}],"valid_segments":[{"start_index":0,"end_index":2},{"start_index":2,"end_index":3}]}
```

```yaml
process:
  - robot_action_chunk_mapper:
      steps_field: "steps"
      segments_field: "valid_segments"
      output_field: "action_chunks"
      chunk_size: 3
      stride: 1
```

The first chunk has action_indices [0, 1, null] and action_mask [true, true, false]. Step 2 belongs to the next segment.

- [Source code](../../../data_juicer/ops/mapper/robot_action_chunk_mapper.py)
- [Tests](../../../tests/ops/mapper/test_robot_action_chunk_mapper.py)
- [Operator list](../../Operators.md)
