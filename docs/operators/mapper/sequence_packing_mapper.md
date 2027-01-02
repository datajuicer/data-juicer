# sequence_packing_mapper

Pack pretokenized documents into unpadded rows for causal language model training.
Each input row becomes one segment. The mapper adds no separator or end-of-sequence
tokens. Run it as the final step of a `default`, `ray` or `ray_partitioned`
pipeline because it replaces all input columns.

将已分词的文档打包成不带填充的训练序列，供因果语言模型使用。每条输入对应一个片段。
算子不会插入分隔符或结束符，并会替换所有输入列。请将其放在 `default`、`ray`
或 `ray_partitioned` 流程的最后一步。

## Attention and loss isolation 注意力与损失隔离

**Training must use the segment boundaries.** Pass `cu_seqlens` to a variable-length
causal attention implementation such as FlashAttention varlen, or build a
block-diagonal causal mask from the offsets. Resetting `position_ids` alone
allows later documents to attend to earlier documents. Each row has its own
offsets starting at zero. If you flatten several rows, rebase those offsets and
use the dtype required by the attention kernel.

**训练时必须使用片段边界。** 将 `cu_seqlens` 传给支持变长序列的因果注意力实现
（如 FlashAttention varlen），或根据偏移量构造分块对角因果掩码。仅重置 `position_ids`
仍会让后续文档看到前面的文档。每行偏移量均从零开始。若将多行展平，需按前面各行的
累计长度调整偏移量，并转换为注意力算子要求的数据类型。

PyTorch and Hugging Face shifted causal LM losses pair `logits[:-1]` with
`labels[1:]`. By default the mapper sets the first label of **every** segment
to `ignore_index`. This prevents the last logit of one document from predicting
the first token of the next. Existing prompt masks are preserved. If your collator
creates labels later, apply this mask at every index in `cu_seqlens[:-1]` and
ensure the loss uses the same `ignore_index`.

PyTorch 和 Hugging Face 中的移位因果语言模型损失将 `logits[:-1]` 与 `labels[1:]`
配对。算子默认将**每个片段**的首个标签设为 `ignore_index`，避免用上一篇文档的最后
一个位置预测下一篇文档的首个词元，并保留原有的提示词掩码。若在组批时才生成标签，
请将 `cu_seqlens[:-1]` 中每个位置的标签设为与损失函数一致的 `ignore_index`。

## Configuration 参数配置

| Parameter 参数 | Default 默认值 | Behavior 说明 |
|---|---|---|
| `input_ids_key` | `input_ids` | Nonempty integer sequences. 存放非空整数序列的列。 |
| `labels_key` | `null` | Omit labels by default. Supply aligned integer sequences or reuse `input_ids_key` to copy tokens for pretraining. 默认不输出标签。可指定与词元等长的整数标签列，也可使用词元列生成预训练标签。 |
| `source_id_key` | `null` | Use dataset row indices or a non-null string or integer ID column. 默认使用数据集行号，也可指定无空值的字符串或整数标识列。 |
| `max_seq_len` | `4096` | Maximum tokens per output row. 每行最多容纳的词元数。 |
| `pack_strategy` | `bfd` | Best-fit decreasing (`bfd`), first-fit decreasing (`ffd`), or ordered next fit (`next_fit`). 降序最佳适配、降序首次适配或按输入顺序依次装填。 |
| `window_size` | `null` | Maximum input rows per independent window. Defaults to `batch_size`. 每个独立窗口的最大输入行数，默认使用 `batch_size`。 |
| `ignore_index` | `-100` | Label ignored by the loss. 损失函数忽略的标签值。 |
| `mask_segment_first_label` | `true` | Mask segment starts when labels are present. Disable only if your training code handles boundaries separately. 输出标签时屏蔽各片段首个标签。仅在训练代码另行处理边界时关闭。 |
| `oversize_policy` | `raise` | Raise an error, discard the row (`drop`), or keep the first `max_seq_len` tokens and labels (`truncate`). 超长时默认报错，也可丢弃整行或同步截断词元和标签。 |

Within each window, `bfd` and `ffd` process longer documents first and keep input
order for ties. BFD chooses the tightest fit, breaking ties by creation order.
FFD chooses the earliest pack that fits. Both take O(W log W) time for placement
in a window of W rows. `next_fit` visits documents in order and closes a pack as
soon as the next document no longer fits. Changing the window size or process
count can change pack membership. With `skip_op_error: true`, an invalid row can
cause its entire window to be skipped. Use `false` to fail on invalid input.

每个窗口内，`bfd` 和 `ffd` 按文档长度降序处理，等长时保持输入顺序。`bfd` 选择可容纳
当前文档且剩余空间最小的行，空间相同时选择最早创建的行。`ffd` 选择最早创建且仍能
容纳当前文档的行。两者在 W 行窗口内的装填时间复杂度均为 O(W log W)。`next_fit`
保持输入顺序，当前行放不下下一篇文档时便新开一行。窗口大小和进程数会影响分组。
启用 `skip_op_error: true` 时，一条非法输入可能导致整个窗口被跳过。若要在遇到非法输入
时立即报错，请设为 `false`。

## Ray execution 执行方式

Ray selects only the token, label and source ID columns before packing.
Workers pack each Arrow batch in independent windows and share no packing state.
Given the same ordered windows and options, each window produces exactly the
same packs as `default`. Ray block and partition boundaries can shorten a window
and change grouping, fill and output order. With valid input and the default
oversize policy, every token and source ID is preserved across blocks.

Ray 在打包前仅选取词元、标签和来源标识列。各工作进程独立处理 Arrow 批次中的
每个窗口，不共享打包状态。若各窗口内的输入及顺序和参数相同，则每个窗口的输出与
`default` 完全一致。数据块和分区边界可能使窗口变短，影响分组、填充率和输出顺序。
输入合法且使用默认超长策略时，跨块处理会保留所有词元和来源标识。

Set `source_id_key` to a globally unique string or integer column for stable
document IDs across changes in input order. Ray preserves the supplied values
and type, and `ray_partitioned` can pack partitions independently. If omitted,
Ray materializes the projected input and uses block row counts to assign unique
`int64` indices from 0 to N − 1 in dataset order before packing. Partitioned
execution merges the partitions first so numbering never restarts in a new
partition. These indices refer to the rows entering the mapper.

若输入顺序变化后仍需使用相同的文档标识，请将 `source_id_key` 设为全局唯一的
字符串或整数列。Ray 保留原值和类型，`ray_partitioned` 可在各分区独立打包。
省略该参数时，Ray 会先物化所选列，再按各块的行数计算起始偏移，依照数据集顺序
为进入算子的 N 行数据分配从 0 到 N − 1 的全局唯一 `int64` 行号。分区执行时会先
合并各分区，避免每个分区从零重新编号。

## Example 示例

```yaml
np: 1
skip_op_error: false
process:
  - sequence_packing_mapper:
      input_ids_key: tokens
      labels_key: tokens
      source_id_key: doc_id
      max_seq_len: 6
      window_size: 2
```

**Input 输入**

```json
[
  {"doc_id": "A", "tokens": [11, 12], "text": "unused"},
  {"doc_id": "B", "tokens": [21, 22, 23], "text": "unused"}
]
```

**Output 输出**

```json
{
  "input_ids": [21, 22, 23, 11, 12],
  "position_ids": [0, 1, 2, 0, 1],
  "cu_seqlens": [0, 3, 5],
  "segment_lengths": [3, 2],
  "num_segments": 2,
  "source_ids": ["B", "A"],
  "labels": [-100, 22, 23, -100, 12]
}
```

Document B is longer, so it comes first. The offset 3 marks the start of A.
Use `unpack_packed_sequence(row)` from the mapper module to validate offsets and
recover each segment with its source ID, tokens, positions and optional labels.
Masked labels stay masked. Discarded or truncated tokens cannot be recovered.

文档 B 较长，因此排在前面。偏移量 3 标记文档 A 的起点。调用算子模块中的
`unpack_packed_sequence(row)` 可校验偏移量，恢复各片段的来源标识、词元、位置和可选标签。
已屏蔽的标签仍保持屏蔽，丢弃或截断的词元无法恢复。

[Source code 源代码](../../../data_juicer/ops/mapper/sequence_packing_mapper.py) ·
[Tests 单元测试](../../../tests/ops/mapper/test_sequence_packing_mapper.py) ·
[Ray tests 分布式测试](../../../tests/ops/mapper/test_ray_sequence_packing_mapper.py) ·
[Operator list 算子列表](../../Operators.md)
