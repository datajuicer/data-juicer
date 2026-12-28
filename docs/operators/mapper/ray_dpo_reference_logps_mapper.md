# ray_dpo_reference_logps_mapper

Score pretokenized DPO pairs with a frozen causal language model on Ray. Each actor keeps a reference model in memory across batches. The mapper groups chosen and rejected sequences independently, so a short answer can share a forward pass with other short answers even when its paired answer is long.

在 Ray 上用冻结的因果语言模型为已分词的 DPO 偏好对打分。每个 Actor 在多个批次间复用同一个参考模型。算子将优选和拒选序列分别按长度分组，即使同一对中的两条回答长短悬殊，短回答也能与其他短回答一起计算。

Type 算子类型: **mapper**

Tags 标签: gpu, hf

## 🔧 Parameter Configuration 参数配置

| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|---|---|---|---|
| `hf_model` | str | `Qwen/Qwen2.5-0.5B` | Hugging Face causal LM or local checkpoint. 因果语言模型名称或本地检查点目录。 |
| `model_revision` | str | `null` | Prefer a commit SHA. 建议指定提交 SHA。 |
| `model_params` | dict | `null` | Extra loader arguments. 模型加载参数。 |
| `torch_dtype` | str | `null` | Forward precision, one of `auto`, `float32`, `float16`, `bfloat16`, or the loader default. 前向计算精度，默认由加载器决定。 |
| `padding_side` | str | `right` | `left` requires support for `position_ids`. 左填充要求模型支持显式位置编号。 |
| `pad_token_id` | int | `null` | Use the model or processor pad ID, then EOS, then zero. 依次尝试填充标记、结束标记和零。 |
| `micro_batch_size` | int | `8` | Sets the default sequence cap to twice this value. 默认每次前向最多处理该值两倍的序列数。 |
| `max_length` | int | `null` | Reject longer sequences without truncation. 超长序列报错，不截断。 |
| `vocab_size` | int | `null` | Exclusive token ID bound, inferred from model config when available. 词元编号上界（不含），默认从模型配置读取。 |
| `tokenization_settings` | dict | `null` | JSON metadata such as tokenizer revision, chat template hash and EOS rules. 分词器版本、对话模板哈希及结束标记规则等元数据。 |
| `strict_provenance_revision` | bool | `true` | Reject unresolved floating revisions such as `main`. 拒绝无法解析为固定版本的分支。 |
| `logit_chunk_size` | int | `1024` | Positions per sequence converted to FP32 together. 每条序列分块转换为 FP32 的位置数。 |
| `chosen_input_ids_key` | str | `chosen_input_ids` | Preferred sequence with prompt. 包含提示词的优选序列。 |
| `rejected_input_ids_key` | str | `rejected_input_ids` | Rejected sequence with prompt. 包含提示词的拒选序列。 |
| `chosen_completion_mask_key` | str | `chosen_completion_mask` | Preferred completion mask. 优选回答掩码。 |
| `rejected_completion_mask_key` | str | `rejected_completion_mask` | Rejected completion mask. 拒选回答掩码。 |
| `ref_chosen_logps_key` | str | `ref_chosen_logps` | Preferred log-probability sum. 优选回答对数概率之和。 |
| `ref_rejected_logps_key` | str | `ref_rejected_logps` | Rejected log-probability sum. 拒选回答对数概率之和。 |
| `ref_chosen_target_tokens_key` | str | `ref_chosen_target_tokens` | Preferred target count. 优选回答目标词元数。 |
| `ref_rejected_target_tokens_key` | str | `ref_rejected_target_tokens` | Rejected target count. 拒选回答目标词元数。 |
| `ref_length_asymmetry_key` | str | `ref_length_asymmetry` | Signed relative length difference. 带符号的相对长度差。 |
| `ref_logps_provenance_key` | str | `ref_logps_provenance_key` | SHA-256 of inputs and scoring metadata. 输入与打分元数据的 SHA-256 摘要。 |
| `bucket_by_length` | bool | `true` | Group similar lengths within one Ray batch. 在每个 Ray 批次内按长度分组。 |
| `max_padded_tokens` | int | `16384` | Maximum padded tokens per forward, at least 2 or `null` to disable. 每次前向的填充后词元预算，至少为 2，设为 `null` 可关闭。 |
| `max_microbatch_size` | int | `null` | Positive sequence cap, default `2 * micro_batch_size`. 每次前向最多处理的序列数，须为正整数，默认是 `micro_batch_size` 的两倍。 |
| `strict_token_budget` | bool | `false` | Reject oversized sequences before scoring the batch. 在当前批次打分前拒绝超过预算的序列。 |
| `batch_size` | int | `256` | Positive number of pairs per Ray batch. 每个 Ray 批次的偏好对数，须为正整数。 |

## 📊 Effect demonstration 效果演示

Provide unpadded integer IDs tokenized for the reference vocabulary. Both sequences must have exactly the same tokens before the first `1` in their masks. Use one binary flag per token. Only selected tokens after index zero contribute to the sum. Sparse masks can skip later user turns. Include EOS in the mask to score it.

输入按参考模型词表分词且未填充的整数序列。两个掩码中第一个 `1` 之前的词元必须完全相同。每个词元对应一个二值标记，只有下标大于零的选中词元参与求和。稀疏掩码可跳过后续用户轮次。如需对结束标记打分，请将其标为 `1`。

```json
{
  "chosen_input_ids": [10, 20, 30, 40, 50256],
  "rejected_input_ids": [10, 20, 50, 50256],
  "chosen_completion_mask": [0, 0, 1, 1, 1],
  "rejected_completion_mask": [0, 0, 1, 1]
}
```

### Ray recipe 配置示例

Use `ray` or `ray_partitioned`. For a local dataset, see [dpo_reference_logps_mapper](dpo_reference_logps_mapper.md). This example reserves one GPU per actor. Set `num_proc` to the desired number of actors and provide enough input blocks for them. For CPU workers, use `accelerator: cpu` and `num_gpus: 0`. Both use actors by default. Setting `ray_execution_mode: task` opts out of resident actors.

请选择 `ray` 或 `ray_partitioned` 执行器。本地数据集请参阅 [dpo_reference_logps_mapper](dpo_reference_logps_mapper.md)。示例中每个 Actor 预留一张 GPU。用 `num_proc` 指定 Actor 数量，并提供足够的输入数据块。CPU 场景可设置 `accelerator: cpu` 和 `num_gpus: 0`。两种场景默认都使用常驻 Actor，设置 `ray_execution_mode: task` 可切换到任务模式。

```yaml
executor_type: ray
dataset_path: ./pairs.jsonl
export_path: ./scores.parquet
skip_op_error: false
process:
  - ray_dpo_reference_logps_mapper:
      hf_model: gpt2
      model_revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e
      pad_token_id: 50256
      torch_dtype: float32
      tokenization_settings:
        eos_token_id: 50256
      num_gpus: 1
      num_proc: 2
      batch_size: 256
      micro_batch_size: 8
      bucket_by_length: true
      max_padded_tokens: 16384
      max_microbatch_size: null
      strict_token_budget: false
```

### Padding and order 填充与顺序

A batch of 256 pairs contains 512 sequences. The mapper sorts them by increasing length, packs adjacent sequences, then runs the longest groups first. Each forward pass in this example holds at most 16 sequences and costs `sequence count × longest sequence length` padded tokens. Set `bucket_by_length: false` to pack in interleaved input order under the same limits. The budget counts input positions. Actual memory also depends on model size, vocabulary, dtype and attention implementation.

256 对样本包含 512 条序列。算子先按长度升序排列，再将相邻序列分组，优先执行最长的组。示例中每次前向最多处理 16 条序列，填充后的词元数为「序列数 × 组内最大长度」。将 `bucket_by_length` 设为 `false` 可在相同限制下按原始优选、拒选交替顺序分组。预算只统计输入位置，实际显存还取决于模型大小、词表、精度及注意力实现。

A single sequence over budget runs alone by default and may still exhaust device memory. Set `strict_token_budget: true` with a finite budget to reject the entire affected batch before its first forward pass. Keep `skip_op_error: false` to propagate the error. With `max_padded_tokens: null`, only the sequence count limits each group. The independent `max_length` check always rejects longer inputs without truncation.

单条序列若超过预算，默认单独执行，仍可能超出显存。设置有限预算并开启 `strict_token_budget: true`，可在该批次第一次前向之前拒绝整个批次。使用 `skip_op_error: false` 将错误传递给调用方。设为 `max_padded_tokens: null` 时，分组只受序列数限制。独立的 `max_length` 校验始终拒绝超过该长度的输入，不会截断。

Each score returns to its original pair and side within the batch. For global ordering, set `DataContext.get_current().execution_options.preserve_order = True` from `ray.data` before constructing the Ray dataset. When processing partitions or writing several shards, keep a unique `pair_id` and join by ID.

批内每个分数都会还原到对应偏好对的原始行和优选或拒选列。如需全局保序，请在创建 Ray 数据集之前从 `ray.data` 导入 `DataContext` 并设置 `DataContext.get_current().execution_options.preserve_order = True`。处理多个分区或导出多个分片时，请保留唯一的 `pair_id` 并按 ID 对齐。

### Output and reuse 输出与复用

The example pair has three chosen targets and two rejected targets. Its `ref_length_asymmetry` is `(3 - 2) / (3 + 2) = 0.2`. Log-probability sums use FP32 accumulation. The two sums and asymmetry are Arrow float64, counts are int64 and provenance is a string.

示例中的优选、拒选目标词元数分别为 3 和 2，`ref_length_asymmetry` 为 `(3 - 2) / (3 + 2) = 0.2`。对数概率按 FP32 累加，两项总和与长度差指标均以 Arrow float64 存储，计数为 int64，来源摘要为字符串。

With identical inputs, model ID, resolved revision, tokenization settings, padding side, pad ID and forward dtype, the provenance key matches the standalone mapper. It excludes batch shape, GPU count and attention backend. Scores can still vary when those change, especially in BF16. Check representative data and use [verified replay](dpo_reference_logps_mapper.md#reuse-in-training-训练中复用) before training on cached scores.

输入、模型标识、解析后的版本、分词设置、填充方向、填充编号以及前向精度一致时，来源摘要与本地算子相同。摘要不包含批次形状、GPU 数量及注意力后端。改变这些设置仍可能影响分数，尤其在 BF16 下。训练前请用有代表性的样本检查误差，并按[回放示例](dpo_reference_logps_mapper.md#reuse-in-training-训练中复用)校验缓存。

## 🔗 related links 相关链接

- [source code 源代码](../../../data_juicer/ops/mapper/ray_dpo_reference_logps_mapper.py)
- [unit test 单元测试](../../../tests/ops/mapper/test_ray_dpo_reference_logps_mapper.py)
- [Return operator list 返回算子列表](../../Operators.md)
