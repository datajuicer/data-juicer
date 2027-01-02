# dpo_reference_logps_mapper

Compute reusable reference log-probabilities for pretokenized DPO preference pairs. The mapper scores a frozen causal language model once. Save the resulting rows to Parquet to reuse them across policy training runs with the same reference and preprocessing.

为已分词的 DPO 偏好对计算可复用的参考模型对数概率。算子使用冻结的因果语言模型进行一次打分。结果可保存为 Parquet 文件，在参考模型与预处理方式相同的多次策略训练中复用。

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
| `micro_batch_size` | int | `8` | Pairs per forward pass, two sequences per pair. 每次前向计算的偏好对数，每对含两条序列。 |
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

## 📊 Effect demonstration 效果演示

Use the default local executor. Provide unpadded integer IDs tokenized for the reference vocabulary. Both sequences must have exactly the same tokens before the first `1` in their masks. Use one binary flag per token. Only selected tokens after index zero contribute to the sum. Sparse masks can skip later user turns. Include EOS in the mask to score it.

请使用默认本地执行器，输入按参考模型词表分词且未填充的整数序列。两个掩码中第一个 `1` 之前的词元必须完全相同。每个词元对应一个二值标记，只有下标大于零的选中词元参与求和。稀疏掩码可跳过后续用户轮次。如需对结束标记打分，请将其标为 `1`。

```json
{
  "chosen_input_ids": [10, 20, 30, 40, 50256],
  "rejected_input_ids": [10, 20, 50, 50256],
  "chosen_completion_mask": [0, 0, 1, 1, 1],
  "rejected_completion_mask": [0, 0, 1, 1]
}
```

```yaml
process:
  - dpo_reference_logps_mapper:
      hf_model: gpt2
      model_revision: 607a30d783dfa663caf39e06633721c8d4cfcd7e
      pad_token_id: 50256
      torch_dtype: float32
      tokenization_settings:
        eos_token_id: 50256
```

This pair has three chosen and two rejected targets. The length asymmetry is `(3 - 2) / (3 + 2) = 0.2`. Both sums use FP32 accumulation and are stored as Arrow float64 along with asymmetry. Counts use int64 and the digest is a string. A lower-precision forward pass can change scores even with FP32 accumulation. Check representative pairs when changing batch shape or attention backend. The digest does not track those settings.

此例优选、拒选回答分别有三个和两个目标词元，长度差指标为 `0.2`。两项对数概率在 FP32 下求和，与长度差指标一起以 Arrow float64 存储。计数为 int64，摘要为字符串。即便采用 FP32 累加，降低模型前向精度也可能改变分数。摘要不包含批次形状及注意力后端，修改这些设置时建议用有代表性的偏好对重新验证。

## Reuse in training 训练中复用

Keep the model ID and resolved revision, tokenizer settings, padding side, pad ID and actual forward dtype with the exported dataset. For an unpinned local checkpoint, call `resolve_immutable_model_revision` on its directory again before reuse. Use an immutable revision for explicit pins. The digest covers inputs and settings. It does not authenticate the output scores. Keep exported files in trusted storage.

导出时请记录模型标识、解析后的固定版本、分词设置、填充方向、填充编号及实际前向精度。复用未指定版本的本地检查点前，请再次对目录调用 `resolve_immutable_model_revision`。显式指定版本时应使用不可变标识。摘要覆盖输入与设置，不校验分数本身，请将结果保存在可信存储中。

```python
from data_juicer.ops.mapper._dpo_reference_logps_utils import replay_dpo_loss_on_batch

# policy_model is trainable. rows contains the exported pairs with their original inputs.
loss, metrics = replay_dpo_loss_on_batch(
    policy_model,
    rows,
    expected_model_name_or_path="gpt2",
    expected_model_revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    expected_tokenization_settings={"eos_token_id": 50256},
    pad_token_id=50256,
    expected_model_dtype="float32",
)
loss.backward()
```

Replay checks every row before the policy forward pass. It supports sigmoid loss with optional label smoothing and IPO on the exported log-probability sums. For a custom training loop, use `verify_dpo_reference_provenance` before consuming the scores.

回放会在策略模型前向计算之前校验每一行，支持可选标签平滑的 sigmoid 损失，以及基于对数概率之和的 IPO 损失。自定义训练循环可先调用 `verify_dpo_reference_provenance` 再使用分数。

## 🔗 related links 相关链接

- [source code 源代码](../../../data_juicer/ops/mapper/dpo_reference_logps_mapper.py)
- [unit test 单元测试](../../../tests/ops/mapper/test_dpo_reference_logps_mapper.py)
- [Return operator list 返回算子列表](../../Operators.md)
