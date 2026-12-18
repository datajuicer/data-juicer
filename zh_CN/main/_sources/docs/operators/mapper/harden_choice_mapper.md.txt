# harden_choice_mapper

Generate plausible distractors for single-answer multiple-choice questions. Keep the original choices and answer, and write the reviewed choices to a new column.

这个算子用于改写文本单选题的错误选项。它保留题干、材料、选项顺序和正确答案，把通过复核的新选项写入单独一列。

例如，盒里有 12 颗珠子，送出 5 颗后还剩几颗？原选项是 3、7、20。把 20 换成 17，可以检验答题者是否把减法误当成加法。正确答案仍是第二项 7。

## 处理流程

1. **生成干扰项**。模型根据题目和正确答案，找出容易发生的误判，例如漏看例外条件、弄错单位或混淆两个对象。模型只需提交要改的选项、原文、新文本和误判原因。
2. **检查改动**。程序核对位置和原文，拒绝修改正确选项、重复修改同一项、重复选项和过长的改写。程序还能识别部分数值等价的答案，例如 `1/2`、`0.5` 和 `50%`，以及 `0.5 m` 和 `50 cm`。
3. **盲审**。另起一次对话，只提供题目、改后的完整选项和可选材料。复核模型需独立作答、逐项判断，并检查信息是否充分、选项是否自然、有没有泄露答案的提示。只有它认定原答案是唯一正确项，才接受整组改动。

每题最多发起两次模型调用，接口自身的重试除外。盲审通过说明改写符合上述检查，实际难度和训练收益还需要用原题和新题做对照。

## 输入与输出

每行放一道有唯一正确答案的文本题。以下两种输入格式任选一种，同一份数据中使用统一格式。

- 列表用从 0 开始的整数标记答案，`1` 表示第二个选项。
- 字典用字符串键标记答案。键仅作编号，选项含义应写在值中。

```json
{"question":"盒里有12颗珠子，送出5颗后还剩几颗？","options":["3","7","20"],"answer":1}
```

```json
{"question":"盒里有12颗珠子，送出5颗后还剩几颗？","options":{"A":"3","B":"7","C":"20"},"answer":"B"}
```

第一题可能得到以下结果。训练时可将 `hardened_options` 作为选项列，仍使用原来的 `answer`。

```json
{"question":"盒里有12颗珠子，送出5颗后还剩几颗？","options":["3","7","20"],"answer":1,"hardened_options":["3","7","17"],"hardening_status":"accepted"}
```

| 状态 | 含义 |
|---|---|
| `accepted` | 改写通过程序检查和盲审 |
| `skipped` | 输入不适用，例如答案下标越界、选项重复或缺少指定材料 |
| `rejected` | 模型没有提出有效改写，或程序检查、盲审未通过 |
| `error` | 模型请求失败或回复无法解析为 JSON 对象 |

只有 `accepted` 行使用新选项，其他行的输出选项沿用原值。输出列名与已有列冲突时会报错。固定分类标签、固定操作菜单、多选题和依赖图片的题目请在上游排除。

## 配置与运行

使用支持 OpenAI 聊天接口的模型服务，安装 `openai` 客户端。在运行环境中设置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`，将 `my-chat-model` 换成实际模型名。可使用本地模型服务。将示例输入保存为 `questions.jsonl`，将以下配置保存为 `harden.yaml`。

```yaml
project_name: harden_choices
dataset_path: ./questions.jsonl
export_path: ./reviewed.jsonl
text_keys: question
np: 1
process:
  - harden_choice_mapper:
      api_model: my-chat-model
      question_key: question
      options_key: options
      answer_key: answer
      output_key: hardened_options
      status_key: hardening_status
```

```bash
dj-process --config harden.yaml
```

- `review_model` 可指定同一服务上的另一个复核模型，默认使用生成模型并开启新对话。
- `context_key` 默认关闭。阅读理解题如果需要单独的材料列，可配置为 `context_key: passage`，并确保该列是非空文本。
- 生成请求包含题干、选项文本、正确项下标及明确选用的材料。盲审请求不含答案下标、原选项或修改理由。其他列会保留在输出数据中，不会发给模型。请先清理题面和材料中的个人信息，使用可信的模型服务。密钥只通过环境变量提供。

[算子源码](../../../data_juicer/ops/mapper/harden_choice_mapper.py) · [离线测试](../../../tests/ops/mapper/test_harden_choice_mapper.py)
