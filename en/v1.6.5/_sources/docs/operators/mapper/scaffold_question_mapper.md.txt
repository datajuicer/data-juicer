# scaffold_question_mapper

Generate two to four progressively harder prerequisite questions for a text-only, single-answer choice task. A fresh chat solves the original and the steps without seeing the supplied answers. The original row is preserved.

## 用途

一道难题常常需要结合几个条件才能解答。这个算子把其中的关键步骤拆成小题，供模型从简单判断逐渐过渡到完整问题。它与 `harden_choice_mapper` 分工不同。后者只改写错误选项，前者保留整道原题，新增一组可以单独作答的小题。

例如，原题为“三个盒子各有 4 颗珠子，送出 5 颗后还剩几颗？”可以先练习以下问题。

| 顺序 | 练习内容 | 问题 | 答案 |
|---|---|---|---|
| 1 | 提取事实 | 一共有几个盒子？ | 3 |
| 2 | 理解条件 | “各有 4 颗”是指每盒有 4 颗，还是三盒合计有 4 颗？ | 每盒有 4 颗 |
| 3 | 局部计算 | 送出之前共有几颗珠子？ | 12 |
| 最后 | 解答原题 | 送出 5 颗后还剩几颗？ | 7 |

小题需要与原材料一起使用。训练时可以按 `level` 从小到大取出小题，最后使用保留的原题。每个输入仍对应一条输出，算子不执行训练，也不自动改变数据集顺序。

## 输入与配置

将这条虚构样例保存到 `questions.jsonl`。

```json
{"question":"三个盒子各有4颗珠子，送出5颗后还剩几颗？","options":["7","12","17"],"answer":0}
```

列表的答案从 0 开始编号。也支持选项字典，例如 `{"A":"7","B":"12","C":"17"}` 配合 `"answer":"A"`。字典键只作编号，选项含义须写在值中。文本材料单独存放时，设置 `context_key` 指定材料列。

使用兼容 OpenAI 聊天接口的本机服务，安装 `openai` 客户端。在环境变量中设置 `OPENAI_BASE_URL` 和 `OPENAI_API_KEY`。将以下配置保存为 `scaffold.yaml`，把 `my-chat-model` 换成服务提供的模型名。

```yaml
project_name: scaffold_questions
dataset_path: ./questions.jsonl
export_path: ./scaffolded.jsonl
text_keys: question
np: 1
process:
  - scaffold_question_mapper:
      api_model: my-chat-model
      question_key: question
      options_key: options
      answer_key: answer
      output_key: scaffold_steps
      status_key: scaffold_status
      max_attempts: 3
      allow_remote: false
```

```bash
dj-process --config scaffold.yaml
```

## 生成与核验

1. 模型依据题干和可选材料生成 2 至 4 道小题，按提取事实、理解条件、局部计算的顺序组织。可以跳过不适用的中间阶段。每道小题有 2 至 6 个选项和一段原文依据。
2. 程序核对层级、答案下标、依据是否出自原文、问题是否重复、选项是否存在重复或部分数值等价。只找到原文片段并不能证明答案正确。
3. 新开一次对话，隐藏答案和生成依据，让复核模型独立解答原题和小题。它要检查答案是否唯一、材料是否充分、小题是否有助于解答原题，以及难度是否逐步增加。程序在本地核对答案。默认用同一个模型，可用 `review_model` 指定同一服务上的另一模型。
4. 原答案无法确认时放弃整组。小题未通过时，程序仅反馈失败的步骤和检查项，重新生成整组并再次核验。最多尝试 `max_attempts` 轮（1 至 3，默认 3）。每轮最多两次模型调用，不计客户端自身的网络重试。

## 输出

原始列保持不变。以下是新增两列的一种可能结果。

```json
{
  "scaffold_status": "accepted",
  "scaffold_steps": [
    {"level":1,"kind":"retrieve","question":"一共有几个盒子？","options":["4","3"],"answer":1},
    {"level":2,"kind":"interpret","question":"“各有4颗”是什么意思？","options":["每盒有4颗","三盒合计有4颗"],"answer":0},
    {"level":3,"kind":"local_operation","question":"送出之前共有几颗珠子？","options":["7","12"],"answer":1}
  ]
}
```

只有 `accepted` 行包含小题。输入不适用时标记为 `skipped`，无法拆解或整组未通过时为 `rejected`，接口异常或返回的 JSON 对象无法解析时为 `error`。这三种情况下小题列表均为空。审核通过表示符合生成和复核要求，实际难度仍需通过目标模型的答题结果验证。

## 数据保护

- 默认只接受本机服务。仅在确认数据允许发送给受信任的外部服务后，才可显式设置 `allow_remote: true` 并使用 HTTPS。服务端的日志、转发和保留策略需要另行核实。
- 请求包含原题题干、选项文本及明确指定的材料。复核请求还包含生成的小题和选项。原答案字段、选项编号、其他列和生成的答案字段均不发送给复核端。原题的正确选项文本仍包含在所有候选项中。
- 算子不会自动给题面和材料脱敏。使用前请删除个人信息和机密内容。输出保留原始列，对外共享前请检查导出文件。密钥只通过环境变量配置。

[算子源码](../../../data_juicer/ops/mapper/scaffold_question_mapper.py) · [离线测试](../../../tests/ops/mapper/test_scaffold_question_mapper.py)
