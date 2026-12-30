# llm_judge_arbitration_mapper

Ask another LLM judge to score only the samples on which earlier judges disagreed.

This operator runs after llm_judge_aggregate_mapper and calls the model only when the
status of 'llm_judge_verdict' in the sample's meta is 'disagreed'. The judge scores the
sample with the prompt of an existing LLM score filter and does not see the earlier
scores. On success, the new score is stored and the status becomes 'arbitrated'. If the
call fails, the verdict stays 'disagreed'.

让另一个 LLM 裁判只给之前裁判意见有分歧的样本重新打分。

该算子在 llm_judge_aggregate_mapper 之后运行，仅当样本 meta 中 `llm_judge_verdict` 的状态为 `disagreed` 时才调用模型。裁判使用现有 LLM 打分过滤器的提示词，看不到之前的分数。成功后写入新分数，状态变为 `arbitrated`；调用失败时保持 `disagreed`。

Type 算子类型: **mapper**

Tags 标签: cpu

## 🔧 Parameter Configuration 参数配置
| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|--------|------|--------|------|
| `api_model` | str | `'gpt-4o'` | API model name. |
| `score_filter` | str | `'llm_quality_score_filter'` | The LLM score filter whose prompt and scoring dimensions are used. It should be the filter that the earlier judges used: 'llm_analysis_filter', 'llm_quality_score_filter' or 'llm_difficulty_score_filter'. |
| `api_endpoint` | Optional[str] | `None` | URL endpoint for the API. |
| `response_path` | Optional[str] | `None` | Path to extract content from the API response. Defaults to 'choices.0.message.content'. |
| `input_keys` | List[str] | `['text']` | Keys of the sample to show to the judge. |
| `field_names` | List[str] | `['Text']` | Corresponding field names for input keys. |
| `system_prompt` | Optional[str] | `None` | System prompt that replaces the one of score_filter. |
| `input_template` | Optional[str] | `None` | Template for building the model input. |
| `field_template` | Optional[str] | `None` | Template for each field in the prompt. |
| `try_num` | PositiveInt | `3` | The number of retry attempts when there is an API call error or output parsing error. |
| `model_params` | Dict | `{}` | Parameters for initializing the API model. |
| `sampling_params` | Dict | `{}` | Extra parameters passed to the API call. e.g {'temperature': 0.9, 'top_p': 0.95} |
| `dim_required_keys` | Optional[List[str]] | `None` | Scoring dimensions that replace the ones of score_filter. |
| `kwargs` |  | `''` | Extra keyword arguments. |

## 🔗 related links 相关链接
- [source code 源代码](../../../data_juicer/ops/mapper/llm_judge_arbitration_mapper.py)
- [unit test 单元测试](../../../tests/ops/mapper/test_llm_judge_mappers.py)
- [Return operator list 返回算子列表](../../Operators.md)
