# llm_judge_aggregate_mapper

Combine scores from several LLM judges and mark samples where they disagree.

This operator reads existing scores from the sample's stats and makes no model calls.
Scores outside 0.2-1.0 are treated as failed calls and left out. The result is stored in
the 'llm_judge_verdict' field of the sample's meta with four values: 'score' is the
combined score, or 0.0 without a conclusion; 'status' is 'agreed', 'disagreed' or
'insufficient'; 'num_valid' is the number of valid scores; 'spread' is the highest valid
score minus the lowest one.

汇总多个 LLM 裁判的分数，并标出意见有分歧的样本。

该算子从样本的 stats 中读取已有分数，不调用模型。0.2-1.0 以外的分数视为调用失败，不参与汇总。结果存入样本 meta 的 `llm_judge_verdict` 字段，包含四个值：`score` 是汇总分，没有结论时为 0.0；`status` 为 `agreed`、`disagreed` 或 `insufficient`；`num_valid` 是有效分数的个数；`spread` 是有效分数的最高分减最低分。

Type 算子类型: **mapper**

Tags 标签: cpu

## 🔧 Parameter Configuration 参数配置
| name 参数名 | type 类型 | default 默认值 | desc 说明 |
|--------|------|--------|------|
| `score_keys` | List[str] | `[]` | Stats keys of the scores to combine. At least two different keys are required. |
| `strategy` | str | `'mean'` | How to combine the scores. 'mean' and 'median' mark a disagreement when the spread reaches disagreement_threshold. 'majority' lets each judge vote on whether the score reaches pass_score, uses the mean score of the winning side, and marks a disagreement only when the votes are tied. |
| `disagreement_threshold` | float | `0.4` | The spread from which judges disagree. The default 0.4 is two points on the 1-5 scale. Not used by 'majority'. |
| `min_valid` | int | `2` | The minimum number of valid scores. With fewer, the status is 'insufficient'. |
| `pass_score` | Optional[float] | `None` | The score from which a vote counts as a pass. Required by 'majority'. |
| `overwrite` | bool | `False` | Whether to replace an existing verdict. |
| `args` |  | `''` | extra args |
| `kwargs` |  | `''` | extra args |

## 🔗 related links 相关链接
- [source code 源代码](../../../data_juicer/ops/mapper/llm_judge_aggregate_mapper.py)
- [unit test 单元测试](../../../tests/ops/mapper/test_llm_judge_mappers.py)
- [Return operator list 返回算子列表](../../Operators.md)
