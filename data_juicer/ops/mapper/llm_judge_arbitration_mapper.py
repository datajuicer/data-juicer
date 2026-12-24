from typing import Dict, List, Optional

from pydantic import PositiveInt

from data_juicer.ops.base_op import OPERATORS, TAGGING_OPS, Mapper
from data_juicer.ops.mapper.llm_judge_aggregate_mapper import (
    ARBITRATED,
    DISAGREED,
    is_valid_score,
)
from data_juicer.utils.constant import Fields, MetaKeys

OP_NAME = "llm_judge_arbitration_mapper"


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
class LLMJudgeArbitrationMapper(Mapper):
    """Ask another LLM judge to score only the samples on which earlier judges disagreed.

    This operator runs after llm_judge_aggregate_mapper and calls the model only when the
    status of 'llm_judge_verdict' in the sample's meta is 'disagreed'. The judge scores the
    sample with the prompt of an existing LLM score filter and does not see the earlier
    scores. On success, the new score is stored and the status becomes 'arbitrated'. If the
    call fails, the verdict stays 'disagreed'."""

    def __init__(
        self,
        api_model: str = "gpt-4o",
        score_filter: str = "llm_quality_score_filter",
        *,
        api_endpoint: Optional[str] = None,
        response_path: Optional[str] = None,
        input_keys: List[str] = ["text"],
        field_names: List[str] = ["Text"],
        system_prompt: Optional[str] = None,
        input_template: Optional[str] = None,
        field_template: Optional[str] = None,
        try_num: PositiveInt = 3,
        model_params: Dict = {},
        sampling_params: Dict = {},
        dim_required_keys: Optional[List[str]] = None,
        **kwargs,
    ):
        """
        Initialization method.

        :param api_model: API model name.
        :param score_filter: The LLM score filter whose prompt and scoring
            dimensions are used. It should be the filter that the earlier
            judges used: 'llm_analysis_filter', 'llm_quality_score_filter' or
            'llm_difficulty_score_filter'.
        :param api_endpoint: URL endpoint for the API.
        :param response_path: Path to extract content from the API response.
            Defaults to 'choices.0.message.content'.
        :param input_keys: Keys of the sample to show to the judge.
        :param field_names: Corresponding field names for input keys.
        :param system_prompt: System prompt that replaces the one of
            score_filter.
        :param input_template: Template for building the model input.
        :param field_template: Template for each field in the prompt.
        :param try_num: The number of retry attempts when there is an API
            call error or output parsing error.
        :param model_params: Parameters for initializing the API model.
        :param sampling_params: Extra parameters passed to the API call.
            e.g {'temperature': 0.9, 'top_p': 0.95}
        :param dim_required_keys: Scoring dimensions that replace the ones of
            score_filter.
        :param kwargs: Extra keyword arguments.
        """
        super().__init__(**kwargs)
        from data_juicer.ops.filter import (
            LLMAnalysisFilter,
            LLMDifficultyScoreFilter,
            LLMQualityScoreFilter,
        )

        filters = {
            "llm_analysis_filter": LLMAnalysisFilter,
            "llm_quality_score_filter": LLMQualityScoreFilter,
            "llm_difficulty_score_filter": LLMDifficultyScoreFilter,
        }
        if score_filter not in filters:
            raise ValueError(f"score_filter must be one of {sorted(filters)}, but got {score_filter!r}.")

        # reuse the prompt, retry and parsing logic of the score filter
        self.judge = filters[score_filter](
            api_or_hf_model=api_model,
            api_endpoint=api_endpoint,
            response_path=response_path,
            input_keys=input_keys,
            field_names=field_names,
            system_prompt=system_prompt,
            input_template=input_template,
            field_template=field_template,
            try_num=try_num,
            model_params=model_params,
            sampling_params=sampling_params,
            dim_required_keys=dim_required_keys,
        )

    def process_single(self, sample, rank=None):
        verdict = sample[Fields.meta].get(MetaKeys.llm_judge_verdict)
        if not verdict:
            raise KeyError(f"{OP_NAME} cannot find a verdict in meta. Run llm_judge_aggregate_mapper first.")
        if verdict["status"] != DISAGREED:
            return sample

        score, _, _ = self.judge.generate_llm_analysis(sample, rank)
        if is_valid_score(score):
            sample[Fields.meta][MetaKeys.llm_judge_verdict] = {**verdict, "score": float(score), "status": ARBITRATED}
        return sample
