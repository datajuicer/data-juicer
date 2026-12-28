from unittest.mock import patch

import pytest

from data_juicer.ops.filter.instruction_following_difficulty_filter import (
    InstructionFollowingDifficultyFilter,
)
from data_juicer.ops.filter.llm_perplexity_filter import LLMPerplexityFilter
from data_juicer.utils.constant import Fields


@pytest.mark.parametrize("operator, calls", [(LLMPerplexityFilter, 1), (InstructionFollowingDifficultyFilter, 2)])
@pytest.mark.parametrize("rank", [0, 2])
def test_worker_rank_is_not_a_demonstration(operator, calls, rank):
    op = operator()
    received = []

    def loss(example, pre_example=None, rank=None):
        received.append((pre_example, rank))
        return 1.0

    with patch.object(op, "_loss", side_effect=loss):
        op.compute_stats_single({"text": "A short response", Fields.stats: {}}, rank=rank)

    assert received == [(None, rank)] * calls
