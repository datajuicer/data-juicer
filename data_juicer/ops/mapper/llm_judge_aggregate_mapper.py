from statistics import mean, median
from typing import List, Optional

from data_juicer.ops.base_op import OPERATORS, TAGGING_OPS, Mapper
from data_juicer.utils.constant import Fields, MetaKeys

OP_NAME = "llm_judge_aggregate_mapper"

AGREED = "agreed"
DISAGREED = "disagreed"
INSUFFICIENT = "insufficient"
ARBITRATED = "arbitrated"

# LLM score filters divide 1-5 scores by 5 and store 0.0 when a call fails.
MIN_VALID_SCORE = 0.2
MAX_VALID_SCORE = 1.0
EPS = 1e-6


def is_valid_score(score):
    """Whether a score comes from a usable judge reply rather than a failed call."""
    return score is not None and MIN_VALID_SCORE - EPS <= score <= MAX_VALID_SCORE + EPS


@TAGGING_OPS.register_module(OP_NAME)
@OPERATORS.register_module(OP_NAME)
class LLMJudgeAggregateMapper(Mapper):
    """Combine scores from several LLM judges and mark samples where they disagree.

    This operator reads existing scores from the sample's stats and makes no model calls.
    Scores outside 0.2-1.0 are treated as failed calls and left out. The result is stored in
    the 'llm_judge_verdict' field of the sample's meta with four values: 'score' is the
    combined score, or 0.0 without a conclusion; 'status' is 'agreed', 'disagreed' or
    'insufficient'; 'num_valid' is the number of valid scores; 'spread' is the highest valid
    score minus the lowest one."""

    def __init__(
        self,
        score_keys: List[str] = [],
        strategy: str = "mean",
        disagreement_threshold: float = 0.4,
        min_valid: int = 2,
        pass_score: Optional[float] = None,
        overwrite: bool = False,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param score_keys: Stats keys of the scores to combine. At least two
            different keys are required.
        :param strategy: How to combine the scores. 'mean' and 'median' mark a
            disagreement when the spread reaches disagreement_threshold.
            'majority' lets each judge vote on whether the score reaches
            pass_score, uses the mean score of the winning side, and marks a
            disagreement only when the votes are tied.
        :param disagreement_threshold: The spread from which judges disagree.
            The default 0.4 is two points on the 1-5 scale. Not used by
            'majority'.
        :param min_valid: The minimum number of valid scores. With fewer, the
            status is 'insufficient'.
        :param pass_score: The score from which a vote counts as a pass.
            Required by 'majority'.
        :param overwrite: Whether to replace an existing verdict.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        if len(set(score_keys)) < 2 or len(set(score_keys)) != len(score_keys):
            raise ValueError(f"score_keys must contain at least two different keys, but got {score_keys}.")
        if strategy not in ("mean", "median", "majority"):
            raise ValueError(f"strategy must be 'mean', 'median' or 'majority', but got {strategy!r}.")
        if strategy == "majority" and pass_score is None:
            raise ValueError("pass_score is required when strategy is 'majority'.")
        if disagreement_threshold <= 0:
            raise ValueError(f"disagreement_threshold must be positive, but got {disagreement_threshold}.")
        if not 2 <= min_valid <= len(score_keys):
            raise ValueError(f"min_valid must be between 2 and the number of score_keys, but got {min_valid}.")

        self.score_keys = score_keys
        self.strategy = strategy
        self.disagreement_threshold = disagreement_threshold
        self.min_valid = min_valid
        self.pass_score = pass_score
        self.overwrite = overwrite

    def _combine(self, scores, spread):
        """Return the combined score, or None if the judges disagree."""
        if self.strategy == "majority":
            passed = [s for s in scores if s >= self.pass_score - EPS]
            failed = [s for s in scores if s < self.pass_score - EPS]
            if len(passed) == len(failed):
                return None
            return mean(max(passed, failed, key=len))
        # tolerate float errors, such as 0.6 - 0.2 < 0.4
        if spread >= self.disagreement_threshold - EPS:
            return None
        return mean(scores) if self.strategy == "mean" else median(scores)

    def process_single(self, sample):
        if sample[Fields.meta].get(MetaKeys.llm_judge_verdict) and not self.overwrite:
            return sample

        stats = sample.get(Fields.stats) or {}
        missing = [key for key in self.score_keys if key not in stats]
        if missing:
            raise KeyError(f"{OP_NAME} cannot find {missing} in stats. Run the score filters before this operator.")

        scores = [stats[key] for key in self.score_keys if is_valid_score(stats[key])]
        spread = max(scores) - min(scores) if scores else 0.0
        score = None
        if len(scores) < self.min_valid:
            status = INSUFFICIENT
        else:
            score = self._combine(scores, spread)
            status = DISAGREED if score is None else AGREED

        sample[Fields.meta][MetaKeys.llm_judge_verdict] = {
            "score": 0.0 if score is None else float(score),
            "status": status,
            "num_valid": len(scores),
            "spread": float(spread),
        }
        return sample
