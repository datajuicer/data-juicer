from itertools import takewhile

from ..base_op import OPERATORS, Mapper

OP_NAME = "agent_trajectory_trim_mapper"


@OPERATORS.register_module(OP_NAME)
class AgentTrajectoryTrimMapper(Mapper):
    """Keep the complete turns at the start of an agent trajectory.

    Use the turns produced by agent_trace_to_trajectory_mapper. The first
    incomplete turn and everything after it are removed from the messages, so
    every remaining response keeps its original context. The trajectory is
    updated to match. A trace stays unchanged and incomplete if its first turn
    is incomplete or if tool events occur before the first user message.
    """

    def __init__(self, messages_field: str = "messages", trajectory_field: str = "trajectory", **kwargs):
        """
        :param messages_field: Ordered source messages, replaced by the messages of the kept turns.
        :param trajectory_field: Trajectory produced by agent_trace_to_trajectory_mapper from the same messages.
        """
        super().__init__(**kwargs)
        if not all(isinstance(key, str) and key.strip() for key in (messages_field, trajectory_field)):
            raise ValueError("Choose non-empty message and trajectory field names")
        if messages_field == trajectory_field:
            raise ValueError("messages_field and trajectory_field must differ")
        self.messages_field = messages_field
        self.trajectory_field = trajectory_field

    def _get_output_features(self, input_features):
        return {
            field: input_features[field]
            for field in (self.messages_field, self.trajectory_field)
            if field in input_features
        }

    def process_single(self, sample):
        messages = sample[self.messages_field] or []
        trajectory = sample[self.trajectory_field] or {}
        turns = trajectory.get("turns") or []
        kept = list(takewhile(lambda turn: turn["complete"], turns))
        if not kept or len(kept) == len(turns):
            return sample
        # Tool events before the first user message are only included in the trace totals.
        turn_calls = sum(len(turn["tool_calls"]) for turn in turns)
        turn_orphans = sum(turn["orphan_result_count"] for turn in turns)
        if (trajectory["tool_call_count"], trajectory["orphan_result_count"]) != (turn_calls, turn_orphans):
            return sample

        for turn, following in zip(kept, turns[1:]):
            start = turn.get("user_message_index")
            end = turn.get("response_message_index")
            if (
                type(start) is not int
                or type(end) is not int
                or not 0 <= start < end < len(messages) - 1
                or messages[start]["role"] != "user"
                or messages[end]["role"] != "assistant"
                or following.get("user_message_index") != end + 1
                or messages[end + 1]["role"] != "user"
            ):
                raise ValueError("The trajectory does not match the messages")
        stop = turns[len(kept)]["user_message_index"]
        call_count = sum(len(turn["tool_calls"]) for turn in kept)
        sample[self.messages_field] = messages[:stop]
        sample[self.trajectory_field] = {
            "turns": kept,
            "tool_call_count": call_count,
            "paired_call_count": call_count,
            "orphan_result_count": 0,
            "pairing_rate": 1.0 if call_count else None,
            "complete": True,
        }
        return sample
