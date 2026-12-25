from collections import Counter, defaultdict

from datasets import List, Value

from ..base_op import OPERATORS, Mapper

OP_NAME = "agent_trace_to_trajectory_mapper"


def _call_id(value):
    return value if isinstance(value, str) and value.strip() else None


def _assemble_turn(messages, start, stop):
    calls = []
    results_by_id = defaultdict(list)
    result_count = 0
    for message_index in range(start + 1, stop):
        message = messages[message_index]
        if message["role"] == "assistant":
            for call_index, call in enumerate(message.get("tool_calls") or []):
                calls.append(
                    {
                        "id": _call_id(call.get("id")),
                        "name": _call_id((call.get("function") or {}).get("name")),
                        "call_message_index": message_index,
                        "call_index": call_index,
                        "result_message_index": None,
                    }
                )
        elif message["role"] == "tool":
            result_count += 1
            if result_id := _call_id(message.get("tool_call_id")):
                results_by_id[result_id].append(message_index)

    id_counts = Counter(call["id"] for call in calls)
    paired = 0
    for call in calls:
        call_id = call["id"]
        results = results_by_id.get(call_id, [])
        if call_id and call["name"] and id_counts[call_id] == 1 and len(results) == 1:
            if results[0] > call["call_message_index"]:
                call["result_message_index"] = results[0]
                paired += 1

    last = messages[stop - 1]
    content = last.get("content")
    if isinstance(content, str):
        content = content.strip()
    has_response = last["role"] == "assistant" and not last.get("tool_calls") and bool(content)
    orphaned = result_count - paired
    return {
        "user_message_index": start,
        "response_message_index": stop - 1 if has_response else None,
        "tool_calls": calls,
        "orphan_result_count": orphaned,
        "complete": has_response and paired == len(calls) and orphaned == 0,
    }, paired


@OPERATORS.register_module(OP_NAME)
class AgentTraceToTrajectoryMapper(Mapper):
    """Reconstruct agent turns and pair tool calls with their results.

    Each input row contains an ordered list of OpenAI-style messages. A user
    message starts a turn. Tool results pair only with a unique call ID in
    that turn and must occur after the call. Output indices refer to the
    original messages, preserving the original arguments and result payloads.
    """

    def __init__(self, messages_field: str = "messages", trajectory_field: str = "trajectory", **kwargs):
        """Configure the input message field and output trajectory field.

        :param messages_field: Top-level field containing the ordered messages.
        :param trajectory_field: Top-level field for reconstructed turns and pairing statistics.
        """
        super().__init__(**kwargs)
        if messages_field == trajectory_field:
            raise ValueError("messages_field and trajectory_field must differ")
        self.messages_field = messages_field
        self.trajectory_field = trajectory_field

    def _get_output_features(self, input_features):
        index = Value("int64")
        calls = List(
            {
                "id": Value("string"),
                "name": Value("string"),
                "call_message_index": index,
                "call_index": index,
                "result_message_index": index,
            }
        )
        return {
            self.trajectory_field: {
                "turns": List(
                    {
                        "user_message_index": index,
                        "response_message_index": index,
                        "tool_calls": calls,
                        "orphan_result_count": index,
                        "complete": Value("bool"),
                    }
                ),
                "tool_call_count": index,
                "paired_call_count": index,
                "orphan_result_count": index,
                "pairing_rate": Value("float64"),
                "complete": Value("bool"),
            }
        }

    def process_single(self, sample):
        messages = sample[self.messages_field] or []
        starts = [index for index, message in enumerate(messages) if message["role"] == "user"]
        boundaries = starts + [len(messages)]
        prefix = messages[: boundaries[0]]
        call_count = sum(len(message.get("tool_calls") or []) for message in prefix if message["role"] == "assistant")
        orphaned = sum(message["role"] == "tool" for message in prefix)
        turns, paired = [], 0
        for start, stop in zip(boundaries, boundaries[1:]):
            turn, turn_paired = _assemble_turn(messages, start, stop)
            turns.append(turn)
            call_count += len(turn["tool_calls"])
            paired += turn_paired
            orphaned += turn["orphan_result_count"]

        sample[self.trajectory_field] = {
            "turns": turns,
            "tool_call_count": call_count,
            "paired_call_count": paired,
            "orphan_result_count": orphaned,
            "pairing_rate": paired / call_count if call_count else None,
            "complete": bool(turns)
            and call_count == paired
            and orphaned == 0
            and all(turn["complete"] for turn in turns),
        }
        return sample
