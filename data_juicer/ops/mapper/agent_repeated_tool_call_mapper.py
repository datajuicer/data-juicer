import json

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("agent_repeated_tool_call_mapper")
class AgentRepeatedToolCallMapper(Mapper):
    """Locate repeated tool requests within individual agent turns.

    Group calls by tool name and JSON object arguments within each turn from agent_trace_to_trajectory_mapper.
    """

    def __init__(
        self,
        messages_field: str = "messages",
        trajectory_field: str = "trajectory",
        output_field: str = "repeated_tool_calls",
        **kwargs,
    ):
        """
        :param messages_field: Original assistant messages with function arguments.
        :param trajectory_field: Turns from agent_trace_to_trajectory_mapper.
        :param output_field: Source coordinates of repeats and their first calls.
        """
        super().__init__(**kwargs)
        fields = [messages_field, trajectory_field, output_field]
        if any(not isinstance(field, str) or not field.strip() for field in fields) or len(set(fields)) != len(fields):
            raise ValueError("Input and output fields must be nonempty and distinct")

        self.messages_field = messages_field
        self.trajectory_field = trajectory_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        return {
            self.output_field: List(
                {
                    key: Value("int64")
                    for key in (
                        "turn_index",
                        "first_message_index",
                        "first_call_index",
                        "call_message_index",
                        "call_index",
                    )
                }
            )
        }

    def process_single(self, sample):
        messages = sample[self.messages_field] or []
        repeats = []
        for turn_index, turn in enumerate((sample[self.trajectory_field] or {}).get("turns") or []):
            seen = {}
            for call in turn["tool_calls"]:
                message_index, index = call["call_message_index"], call["call_index"]
                if type(message_index) is not int or not 0 <= message_index < len(messages):
                    raise ValueError("Invalid call message index")
                calls = messages[message_index].get("tool_calls") or []
                if type(index) is not int or not 0 <= index < len(calls):
                    raise ValueError("Invalid tool call index")
                function = calls[index].get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments")
                if not isinstance(name, str) or not name.strip():
                    continue
                try:
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        continue
                    key = (name, json.dumps(arguments, sort_keys=True, allow_nan=False))
                except (TypeError, ValueError):
                    continue
                if key not in seen:
                    seen[key] = (message_index, index)
                    continue
                first_message, first_call = seen[key]
                repeats.append(
                    {
                        "turn_index": turn_index,
                        "first_message_index": first_message,
                        "first_call_index": first_call,
                        "call_message_index": message_index,
                        "call_index": index,
                    }
                )
        sample[self.output_field] = repeats
        return sample
