from math import isfinite

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("agent_tool_latency_mapper")
class AgentToolLatencyMapper(Mapper):
    """Measure tool call latency from paired agent trajectory events.

    Use call and result message indices produced by the trajectory mapper.
    Timestamps are milliseconds on one shared clock. Missing, non-finite,
    or backwards timestamps produce null latencies and are counted.
    """

    def __init__(
        self,
        messages_field: str = "messages",
        trajectory_field: str = "trajectory",
        timestamp_key: str = "timestamp_ms",
        output_field: str = "tool_latency",
        **kwargs,
    ):
        """
        :param messages_field: Ordered source messages.
        :param trajectory_field: Paired trajectory produced by agent_trace_to_trajectory_mapper.
        :param timestamp_key: Millisecond timestamp key in each message.
        :param output_field: Field containing per-call latency and summary counts.
        """
        super().__init__(**kwargs)
        if len({messages_field, trajectory_field, output_field}) != 3:
            raise ValueError("Input and output fields must be distinct")
        self.messages_field = messages_field
        self.trajectory_field = trajectory_field
        self.timestamp_key = timestamp_key
        self.output_field = output_field

    def _get_output_features(self, input_features):
        index, duration = Value("int64"), Value("float64")
        return {
            self.output_field: {
                "calls": List(
                    {
                        "turn_index": index,
                        "call_message_index": index,
                        "call_index": index,
                        "result_message_index": index,
                        "latency_ms": duration,
                    }
                ),
                "valid_count": index,
                "missing_count": index,
                "mean_latency_ms": duration,
            }
        }

    def process_single(self, sample):
        messages = sample[self.messages_field] or []
        trajectory = sample[self.trajectory_field] or {}
        records = []
        valid = []
        for turn_index, turn in enumerate(trajectory.get("turns") or []):
            for call in turn["tool_calls"]:
                start_index, result_index = call["call_message_index"], call["result_message_index"]
                if type(start_index) is not int or not 0 <= start_index < len(messages):
                    raise ValueError("Invalid call message index")
                latency = None
                if result_index is not None:
                    if type(result_index) is not int or not start_index < result_index < len(messages):
                        raise ValueError("Invalid result message index")
                    start = messages[start_index].get(self.timestamp_key)
                    end = messages[result_index].get(self.timestamp_key)
                    if all(type(t) in (int, float) and isfinite(t) for t in (start, end)) and end >= start:
                        latency = end - start
                        if isfinite(latency):
                            valid.append(latency)
                        else:
                            latency = None
                records.append(
                    {
                        "turn_index": turn_index,
                        "call_message_index": start_index,
                        "call_index": call["call_index"],
                        "result_message_index": result_index,
                        "latency_ms": latency,
                    }
                )
        sample[self.output_field] = {
            "calls": records,
            "valid_count": len(valid),
            "missing_count": len(records) - len(valid),
            "mean_latency_ms": sum(valid) / len(valid) if valid else None,
        }
        return sample
