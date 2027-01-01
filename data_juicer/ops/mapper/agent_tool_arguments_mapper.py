import json

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


def _reject_constant(value):
    raise ValueError(value)


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _requirements(tools):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ValueError("Expected tools to be a list of declarations")
    requirements = {}
    for tool in tools:
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(function, dict):
            continue
        name = function.get("name")
        if not isinstance(name, str) or not name.strip() or name in requirements:
            raise ValueError("Function declarations need unique non-empty names")
        parameters = function.get("parameters")
        if parameters is not None and not isinstance(parameters, dict):
            raise ValueError("Expected an object for function parameters")
        required = (parameters or {}).get("required")
        if required is None:
            required = []
        if not isinstance(required, list) or not all(isinstance(key, str) for key in required):
            raise ValueError("Expected a list of string keys in required")
        requirements[name] = list(dict.fromkeys(required))
    return requirements


def _check(call, check_tools, requirements):
    function = call.get("function") if isinstance(call, dict) else None
    if not isinstance(function, dict):
        return "invalid_call", []
    name = function.get("name")
    if not isinstance(name, str) or not name.strip():
        return "invalid_call", []
    raw = function.get("arguments")
    if raw is None:
        return "missing_arguments", []
    if not isinstance(raw, str):
        return "not_string", []
    try:
        args = json.loads(raw, parse_constant=_reject_constant, object_pairs_hook=_unique_keys)
    except (ValueError, RecursionError):
        return "invalid_json", []
    if not isinstance(args, dict):
        return "not_object", []
    if check_tools:
        if requirements is None:
            return "missing_tools", []
        if name not in requirements:
            return "unknown_tool", []
        missing = [key for key in requirements[name] if key not in args]
        if missing:
            return "missing_required", missing
    return "ok", []


@OPERATORS.register_module("agent_tool_arguments_mapper")
class AgentToolArgumentsMapper(Mapper):
    """Audit function arguments in assistant tool calls without invoking tools.

    Check the raw JSON strings in OpenAI-style messages. Optionally compare
    function names and top-level required keys with per-row declarations.
    Retain message and call indices, but do not copy arguments into the report.
    """

    def __init__(
        self,
        messages_field: str = "messages",
        tools_field: str = "",
        output_field: str = "tool_arguments",
        **kwargs,
    ):
        """
        :param messages_field: Field containing ordered chat messages.
        :param tools_field: Optional list of function declarations in each row.
            Leave empty to check argument syntax only.
        :param output_field: Destination for call records and valid/invalid counts.
        """
        super().__init__(**kwargs)
        fields = (messages_field, tools_field, output_field)
        if not all(isinstance(key, str) and key.strip() for key in fields if key != ""):
            raise ValueError("Field names must be strings with non-whitespace characters")
        if not messages_field or not output_field or len(set(fields)) != 3:
            raise ValueError("Choose distinct input and output fields")
        self.messages_field = messages_field
        self.tools_field = tools_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        index = Value("int64")
        return {
            self.output_field: {
                "calls": List(
                    {
                        "message_index": index,
                        "call_index": index,
                        "status": Value("string"),
                        "missing_keys": List(Value("string")),
                    }
                ),
                "valid_count": index,
                "invalid_count": index,
            }
        }

    def process_single(self, sample):
        requirements = _requirements(sample.get(self.tools_field)) if self.tools_field else None
        records = []
        valid = 0
        for message_index, message in enumerate(sample[self.messages_field] or []):
            if not message or message.get("role") != "assistant":
                continue
            calls = message.get("tool_calls")
            if calls is None:
                continue
            if not isinstance(calls, list):
                raise ValueError("Expected tool_calls to be a list")
            for call_index, call in enumerate(calls):
                status, missing = _check(call, bool(self.tools_field), requirements)
                valid += status == "ok"
                records.append(
                    {
                        "message_index": message_index,
                        "call_index": call_index,
                        "status": status,
                        "missing_keys": missing,
                    }
                )
        sample[self.output_field] = {"calls": records, "valid_count": valid, "invalid_count": len(records) - valid}
        return sample
