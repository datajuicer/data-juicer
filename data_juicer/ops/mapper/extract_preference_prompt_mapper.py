import re
from itertools import takewhile

from datasets import Value

from data_juicer.ops.base_op import OPERATORS, Mapper

OP_NAME = "extract_preference_prompt_mapper"

ASSISTANT_PREFIX = "\n\nAssistant:"
TURN_START = re.compile(r"(?=\n\n(?:Human|Assistant):)")


def _drop_nulls(value):
    """Remove the null fields that Arrow adds to messages with different keys."""
    if isinstance(value, dict):
        return {key: _drop_nulls(item) for key, item in value.items() if item is not None}
    if isinstance(value, list):
        return [_drop_nulls(item) for item in value]
    return value


def _parse(conversation):
    """Return the turns and their roles, or None if this is not a conversation."""
    if isinstance(conversation, str):
        head, *turns = TURN_START.split(conversation)
        roles = ["assistant" if turn.startswith(ASSISTANT_PREFIX) else "user" for turn in turns]
        return (turns, roles) if turns and not head else None
    if not isinstance(conversation, list) or not all(isinstance(message, dict) for message in conversation):
        return None
    turns = [_drop_nulls(message) for message in conversation]
    roles = [turn.get("role") for turn in turns]
    return (turns, roles) if turns and all(isinstance(role, str) for role in roles) else None


def _is_blank(turn):
    if isinstance(turn, str):
        return not turn.partition(":")[2].strip()
    content = turn.get("content")
    has_content = content.strip() if isinstance(content, str) else content
    return not (has_content or turn.get("tool_calls") or turn.get("function_call"))


def _find_split(chosen, rejected):
    """Return the length of the shared prompt and the pair status. The length is None if there is no valid split."""
    if type(chosen) is not type(rejected):
        return None, "invalid"
    chosen_parsed, rejected_parsed = _parse(chosen), _parse(rejected)
    if chosen_parsed is None or rejected_parsed is None:
        return None, "invalid"
    (chosen_turns, chosen_roles), (rejected_turns, rejected_roles) = chosen_parsed, rejected_parsed
    if chosen_turns == rejected_turns:
        return None, "identical"

    shared = sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(chosen_turns, rejected_turns)))
    if any(role != "assistant" for roles in (chosen_roles, rejected_roles) for role in roles[shared : shared + 1]):
        return None, "context_mismatch"
    # Assistant messages right before the first difference belong to both completions, not to the prompt.
    while shared and chosen_roles[shared - 1] == "assistant":
        shared -= 1
    if "user" not in chosen_roles[:shared]:
        return None, "no_prompt"

    status = "ok"
    for turns, roles in (
        (chosen_turns[shared:], chosen_roles[shared:]),
        (rejected_turns[shared:], rejected_roles[shared:]),
    ):
        if all(_is_blank(turn) for turn, role in zip(turns, roles) if role == "assistant"):
            return None, "empty_response"
        if any(role != "assistant" for role in roles):
            status = "multi_turn"
    if isinstance(chosen, str):
        return sum(map(len, chosen_turns[:shared])) + len(ASSISTANT_PREFIX), status
    return shared, status


@OPERATORS.register_module(OP_NAME)
class ExtractPreferencePromptMapper(Mapper):
    """Split preference pairs stored as two full conversations into a prompt and two completions.

    Preference datasets often repeat the prompt in both the chosen and the rejected
    conversation. This operator finds the turns that both conversations share, moves them to
    the prompt field, and keeps only the responses in the chosen and rejected fields. It
    supports lists of messages with `role` and `content`, and text transcripts that mark turns
    with `\\n\\nHuman:` and `\\n\\nAssistant:`. Turns are compared as a whole, so responses that
    start with the same words are not cut. The prompt followed by a completion always equals
    the original conversation. Each row also gets a status. Rows that have no valid split keep
    their original conversations and a null prompt."""

    def __init__(
        self,
        prompt_key: str = "prompt",
        chosen_key: str = "chosen",
        rejected_key: str = "rejected",
        status_key: str = "preference_status",
        overwrite_prompt: bool = False,
        **kwargs,
    ):
        """
        Initialization method.

        :param prompt_key: Field to store the shared prompt.
        :param chosen_key: Field with the preferred conversation. It is replaced by the
            preferred completion.
        :param rejected_key: Field with the other conversation. It is replaced by the other
            completion.
        :param status_key: Field to store the pair status, which is one of 'ok',
            'multi_turn', 'identical', 'context_mismatch', 'no_prompt', 'empty_response'
            and 'invalid'. Only 'ok' and 'multi_turn' rows are split.
        :param overwrite_prompt: Whether to replace an existing prompt field. If it's False,
            an existing prompt field raises an error.
        :param kwargs: Extra keyword arguments.
        """
        super().__init__(**kwargs)
        if len({prompt_key, chosen_key, rejected_key, status_key}) != 4:
            raise ValueError("prompt_key, chosen_key, rejected_key and status_key must differ")
        self.prompt_key = prompt_key
        self.chosen_key = chosen_key
        self.rejected_key = rejected_key
        self.status_key = status_key
        self.overwrite_prompt = overwrite_prompt

    def _check_prompt(self, fields):
        if self.prompt_key in fields and not self.overwrite_prompt:
            raise ValueError(
                f"The dataset already has a '{self.prompt_key}' field. "
                "Choose another prompt_key or set overwrite_prompt to True."
            )

    def _get_output_features(self, input_features):
        self._check_prompt(input_features)
        return {self.prompt_key: input_features[self.chosen_key], self.status_key: Value("string")}

    def process_single(self, sample):
        self._check_prompt(sample)
        chosen, rejected = sample[self.chosen_key], sample[self.rejected_key]
        length, status = _find_split(chosen, rejected)
        sample[self.prompt_key] = None
        sample[self.status_key] = status
        if length is not None:
            sample[self.prompt_key] = chosen[:length]
            sample[self.chosen_key] = chosen[length:]
            sample[self.rejected_key] = rejected[length:]
        return sample
