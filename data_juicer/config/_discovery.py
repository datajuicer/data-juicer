"""Discover global recipe fields. Option keys returned by describe are queryable."""

from functools import lru_cache

from data_juicer.utils.parameter_description import describe_action


@lru_cache(maxsize=1)
def _groups():
    from data_juicer.config.config import RECIPE_GROUPS, build_base_parser

    parser = build_base_parser()
    return {
        group.title: {action.dest: action for action in group._group_actions}
        for group in parser._action_groups
        if group.title in RECIPE_GROUPS
    }


def list(group: str | None = None) -> list[str]:
    """List exact recipe field names. See overview("config") for groups."""
    selected = _groups().values() if group is None else [_groups()[group]]
    return sorted(key for fields in selected for key in fields)


def describe(key: str) -> dict[str, object]:
    """Describe a field, nested section, or option key returned by its parent."""
    for group, fields in _groups().items():
        if key not in fields:
            continue
        action = fields[key]
        field = {"key": key, "group": group, "cli_flags": [*action.option_strings], **describe_action(action)}
        if hasattr(action, "option_source"):
            suffix, provider = action.option_source
            options = provider()
            field["options"] = sorted(options)
            if suffix:
                field["option_keys"] = [key + suffix]
            elif isinstance(options, dict):
                field["details"] = options
        if key == "dataset":
            field["example"] = {"dataset": {"configs": [{"type": "local", "path": "input.jsonl"}]}}
        elif key == "process":
            field["example"] = {"process": [{"text_length_filter": {"min_len": 100}}]}
        return field

    for fields in _groups().values():
        for parent, action in fields.items():
            if hasattr(action, "option_source"):
                suffix, provider = action.option_source
                if key == parent + suffix:
                    return {"key": key, "parent": parent, "options": provider()}

    children = [name for name in list() if name.startswith(key + ".")]
    if children:
        return {
            "key": key,
            "fields": children,
            "option_keys": [name for name in children if "options" in describe(name)],
        }
    raise KeyError(key)
