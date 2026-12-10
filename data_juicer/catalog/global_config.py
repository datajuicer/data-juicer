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


def groups():
    """List the areas of a recipe in declaration order."""
    return [*_groups()]


def list(group=None):
    """List exact configuration field names, optionally within one group."""
    selected = _groups().values() if group is None else [_groups()[group]]
    return sorted(key for fields in selected for key in fields)


def describe(key):
    """Describe a field, nested section, or option key returned by its parent."""
    for group, fields in _groups().items():
        if key not in fields:
            continue
        action = fields[key]
        field = {"key": key, "group": group, **describe_action(action)}
        if hasattr(action, "option_source"):
            suffix, provider = action.option_source
            field.update(option_keys=[key + suffix], options=sorted(provider()))
        if key == "fusion_strategy":
            from data_juicer.ops.op_fusion import FUSION_STRATEGIES

            field["options"] = sorted(FUSION_STRATEGIES)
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
