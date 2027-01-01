"""Read optional fields shared by the post-tuning dialogue exporters."""


def dialogue_fields(sample, *, require_answers=True):
    if not isinstance(sample, dict):
        raise ValueError("Sample must be a dict")
    for key in ("system", "instruction", "query", "response"):
        value = sample.get(key)
        if value is not None and not isinstance(value, str):
            raise ValueError(f"'{key}' must be a string or None")

    history = sample.get("history")
    if history is None:
        history = []
    if not isinstance(history, (list, tuple)):
        raise ValueError("'history' must be a list or None")
    for i, turn in enumerate(history):
        if not isinstance(turn, (list, tuple)) or len(turn) != 2:
            raise ValueError(f"History turn {i} must be a [query, response] pair")
        if any(value is not None and not isinstance(value, str) for value in turn):
            raise ValueError(f"History turn {i} must contain strings or None")
        if require_answers and not turn[1]:
            raise ValueError(f"History turn {i} must have a non-empty response")
    return sample.get("query"), sample.get("response"), history


def extra_fields(sample, excluded):
    """Keep scalar metadata such as id=0 and verified=False."""
    return {
        key: value
        for key, value in sample.items()
        if key not in excluded and (value or isinstance(value, (int, float)))
    }
