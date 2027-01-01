from bisect import bisect_right
from math import isfinite

from datasets import List, Value

from ..base_op import OPERATORS, Mapper

OP_NAME = "robot_episode_alignment_mapper"


def _timestamp(value, field):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
        raise ValueError(f"{field} must be a finite number, got {value!r}")
    return value


def _record_features(list_feature):
    # An episode column with only empty streams has no record features yet.
    record = getattr(list_feature, "feature", None)
    return record if isinstance(record, dict) else {}


class _ObservationStream:
    def __init__(self, records, value_key, field):
        entries = [(_timestamp(record["timestamp_ms"], field), record[value_key]) for record in records]
        entries.sort(key=lambda entry: entry[0])
        self.timestamps = [timestamp for timestamp, _ in entries]
        self.values = [value for _, value in entries]
        self.value_key = value_key

    def match(self, timestamp, max_delay_ms):
        index = bisect_right(self.timestamps, timestamp) - 1
        if index >= 0 and self.values[index] is not None:
            delay = timestamp - self.timestamps[index]
            if delay <= max_delay_ms:
                return {
                    self.value_key: self.values[index],
                    "timestamp_ms": self.timestamps[index],
                    "delay_ms": delay,
                    "valid": True,
                }
        return {self.value_key: None, "timestamp_ms": None, "delay_ms": None, "valid": False}


@OPERATORS.register_module(OP_NAME)
class RobotEpisodeAlignmentMapper(Mapper):
    """Align timestamped robot observations to the actions of an episode.

    The input episode contains ``actions`` and ``states`` lists of records
    with ``timestamp_ms`` and an ``action`` or ``state`` payload, respectively.
    ``cameras`` is a list of streams with unique string ``name`` values. Each
    stream has a ``frames`` list with ``timestamp_ms`` and the original integer
    ``frame_index``. All timestamps must share a time base and use milliseconds.

    Each output step preserves the action timestamp, payload, and input
    order. It includes a ``state`` match and a ``cameras`` list of named
    matches in input camera order. Each match contains the original payload
    or frame index, its timestamp, the delay from observation to action, and
    a ``valid`` mask. The latest observation at or before the action is used
    when its delay is within tolerance, inclusive. Equal timestamps within a
    stream prefer the last input record. A null state or frame index in the
    selected record counts as a missing match, with null values and a false
    validity mask.
    """

    _requires_shared_arrow_schema = True

    def __init__(self, episode_field: str = "episode", steps_field: str = "steps", max_delay_ms: float = 50, **kwargs):
        """Configure the episode-to-steps mapping.

        :param episode_field: Top-level sample field containing the timestamped episode.
        :param steps_field: Top-level sample field to receive the aligned steps.
        :param max_delay_ms: Maximum time in milliseconds from an observation to its action.
        """
        super().__init__(**kwargs)
        if _timestamp(max_delay_ms, "max_delay_ms") < 0:
            raise ValueError("max_delay_ms must be non-negative")
        self.episode_field = episode_field
        self.steps_field = steps_field
        self.max_delay_ms = max_delay_ms

    def _get_output_features(self, input_features):
        episode = input_features[self.episode_field]
        actions = _record_features(episode["actions"])
        states = _record_features(episode["states"])
        cameras = _record_features(episode["cameras"])
        frames = _record_features(cameras.get("frames"))
        state = states.get("state", Value("null"))
        if isinstance(state, List) and state.length >= 0:
            # Parquet cannot read a null entry in this nested fixed-size list.
            state = List(state.feature)
        match = {"delay_ms": Value("float64"), "valid": Value("bool")}
        steps = List(
            {
                "timestamp_ms": actions.get("timestamp_ms", Value("float64")),
                "action": actions.get("action", Value("null")),
                "state": {
                    "state": state,
                    "timestamp_ms": states.get("timestamp_ms", Value("float64")),
                    **match,
                },
                "cameras": List(
                    {
                        "name": Value("string"),
                        "frame_index": frames.get("frame_index", Value("int64")),
                        "timestamp_ms": frames.get("timestamp_ms", Value("float64")),
                        **match,
                    }
                ),
            }
        )
        return {self.steps_field: steps}

    def process_single(self, sample):
        episode = sample[self.episode_field]
        states = _ObservationStream(episode["states"], "state", "states timestamp_ms")
        cameras = {}
        for camera in episode["cameras"]:
            name = camera["name"]
            if name in cameras:
                raise ValueError(f"Duplicate camera name: {name!r}")
            cameras[name] = _ObservationStream(camera["frames"], "frame_index", f"camera {name!r} timestamp_ms")

        steps = []
        for action in episode["actions"]:
            timestamp = _timestamp(action["timestamp_ms"], "actions timestamp_ms")
            steps.append(
                {
                    "timestamp_ms": timestamp,
                    "action": action["action"],
                    "state": states.match(timestamp, self.max_delay_ms),
                    "cameras": [
                        {"name": name, **stream.match(timestamp, self.max_delay_ms)} for name, stream in cameras.items()
                    ],
                }
            )
        sample[self.steps_field] = steps
        return sample
