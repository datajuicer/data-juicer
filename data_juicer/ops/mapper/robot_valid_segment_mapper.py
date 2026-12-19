from math import isfinite
from typing import List as TypingList
from typing import Optional

from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("robot_valid_segment_mapper")
class RobotValidSegmentMapper(Mapper):
    """Find contiguous robot episode segments with valid observations.

    Split on missing observations, non-increasing action times, or excessive
    timestamp gaps. Return half-open ranges of source step indices.
    """

    def __init__(
        self,
        steps_field: str = "steps",
        output_field: str = "valid_segments",
        max_gap_ms: float = 1000.0,
        min_steps: int = 2,
        required_cameras: Optional[TypingList[str]] = None,
        **kwargs,
    ):
        """
        :param steps_field: Aligned robot steps.
        :param output_field: Output list of valid step ranges.
        :param max_gap_ms: Maximum gap between consecutive actions in a segment.
        :param min_steps: Minimum number of steps retained per segment.
        :param required_cameras: Names of required cameras; null requires all cameras in the episode.
        """
        super().__init__(**kwargs)
        if steps_field == output_field:
            raise ValueError("Input and output fields must differ")
        if type(max_gap_ms) not in (float, int) or not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("max_gap_ms must be positive and finite")
        if type(min_steps) is not int or min_steps < 1:
            raise ValueError("min_steps must be a positive integer")
        if required_cameras is not None and (
            not isinstance(required_cameras, list) or any(not isinstance(name, str) for name in required_cameras)
        ):
            raise ValueError("required_cameras must be a list of camera names")
        self.steps_field = steps_field
        self.output_field = output_field
        self.max_gap_ms = max_gap_ms
        self.min_steps = min_steps
        self.required_cameras = required_cameras

    def _get_output_features(self, input_features):
        i, f = Value("int64"), Value("float64")
        return {self.output_field: List({"start_index": i, "end_index": i, "start_ms": f, "end_ms": f})}

    def process_single(self, sample):
        steps = sample[self.steps_field] or []
        required = (
            set(self.required_cameras)
            if self.required_cameras is not None
            else {camera["name"] for step in steps for camera in step["cameras"]}
        )
        segments = []
        start = None
        previous = None

        def finish(stop):
            if start is not None and stop - start >= self.min_steps:
                segments.append(
                    {
                        "start_index": start,
                        "end_index": stop,
                        "start_ms": steps[start]["timestamp_ms"],
                        "end_ms": steps[stop - 1]["timestamp_ms"],
                    }
                )

        for index, step in enumerate(steps):
            timestamp = step["timestamp_ms"]
            if type(timestamp) not in (float, int) or not isfinite(timestamp):
                raise ValueError("Step timestamps must be finite numbers")
            valid_cameras = {camera["name"] for camera in step["cameras"] if camera["valid"]}
            valid = step["state"]["valid"] and required <= valid_cameras
            if start is not None and (not valid or not 0 < timestamp - previous <= self.max_gap_ms):
                finish(index)
                start = None
            if valid and start is None:
                start = index
            previous = timestamp
        finish(len(steps))
        sample[self.output_field] = segments
        return sample
