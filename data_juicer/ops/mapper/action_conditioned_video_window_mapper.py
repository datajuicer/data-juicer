from math import isfinite

from datasets import List, Value
from pydantic import PositiveInt

from ..base_op import OPERATORS, Mapper

OP_NAME = "action_conditioned_video_window_mapper"


@OPERATORS.register_module(OP_NAME)
class ActionConditionedVideoWindowMapper(Mapper):
    """Build action-conditioned video windows from aligned robot episode steps.

    Each row is one episode. An action at step t is paired with the frame
    at step t+1. The last history step is the source of the first action.
    Windows require valid observations for the selected camera and actions
    for every transition. Frames remain references to the source camera.
    """

    def __init__(
        self,
        camera_name: str = "wrist",
        history_length: PositiveInt = 2,
        prediction_length: PositiveInt = 1,
        stride: PositiveInt = 1,
        steps_field: str = "steps",
        output_field: str = "action_video_windows",
        **kwargs,
    ):
        """Configure the selected camera and window sizes.

        :param camera_name: Name of the camera in each step's cameras list.
        :param history_length: Number of frames in the observed history.
        :param prediction_length: Number of actions and target frames per window.
        :param stride: Number of episode steps between consecutive windows.
        :param steps_field: Top-level field containing the aligned episode steps.
        :param output_field: Top-level field for the windows and eligibility statistics.
        """
        super().__init__(**kwargs)
        for name, value in (
            ("history_length", history_length),
            ("prediction_length", prediction_length),
            ("stride", stride),
        ):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not camera_name or steps_field == output_field:
            raise ValueError("A camera name and distinct steps and output fields are required")
        self.camera_name = camera_name
        self.history_length = history_length
        self.prediction_length = prediction_length
        self.stride = stride
        self.steps_field = steps_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        steps = getattr(input_features.get(self.steps_field), "feature", None)
        action_feature = steps.get("action", Value("null")) if isinstance(steps, dict) else Value("null")
        index, timestamp = Value("int64"), Value("float64")
        frames = List({"step_index": index, "frame_index": index, "timestamp_ms": timestamp})
        return {
            self.output_field: {
                "camera_name": Value("string"),
                "windows": List(
                    {
                        "history_frames": frames,
                        "actions": List(
                            {
                                "source_step_index": index,
                                "target_step_index": index,
                                "action": action_feature,
                            }
                        ),
                        "future_frames": frames,
                    }
                ),
                "candidate_count": index,
                "emitted_count": index,
                "missing_frame_count": index,
                "missing_action_count": index,
            }
        }

    def _get_frames(self, steps):
        frames = []
        previous_timestamp = None
        episode_id = steps[0].get("episode_id") if steps else None
        for index, step in enumerate(steps):
            if step.get("episode_id") != episode_id:
                raise ValueError("All steps in an input row must belong to one episode")
            timestamp = step["timestamp_ms"]
            if type(timestamp) not in (int, float) or not isfinite(timestamp):
                raise ValueError(f"Step {index} timestamp_ms must be a finite number")
            if previous_timestamp is not None and timestamp <= previous_timestamp:
                raise ValueError("Step timestamps must be strictly increasing within an episode")
            previous_timestamp = timestamp

            cameras = [camera for camera in step.get("cameras") or [] if camera["name"] == self.camera_name]
            if len(cameras) > 1:
                raise ValueError(f"Step {index} has duplicate camera {self.camera_name!r}")
            if not cameras or not cameras[0]["valid"]:
                frames.append(None)
                continue
            frame_index = cameras[0]["frame_index"]
            if type(frame_index) is not int or frame_index < 0:
                raise ValueError(f"Step {index} has an invalid frame_index")
            frames.append({"step_index": index, "frame_index": frame_index, "timestamp_ms": timestamp})
        return frames

    def process_single(self, sample):
        steps = sample[self.steps_field] or []
        frames = self._get_frames(steps)
        window_length = self.history_length + self.prediction_length
        starts = range(0, len(steps) - window_length + 1, self.stride)
        windows = []
        missing_frames, missing_actions = 0, 0
        for start in starts:
            end = start + window_length
            first_target = start + self.history_length
            window_frames = frames[start:end]
            if None in window_frames:
                missing_frames += 1
                continue
            source_indices = range(first_target - 1, end - 1)
            if any(steps[index].get("action") is None for index in source_indices):
                missing_actions += 1
                continue
            windows.append(
                {
                    "history_frames": window_frames[: self.history_length],
                    "actions": [
                        {
                            "source_step_index": index,
                            "target_step_index": index + 1,
                            "action": steps[index]["action"],
                        }
                        for index in source_indices
                    ],
                    "future_frames": window_frames[self.history_length :],
                }
            )

        sample[self.output_field] = {
            "camera_name": self.camera_name,
            "windows": windows,
            "candidate_count": len(starts),
            "emitted_count": len(windows),
            "missing_frame_count": missing_frames,
            "missing_action_count": missing_actions,
        }
        return sample
