from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("robot_episode_quality_mapper")
class RobotEpisodeQualityMapper(Mapper):
    """Summarize observation coverage and alignment delays in robot episodes.

    Consume aligned steps and report coverage for state and each named
    camera, plus the fraction of steps with all observations available.
    """

    def __init__(self, steps_field: str = "steps", output_field: str = "episode_quality", **kwargs):
        """
        :param steps_field: Aligned steps from robot_episode_alignment_mapper.
        :param output_field: Field receiving observation coverage and delay statistics.
        """
        super().__init__(**kwargs)
        if steps_field == output_field:
            raise ValueError("Input and output fields must differ")
        self.steps_field = steps_field
        self.output_field = output_field

    def _get_output_features(self, input_features):
        n, f = Value("int64"), Value("float64")
        coverage = {"valid_count": n, "coverage": f, "max_delay_ms": f}
        return {
            self.output_field: {
                "step_count": n,
                "fully_observed_count": n,
                "fully_observed_ratio": f,
                "state": coverage,
                "cameras": List({"name": Value("string"), **coverage}),
            }
        }

    def process_single(self, sample):
        steps = sample[self.steps_field] or []
        total = len(steps)
        state_delays = []
        camera_delays = {}
        valid_cameras = []
        for step in steps:
            state = step["state"]
            if state["valid"]:
                state_delays.append(state["delay_ms"])
            names = set()
            valid = set()
            for camera in step["cameras"]:
                name = camera["name"]
                if name in names:
                    raise ValueError(f"Duplicate camera name: {name!r}")
                names.add(name)
                delays = camera_delays.setdefault(name, [])
                if camera["valid"]:
                    valid.add(name)
                    delays.append(camera["delay_ms"])
            valid_cameras.append(valid if state["valid"] else None)

        def summarize(delays):
            return {
                "valid_count": len(delays),
                "coverage": len(delays) / total if total else None,
                "max_delay_ms": max(delays, default=None),
            }

        all_cameras = set(camera_delays)
        complete = sum(valid == all_cameras for valid in valid_cameras)
        sample[self.output_field] = {
            "step_count": total,
            "fully_observed_count": complete,
            "fully_observed_ratio": complete / total if total else None,
            "state": summarize(state_delays),
            "cameras": [{"name": name, **summarize(delays)} for name, delays in sorted(camera_delays.items())],
        }
        return sample
