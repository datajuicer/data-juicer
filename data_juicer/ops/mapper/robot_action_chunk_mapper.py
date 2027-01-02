from datasets import List, Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("robot_action_chunk_mapper")
class RobotActionChunkMapper(Mapper):
    """Build masked action chunk indices within valid robot segments.

    Read aligned steps and the ordered ranges produced by robot_valid_segment_mapper.
    """

    def __init__(
        self,
        steps_field: str = "steps",
        segments_field: str = "valid_segments",
        output_field: str = "action_chunks",
        chunk_size: int = 3,
        stride: int = 1,
        **kwargs,
    ):
        """
        :param steps_field: Aligned control steps containing action payloads.
        :param segments_field: Ordered half-open ranges from robot_valid_segment_mapper.
        :param output_field: Chunks with source indices and validity masks.
        :param chunk_size: Number of action slots in each chunk.
        :param stride: Distance between starts within a segment.
        """
        super().__init__(**kwargs)
        fields = [steps_field, segments_field, output_field]
        if any(not isinstance(field, str) or not field.strip() for field in fields) or len(set(fields)) != len(fields):
            raise ValueError("Input and output fields must be nonempty and distinct")
        if any(type(n) is not int or n < 1 for n in (chunk_size, stride)):
            raise ValueError("chunk_size and stride must be positive integers")
        self.steps_field = steps_field
        self.segments_field = segments_field
        self.output_field = output_field
        self.chunk_size = chunk_size
        self.stride = stride

    def _get_output_features(self, input_features):
        index = Value("int64")
        return {
            self.output_field: List(
                {
                    "segment_index": index,
                    "start_index": index,
                    "action_indices": List(index),
                    "action_mask": List(Value("bool")),
                }
            )
        }

    def process_single(self, sample):
        steps = sample[self.steps_field] or []
        chunks = []
        previous_end = 0
        for segment_index, segment in enumerate(sample[self.segments_field] or []):
            start, end = segment["start_index"], segment["end_index"]
            if type(start) is not int or type(end) is not int or not previous_end <= start < end <= len(steps):
                raise ValueError("Expected ordered, disjoint segments within steps")
            previous_end = end
            for anchor in range(start, end, self.stride):
                indices = [
                    i if i < end and steps[i].get("action") is not None else None
                    for i in range(anchor, anchor + self.chunk_size)
                ]
                chunks.append(
                    {
                        "segment_index": segment_index,
                        "start_index": anchor,
                        "action_indices": indices,
                        "action_mask": [i is not None for i in indices],
                    }
                )
        sample[self.output_field] = chunks
        return sample
