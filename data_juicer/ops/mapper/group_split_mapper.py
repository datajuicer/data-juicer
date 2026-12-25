from hashlib import blake2b

from datasets import Value

from ..base_op import OPERATORS, Mapper


@OPERATORS.register_module("group_split_mapper")
class GroupSplitMapper(Mapper):
    """Assign train, validation or test labels without separating rows of a group.

    Use a document ID for chunks or a conversation ID for turns. The same ID
    and seed always give the same split, even across shards, input reordering
    or later appends. Ratios apply to groups in expectation, not to exact row
    counts. Use specified_field_filter on the output to keep a single split.
    """

    def __init__(
        self,
        group_key: str = "id",
        output_key: str = "split",
        validation_ratio: float = 0.1,
        test_ratio: float = 0.1,
        seed: int = 42,
        **kwargs,
    ):
        """
        :param group_key: Top-level string or integer ID. An integer and its decimal string share a split.
        :param output_key: Column to write or replace with the split label.
        :param validation_ratio: Fraction of groups assigned to validation.
        :param test_ratio: Fraction assigned to test. Remaining groups go to train.
        :param seed: Integer seed shared by all shards.
        """
        super().__init__(**kwargs)
        if not group_key or not output_key or group_key == output_key:
            raise ValueError("group_key and output_key must be distinct, non-empty names")
        if not (0 <= validation_ratio <= 1 and 0 <= test_ratio <= 1 and validation_ratio + test_ratio <= 1):
            raise ValueError("validation_ratio and test_ratio must be non-negative and sum to at most 1")
        self.group_key = group_key
        self.output_key = output_key
        self.seed = seed
        self.test_end = int(test_ratio * (1 << 64))
        self.validation_end = int((test_ratio + validation_ratio) * (1 << 64))

    def _get_output_features(self, input_features):
        return {self.output_key: Value("string")}

    def process_single(self, sample):
        group = sample.get(self.group_key)
        if type(group) not in (int, str) or not str(group).strip():
            raise ValueError(f"{self.group_key} must contain a non-empty string or integer group ID")
        key = f"{self.seed}:{group}".encode("utf-8")
        bucket = int.from_bytes(blake2b(key, digest_size=8).digest(), "big")
        if bucket < self.test_end:
            label = "test"
        elif bucket < self.validation_end:
            label = "validation"
        else:
            label = "train"
        sample[self.output_key] = label
        return sample
