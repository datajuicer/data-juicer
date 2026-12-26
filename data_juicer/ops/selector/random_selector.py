from typing import Optional

from pydantic import Field, NonNegativeInt, PositiveInt
from typing_extensions import Annotated

from data_juicer.ops.base_op import OPERATORS, Selector
from data_juicer.utils.sample import random_sample, ratio_to_count


@OPERATORS.register_module("random_selector")
class RandomSelector(Selector):
    """Randomly selects a subset of samples from the dataset.

    This operator randomly selects a subset of samples based on either a specified ratio or
    a fixed number. If both `select_ratio` and `select_num` are provided, the one that
    results in fewer samples is used. Empty datasets are returned unchanged. A singleton
    is also returned unchanged unless its configured ratio selects zero samples.
    The `random_sample` function is used to perform the actual sampling.

    - `select_ratio`: The ratio of samples to select (0 to 1).
    - `select_num`: The exact number of samples to select.
    - `seed`: Random seed for reproducible selection, defaulting to 42.
    - If neither `select_ratio` nor `select_num` is set, the dataset remains unchanged."""

    def __init__(
        self,
        select_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        select_num: Optional[PositiveInt] = None,
        seed: NonNegativeInt = 42,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param select_ratio: The ratio to select. When both
            select_ratio and select_num are set, the value corresponding
            to the smaller number of samples will be applied.
        :param select_num: The number of samples to select. When both
            select_ratio and select_num are set, the value corresponding
            to the smaller number of samples will be applied.
        :param seed: Random seed for sampling. The default 42 preserves
            existing selections. Reproducibility requires the same input
            dataset and row order.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.select_ratio = select_ratio
        self.select_num = select_num
        self.seed = seed

    def process(self, dataset):
        if len(dataset) == 0:
            return dataset

        if self.select_ratio is None and self.select_num is None:
            return dataset

        if self.select_ratio is None:
            select_num = self.select_num
        else:
            select_num = ratio_to_count(self.select_ratio, len(dataset))
            if self.select_num and self.select_num < select_num:
                select_num = self.select_num

        # random_sample treats zero as an unspecified count and falls back to its weight.
        if select_num == 0:
            return dataset.select([])

        if len(dataset) == 1:
            return dataset

        return random_sample(dataset, sample_number=select_num, seed=self.seed)
