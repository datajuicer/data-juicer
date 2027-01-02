import heapq
from math import isnan
from numbers import Real
from typing import Optional

from pydantic import Field, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.common_utils import iter_column, stats_to_number

from ..base_op import OPERATORS, Selector


@OPERATORS.register_module("range_specified_field_selector")
class RangeSpecifiedFieldSelector(Selector):
    """Selects a range of samples based on the sorted values of a specified field.

    This operator ranks samples by the values of a specified field in ascending order
    and selects samples within a given rank or percentile range. NaN scores rank
    after all ordered scores, with ties resolved in input order.
    Either bound may be omitted: an omitted lower bound defaults to 0, and an omitted
    upper bound defaults to the dataset size. When both percentile and rank constraints
    are provided, the larger lower bound and the smaller upper bound are used.
    If no bounds are provided, the original dataset and its order are preserved.
    Datasets with zero or one sample are returned unchanged. The operator ensures that
    the specified field exists in the dataset and supports nested fields with keys
    separated by dots."""

    def __init__(
        self,
        field_key: str = "",
        lower_percentile: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        upper_percentile: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        lower_rank: Optional[PositiveInt] = None,
        upper_rank: Optional[PositiveInt] = None,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param field_key: Selector based on the specified value
            corresponding to the target key. The target key
            corresponding to multi-level field information need to be
            separated by '.'.
        :param lower_percentile: The lower bound of the percentile to
            be sample, samples will be selected if their specified field
            values are greater than this lower bound. When both
            lower_percentile and lower_rank are set, the value corresponding
            to the larger number of samples will be applied.
        :param upper_percentile: The upper bound of the percentile to
            be sample, samples will be selected if their specified field
            values are less or equal to the upper bound. When both
            upper_percentile and upper_rank are set, the value corresponding
            to the smaller number of samples will be applied.
        :param lower_rank: The lower bound of the rank to be sample,
            samples will be selected if their specified field values are
            greater than this lower bound. When both lower_percentile and
            lower_rank are set, the value corresponding to the larger number
            of samples will be applied.
        :param upper_rank: The upper bound of the rank to be sample,
            samples will be selected if their specified field values are
            less or equal to the upper bound. When both upper_percentile and
            upper_rank are set, the value corresponding to the smaller number
            of samples will be applied.
        :param args: extra args
        :param kwargs: extra args
        """
        for name, value in (
            ("lower_rank", lower_rank),
            ("upper_rank", upper_rank),
        ):
            if value is not None:
                valid_rank = isinstance(value, Real) and not isinstance(value, bool) and value >= 1 and value % 1 == 0
                if not valid_rank:
                    raise ValueError(f"range_specified_field_selector: {name} must be a positive integer")

        for name, value in (
            ("lower_percentile", lower_percentile),
            ("upper_percentile", upper_percentile),
        ):
            if value is not None:
                valid_percentile = isinstance(value, Real) and not isinstance(value, bool) and 0 <= value <= 1
                if not valid_percentile:
                    raise ValueError(f"range_specified_field_selector: {name} must be a number between 0 and 1")

        super().__init__(*args, **kwargs)
        self.field_key = field_key
        self.lower_percentile = lower_percentile
        self.upper_percentile = upper_percentile
        self.lower_rank = int(lower_rank) if lower_rank is not None else None
        self.upper_rank = int(upper_rank) if upper_rank is not None else None

    def process(self, dataset):
        if len(dataset) <= 1 or not self.field_key:
            return dataset

        if (
            self.lower_percentile is None
            and self.lower_rank is None
            and self.upper_percentile is None
            and self.upper_rank is None
        ):
            return dataset

        lower_bound, upper_bound = 0, len(dataset)
        if self.lower_percentile is not None:
            lower_bound = int(self.lower_percentile * len(dataset))
        if self.lower_rank is not None:
            lower_bound = max(lower_bound, self.lower_rank)
        if self.upper_percentile is not None:
            upper_bound = int(self.upper_percentile * len(dataset))
        if self.upper_rank is not None:
            upper_bound = min(upper_bound, self.upper_rank)
        upper_bound = max(lower_bound, upper_bound)
        if upper_bound <= 0:
            return dataset.select([])

        field_keys = self.field_key.split(".")
        assert field_keys[0] in dataset.features.keys(), "'{}' not in {}".format(field_keys[0], dataset.features.keys())

        # Stream the column and maintain a max-heap (using negated values) of size upper_bound
        # to keep the upper_bound smallest values. This avoids materializing the entire
        # field_value_list (O(n) memory) - peak memory drops to O(upper_bound).
        heap = []

        for idx, item in enumerate(iter_column(dataset, field_keys[0])):
            field_value = item
            for key in field_keys[1:]:
                if field_value is None:
                    break  # Rank a null parent the same as a null leaf.
                assert key in field_value.keys(), "'{}' not in {}".format(key, field_value.keys())
                field_value = field_value[key]
            # Converting adjacent integers above 2**53 to float can turn them into ties.
            if not isinstance(field_value, (int, float)):
                field_value = stats_to_number(field_value)

            # Match top-k: NaNs are evicted before any ordered value, including
            # positive infinity. Later rows lose ties at the rank boundary.
            is_nan = isinstance(field_value, float) and isnan(field_value)
            entry = (not is_nan, 0 if is_nan else -field_value, -idx)
            if len(heap) < upper_bound:
                heapq.heappush(heap, entry)
            elif entry > heap[0]:
                heapq.heapreplace(heap, entry)

        # Slice in ascending rank order, then return larger scores first.
        # Both orders put NaNs last and preserve the input order of ties.
        heap.sort(reverse=True)
        selected = heap[int(lower_bound) :]
        selected.sort(key=lambda item: (not item[0], item[1]))
        return dataset.select([-neg_idx for _, _, neg_idx in selected])
