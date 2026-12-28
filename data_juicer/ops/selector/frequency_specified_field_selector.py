import heapq
import numbers
from itertools import islice
from typing import Optional

from pydantic import Field, PositiveInt
from typing_extensions import Annotated

from data_juicer.utils.common_utils import iter_column
from data_juicer.utils.sample import ratio_to_count

from ..base_op import OPERATORS, Selector

# Sentinel object used as a dict key for NaN values, since
# float('nan') != float('nan') and cannot be matched across passes.
_NAN_SENTINEL = object()


def _normalize_value(v):
    """Normalize a field value so it can be used reliably as a dict key.

    NaN values are replaced with a shared sentinel object because two NaN
    floats never compare equal, which would break set-membership checks
    across the two passes.
    """
    if isinstance(v, float) and v != v:  # NaN check
        return _NAN_SENTINEL
    return v


@OPERATORS.register_module("frequency_specified_field_selector")
class FrequencySpecifiedFieldSelector(Selector):
    """Selector to filter samples based on the frequency of a specified field.

    This operator selects samples based on the frequency of values in a specified field. The
    field can be multi-level, with keys separated by dots. It supports filtering by either a
    top ratio or a fixed number (topk) of the most frequent values. If both top_ratio and
    topk are provided, the one resulting in fewer samples is used. The sorting order can be
    controlled with the reverse parameter. The operator processes the dataset and returns a
    new dataset containing only the selected samples. Empty datasets are returned unchanged.
    For a single row, a top_ratio below 1 selects zero values."""

    def __init__(
        self,
        field_key: str = "",
        top_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        topk: Optional[PositiveInt] = None,
        reverse: bool = True,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param field_key: Selector based on the specified value
            corresponding to the target key. The target key
            corresponding to multi-level field information need to be
            separated by '.'.
        :param top_ratio: Ratio of selected top specified field value,
            samples will be selected if their specified field values are
            within this parameter. When both topk and top_ratio are set,
            the value corresponding to the smaller number of samples
            will be applied.
        :param topk: Number of selected top specified field value,
            samples will be selected if their specified field values are
            within this parameter. When both topk and top_ratio are set,
            the value corresponding to the smaller number of samples
            will be applied.
        :param reverse: Determine the sorting rule, if reverse=True,
            then sort in descending order.
        :param args: extra args
        :param kwargs: extra args
        """
        super().__init__(*args, **kwargs)
        self.field_key = field_key
        self.top_ratio = top_ratio
        self.topk = topk
        self.reverse = reverse

    def process(self, dataset):
        if len(dataset) <= 1 or not self.field_key:
            if self.field_key and self.top_ratio is not None and self.top_ratio < 1:
                return dataset.select([])
            return dataset

        field_keys = self.field_key.split(".")
        assert field_keys[0] in dataset.features.keys(), "'{}' not in {}".format(field_keys[0], dataset.features.keys())

        # First pass: count frequencies only (O(unique_values) memory),
        # instead of storing the full index list for every value (O(n) memory).
        value_counts = {}
        for i, item in enumerate(iter_column(dataset, field_keys[0])):
            field_value = item
            for key in field_keys[1:]:
                assert key in field_value.keys(), "'{}' not in {}".format(key, field_value.keys())
                field_value = field_value[key]
            assert (
                field_value is None or isinstance(field_value, str) or isinstance(field_value, numbers.Number)
            ), "The {} item is not String, Numbers or NoneType".format(i)
            key = _normalize_value(field_value)
            value_counts[key] = value_counts.get(key, 0) + 1

        select_num = 0
        if self.top_ratio is None:
            if self.topk is None:
                return dataset
            else:
                select_num = self.topk
        else:
            select_num = ratio_to_count(self.top_ratio, len(value_counts))
            if self.topk and self.topk < select_num:
                select_num = self.topk

        # Pick the top select_num values by frequency.
        # reverse=True  → most frequent first
        # reverse=False → least frequent first
        count = min(int(select_num), len(value_counts))
        if len(value_counts) == len(dataset):
            # Every frequency is one, so stable ranking is encounter order.
            sorted_values = list(islice(value_counts.items(), count))
        elif count * 10 >= len(value_counts):
            # Full sorting avoids heap overhead when selecting a large fraction.
            sorted_values = sorted(value_counts.items(), key=lambda x: x[1], reverse=self.reverse)[:count]
        else:
            select_groups = heapq.nlargest if self.reverse else heapq.nsmallest
            sorted_values = select_groups(count, value_counts.items(), key=lambda x: x[1])
        selected_values = set(v for v, count in sorted_values[: int(select_num)])

        # Second pass: collect indices grouped by value (O(selected) memory).
        # Grouping preserves the original frequency-group ordering: all rows of
        # the most-frequent value come first, then the next, etc.
        selected_indices_by_value = {v: [] for v in selected_values}
        for i, item in enumerate(iter_column(dataset, field_keys[0])):
            field_value = item
            for key in field_keys[1:]:
                assert key in field_value.keys(), "'{}' not in {}".format(key, field_value.keys())
                field_value = field_value[key]
            key = _normalize_value(field_value)
            if key in selected_indices_by_value:
                selected_indices_by_value[key].append(i)

        # Flatten in the order of sorted_values to match the original
        # group-by-value output order.
        select_index = []
        for v, count in sorted_values[: int(select_num)]:
            select_index.extend(selected_indices_by_value[v])

        return dataset.select(select_index)
