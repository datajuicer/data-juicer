import math
import numbers
from collections.abc import Mapping
from numbers import Real
from typing import List, Optional, Sequence, Union

import numpy as np
from loguru import logger
from pydantic import Field, NonNegativeInt
from typing_extensions import Annotated

from data_juicer.utils.common_utils import iter_column

from ..base_op import OPERATORS, Selector

OP_NAME = "stratified_field_selector"

# NaN never equals itself, so every decoded NaN would otherwise open its own
# stratum. All NaN values share this key instead.
_NAN_KEY = object()


def allocate_stratified_counts(sizes: Sequence[int], total: int, min_per_stratum: int = 0) -> List[int]:
    """Split ``total`` selected rows across strata with the given ``sizes``.

    1. Each stratum's quota is ``total * size / sum(sizes)``.
    2. A stratum whose quota is below its minimum,
       ``min(min_per_stratum, size)``, receives exactly that minimum. The rest
       of the total is split again among the other strata in proportion to
       their sizes, until every quota meets its minimum.
    3. Quotas are rounded down, and the rows left over go one at a time to
       the strata with the largest remainders. Ties go to the stratum listed
       first.

    With ``min_per_stratum=0`` this is proportional allocation by the largest
    remainder method. The arithmetic uses integers only, so the result never
    depends on floating-point rounding, and no stratum receives more rows than
    it has.

    :param sizes: number of rows in each stratum.
    :param total: number of rows to select, between 0 and ``sum(sizes)``.
    :param min_per_stratum: the fewest rows to select from each stratum.
        Strata smaller than this keep all of their rows.
    :return: the number of rows to select from each stratum, in the order of
        ``sizes``.
    """
    sizes = [int(size) for size in sizes]
    if any(size < 0 for size in sizes):
        raise ValueError("Stratum sizes must be non-negative.")
    if min_per_stratum < 0:
        raise ValueError("min_per_stratum must be non-negative.")
    if not 0 <= total <= sum(sizes):
        raise ValueError(f"Cannot select {total} rows from {sum(sizes)} rows.")

    minimums = [min(min_per_stratum, size) for size in sizes]
    if sum(minimums) > total:
        raise ValueError(
            f"min_per_stratum={min_per_stratum} keeps {sum(minimums)} rows across "
            f"{len(sizes)} strata, which is more than the {total} rows to select."
        )

    counts = list(minimums)
    free = [index for index, size in enumerate(sizes) if size]
    budget, population = total, sum(sizes)
    while True:
        pinned = {index for index in free if budget * sizes[index] < minimums[index] * population}
        if not pinned:
            break
        free = [index for index in free if index not in pinned]
        budget -= sum(minimums[index] for index in pinned)
        population -= sum(sizes[index] for index in pinned)
    if not free:
        return counts

    shares = {index: budget * sizes[index] for index in free}
    for index, share in shares.items():
        counts[index] = share // population
    leftover = budget - sum(counts[index] for index in free)
    by_remainder = sorted(free, key=lambda index: (-(shares[index] % population), index))
    for index in by_remainder[:leftover]:
        counts[index] += 1
    return counts


@OPERATORS.register_module(OP_NAME)
class StratifiedFieldSelector(Selector):
    """Randomly selects samples while keeping the share of each field value.

    Samples are grouped into strata by the value of ``field_key``, such as a
    language or domain label, or by the combination of several fields. The
    operator then draws a fixed total number of samples so that each stratum
    keeps its share of the dataset, which plain random sampling only achieves
    on average.

    - The total is ``select_num``, or ``select_ratio`` of the dataset rounded
      down. When both are set, the smaller total is used. When neither is set,
      or the total covers the whole dataset, the dataset is returned unchanged.
    - Counts per stratum are proportional to the stratum sizes and are rounded
      by the largest remainder method, with ties going to the stratum seen
      first. ``min_per_stratum`` keeps small groups from being dropped: a
      stratum whose share is smaller receives that many samples (or all of
      its samples), and the rest of the total is split among the other strata
      in proportion to their sizes.
    - Rows are drawn without replacement inside each stratum with a NumPy
      generator seeded by ``seed``. The same input rows in the same order
      always give the same selection. Selected rows keep their input order.
    - Field values must be strings, numbers, booleans or null. Null values,
      including a null parent of a nested field, form their own stratum, and
      all NaN values share one stratum. Nested fields use dots, such as
      ``meta.language``. A column whose name contains dots is matched first.

    Example recipe that labels the language of every sample, then keeps
    10,000 samples with the language mix of the input and at least 20
    samples per language::

        process:
          - language_id_score_filter:
              lang: ''
              min_score: 0.0
          - stratified_field_selector:
              field_key: __dj__stats__.lang
              select_num: 10000
              min_per_stratum: 20
    """

    def __init__(
        self,
        field_key: Union[str, List[str]] = "",
        select_ratio: Optional[Annotated[float, Field(ge=0, le=1)]] = None,
        select_num: Optional[NonNegativeInt] = None,
        min_per_stratum: NonNegativeInt = 0,
        seed: NonNegativeInt = 42,
        *args,
        **kwargs,
    ):
        """
        Initialization method.

        :param field_key: The field that defines the strata, or a list of
            fields whose value combinations define the strata. Keys of nested
            fields are separated by '.'.
        :param select_ratio: The ratio of samples to select, rounded down to
            a whole number of samples. When both select_ratio and select_num
            are set, the one that selects fewer samples is applied.
        :param select_num: The number of samples to select. When both
            select_ratio and select_num are set, the one that selects fewer
            samples is applied.
        :param min_per_stratum: The fewest samples to select from each
            stratum. Strata with fewer samples keep all of them. It only
            changes strata whose proportional share is smaller. Selection
            fails if these minimums add up to more than the total.
        :param seed: Random seed for sampling inside each stratum.
        :param args: extra args
        :param kwargs: extra args
        """
        field_keys = [field_key] if isinstance(field_key, str) else list(field_key or [])
        if not field_keys or not all(isinstance(key, str) and key for key in field_keys):
            raise ValueError(f"{OP_NAME}: field_key must be a non-empty string or a list of non-empty strings.")
        if len(set(field_keys)) != len(field_keys):
            raise ValueError(f"{OP_NAME}: field_key must not repeat a field.")
        if select_ratio is not None and not (
            isinstance(select_ratio, Real) and not isinstance(select_ratio, bool) and 0 <= select_ratio <= 1
        ):
            raise ValueError(f"{OP_NAME}: select_ratio must be a number between 0 and 1.")
        for name, value in (("select_num", select_num), ("min_per_stratum", min_per_stratum), ("seed", seed)):
            if name == "select_num" and value is None:
                continue
            if not (isinstance(value, int) and not isinstance(value, bool) and value >= 0):
                raise ValueError(f"{OP_NAME}: {name} must be a non-negative integer.")

        super().__init__(*args, **kwargs)
        self.field_key = field_key
        self.field_keys = field_keys
        self.select_ratio = select_ratio
        self.select_num = select_num
        self.min_per_stratum = min_per_stratum
        self.seed = seed

    def _target_total(self, num_rows):
        totals = []
        if self.select_ratio is not None:
            # Avoid losing a row when 0.29 * 100 rounds just below 29.
            product = float(self.select_ratio) * num_rows
            nearest = round(product)
            totals.append(nearest if abs(product - nearest) <= 2 * math.ulp(product) else int(product))
        if self.select_num is not None:
            totals.append(self.select_num)
        return min(totals)

    def _field_paths(self, dataset):
        columns = dataset.features.keys()
        paths = []
        for key in self.field_keys:
            if key in columns:
                paths.append((key, []))
                continue
            column, *nested = key.split(".")
            if column not in columns:
                raise ValueError(f"{OP_NAME}: field '{key}' is not in the dataset columns {list(columns)}.")
            paths.append((column, nested))
        return paths

    @staticmethod
    def _stratum_value(value, field, nested_keys, row):
        for key in nested_keys:
            if value is None:
                break
            if not isinstance(value, Mapping) or key not in value:
                raise ValueError(f"{OP_NAME}: field '{field}' is missing in row {row}.")
            value = value[key]
        if value is None or isinstance(value, str):
            return value
        if isinstance(value, numbers.Number):
            return _NAN_KEY if value != value else value
        raise ValueError(
            f"{OP_NAME}: field '{field}' in row {row} is a {type(value).__name__}; "
            "expected a string, number, boolean or null."
        )

    def _assign_strata(self, dataset):
        paths = self._field_paths(dataset)
        columns = list(dict.fromkeys(column for column, _ in paths))
        column_iters = [iter_column(dataset, column) for column in columns]
        stratum_ids = np.empty(len(dataset), dtype=np.int64)
        stratum_index = {}
        sizes = []
        for row, values in enumerate(zip(*column_iters)):
            row_values = dict(zip(columns, values))
            key = tuple(
                self._stratum_value(row_values[column], field, nested, row)
                for field, (column, nested) in zip(self.field_keys, paths)
            )
            stratum = stratum_index.get(key)
            if stratum is None:
                stratum = stratum_index[key] = len(sizes)
                sizes.append(0)
            sizes[stratum] += 1
            stratum_ids[row] = stratum
        return stratum_ids, sizes

    def process(self, dataset):
        num_rows = len(dataset)
        if num_rows == 0 or (self.select_ratio is None and self.select_num is None):
            return dataset
        total = self._target_total(num_rows)
        if total >= num_rows:
            return dataset

        stratum_ids, sizes = self._assign_strata(dataset)
        counts = allocate_stratified_counts(sizes, total, self.min_per_stratum)

        rng = np.random.default_rng(self.seed)
        rows_by_stratum = np.argsort(stratum_ids, kind="stable")
        ends = np.cumsum(sizes)
        selected = []
        for size, count, end in zip(sizes, counts, ends):
            rows = rows_by_stratum[end - size : end]
            if count == size:
                selected.append(rows)
            elif count:
                selected.append(rows[rng.choice(size, count, replace=False)])
        indices = np.sort(np.concatenate(selected)) if selected else np.empty(0, dtype=np.int64)
        logger.info(f"{OP_NAME}: selected {len(indices)} of {num_rows} samples from {len(sizes)} strata.")
        return dataset.select(indices)
