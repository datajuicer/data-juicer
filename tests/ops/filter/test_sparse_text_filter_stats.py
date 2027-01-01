from types import SimpleNamespace
from unittest.mock import patch

import pytest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.alphanumeric_filter import AlphanumericFilter
from data_juicer.ops.filter.special_characters_filter import SpecialCharactersFilter
from data_juicer.ops.filter.text_length_filter import TextLengthFilter
from data_juicer.ops.filter.words_num_filter import WordsNumFilter
from data_juicer.utils.constant import Fields, StatsKeys


@pytest.mark.parametrize(
    "operator, key, expected",
    [
        (SpecialCharactersFilter, StatsKeys.special_char_ratio, [0.0, 0.2, 1.0]),
        (TextLengthFilter, StatsKeys.text_len, [0, 5, 2]),
        (WordsNumFilter, StatsKeys.num_words, [0, 2, 0]),
        (AlphanumericFilter, StatsKeys.alnum_ratio, [0.0, 0.8, 0.0]),
    ],
)
@pytest.mark.parametrize("missing", [{}, None])
def test_sparse_text_stats(operator, key, expected, missing):
    data = NestedDataset.from_list(
        [
            {"text": "a!", Fields.stats: {key: expected[0]}},
            {"text": "aa bb", Fields.stats: missing},
            {"text": "!!", Fields.stats: {key: None, "other": 7}},
        ]
    )
    result = operator(auto_op_parallelism=False).run(data, reduce=False)
    assert [row[Fields.stats][key] for row in result.to_list()] == expected
    assert result[2][Fields.stats]["other"] == 7


def test_sparse_alpha_token_ratio():
    key = StatsKeys.alpha_token_ratio
    rows = {"text": ["abc", "ab cd", "a"], Fields.stats: [{key: 0.0}, {key: None}, None]}
    with patch(f"{AlphanumericFilter.__module__}.prepare_model", return_value="local"):
        op = AlphanumericFilter(tokenization=True)
    with patch(f"{AlphanumericFilter.__module__}.get_model", return_value=SimpleNamespace(tokenize=str.split)):
        op.compute_stats_batched(rows)
    assert [stat[key] for stat in rows[Fields.stats]] == [0.0, 2.0, 1.0]
