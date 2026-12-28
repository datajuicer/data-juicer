# SPDX-License-Identifier: Apache-2.0

import unittest
from unittest.mock import Mock, patch

from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper import (
    QueryIntentDetectionMapper,
    QuerySentimentDetectionMapper,
    QueryTopicDetectionMapper,
)
from data_juicer.ops.mapper.query_detection_utils import (
    pending_query_indices,
    write_query_predictions,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

_MAPPERS = (
    QueryIntentDetectionMapper,
    QuerySentimentDetectionMapper,
    QueryTopicDetectionMapper,
)


class TestQueryDetectionUtils(DataJuicerTestCaseBase):
    def test_pending_query_indices(self):
        metas = [
            {"tag": "kept", "score": 0.0},
            {"tag": None, "score": 0.5},
            {"tag": "partial", "score": None},
            {"extra": "keep"},
            None,
        ]
        self.assertEqual(pending_query_indices(metas, "tag", "score"), [1, 2, 3, 4])

    def test_write_query_predictions_validates_before_mutating(self):
        metas = [{"extra": "keep"}, None]
        with self.assertRaises(ValueError):
            write_query_predictions(metas, [0, 1], [{"label": "a", "score": 0.5}], "tag", "score")
        self.assertEqual(metas, [{"extra": "keep"}, None])

        write_query_predictions(
            metas,
            [0, 1],
            [{"label": "a", "score": 0.5}, {"label": "b", "score": 0.9}],
            "tag",
            "score",
        )
        self.assertEqual(
            metas,
            [
                {"extra": "keep", "tag": "a", "score": 0.5},
                {"tag": "b", "score": 0.9},
            ],
        )

    def test_mixed_query_batch_only_classifies_missing_rows(self):
        for mapper in _MAPPERS:
            for translate in (False, True):
                with self.subTest(mapper=mapper.__name__, translate=translate):
                    op = mapper(
                        zh_to_en_hf_model="translate" if translate else None,
                        label_key="tag",
                        score_key="score",
                    )
                    rows = [
                        {"query": "first", Fields.meta: {"tag": "kept", "score": 0.0}},
                        {"query": "second", Fields.meta: {"extra": "keep me"}},
                        {"query": "third", Fields.meta: {"tag": "partial"}},
                        {"query": "fourth", Fields.meta: None},
                    ]
                    # Arrow fills missing keys in a struct with nulls, even on an unlabelled row.
                    batch = NestedDataset.from_list(rows)[:]
                    translator = Mock(side_effect=lambda texts: [{"translation_text": t.upper()} for t in texts])
                    classifier = Mock(side_effect=lambda texts: [{"label": t, "score": 0.8} for t in texts])
                    models = [(translator, None), (classifier, None)] if translate else [(classifier, None)]
                    with patch(f"{mapper.__module__}.get_model", side_effect=models):
                        metas = op.process_batched(batch)[Fields.meta]
                        op.process_batched(batch)  # All rows are now complete.

                    pending = ["second", "third", "fourth"]
                    if translate:
                        translator.assert_called_once_with(pending)
                        pending = [t.upper() for t in pending]
                    classifier.assert_called_once_with(pending)
                    self.assertEqual([meta["tag"] for meta in metas], ["kept", *pending])
                    self.assertEqual([meta["score"] for meta in metas], [0.0, 0.8, 0.8, 0.8])
                    self.assertEqual(metas[1]["extra"], "keep me")

    def test_skip_complete_query_after_incomplete_row_and_handle_empty_batch(self):
        for mapper in _MAPPERS:
            with self.subTest(mapper=mapper.__name__):
                op = mapper(zh_to_en_hf_model=None)
                saved = {op.label_key: "kept", op.score_key: 0.7}
                batch = {"query": ["first", "second"], Fields.meta: [{}, saved.copy()]}
                classifier = Mock(side_effect=lambda texts: [{"label": "fresh", "score": 0.9} for _ in texts])
                with patch(f"{mapper.__module__}.get_model", return_value=(classifier, None)) as get_model:
                    self.assertEqual(op.process_batched(batch)[Fields.meta][1], saved)
                    self.assertEqual(op.process_batched({"query": [], Fields.meta: []})[Fields.meta], [])
                get_model.assert_called_once()
                classifier.assert_called_once_with(["first"])

    def test_short_model_output_cannot_partially_label_a_batch(self):
        for mapper in _MAPPERS:
            with self.subTest(mapper=mapper.__name__):
                op = mapper(zh_to_en_hf_model=None)
                batch = {"query": ["a", "b"], Fields.meta: [{}, {}]}
                classifier = Mock(return_value=[{"label": "a", "score": 0.5}])
                with patch(f"{mapper.__module__}.get_model", return_value=(classifier, None)):
                    with self.assertRaises(ValueError):
                        op.process_batched(batch)
                self.assertEqual(batch[Fields.meta], [{}, {}])


if __name__ == "__main__":
    unittest.main()
