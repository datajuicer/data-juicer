import unittest
from unittest.mock import MagicMock, patch

from data_juicer.ops.mapper.dialog_intent_detection_mapper import (
    DialogIntentDetectionMapper,
)
from data_juicer.ops.mapper.dialog_sentiment_detection_mapper import (
    DialogSentimentDetectionMapper,
)
from data_juicer.ops.mapper.dialog_sentiment_intensity_mapper import (
    DialogSentimentIntensityMapper,
)
from data_juicer.ops.mapper.dialog_topic_detection_mapper import (
    DialogTopicDetectionMapper,
)
from data_juicer.utils.constant import Fields
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

MAPPER_CASES = [
    # (mapper class, labels meta key attr, parse result of a good call, empty value)
    (DialogIntentDetectionMapper, "labels_key", ("good analysis", "good label"), ("", "")),
    (DialogSentimentDetectionMapper, "labels_key", ("good analysis", "good label"), ("", "")),
    (DialogTopicDetectionMapper, "labels_key", ("good analysis", "good label"), ("", "")),
    (DialogSentimentIntensityMapper, "intensities_key", ("good analysis", 4), ("", 0)),
]


def _make_sample():
    return {
        "history": [("hello", "hi there")],
        "query": "how are you",
        "response": "fine",
        Fields.meta: {},
    }


class DialogMappersFailedRetriesTest(DataJuicerTestCaseBase):
    """API-free tests: the model client is mocked."""

    def _run(self, op_cls, client):
        op = op_cls(api_model="any-model", try_num=2)
        with patch(
            f"{op_cls.__module__}.get_model",
            return_value=client,
        ):
            return op, op.process_single(_make_sample())

    def test_all_attempts_fail_on_first_turn(self):
        # Previously the result variables were unbound -> UnboundLocalError.
        for op_cls, result_key_attr, _, empty in MAPPER_CASES:
            with self.subTest(op=op_cls.__name__):
                client = MagicMock(side_effect=RuntimeError("api down"))
                op, sample = self._run(op_cls, client)
                meta = sample[Fields.meta]
                self.assertEqual(meta[op.analysis_key], ["", ""])
                self.assertEqual(client.call_count, 4)  # 2 turns x try_num
                result_key = getattr(op, result_key_attr)
                if op_cls is DialogSentimentIntensityMapper:
                    self.assertEqual(meta[result_key], [empty[1], empty[1]])
                else:
                    self.assertEqual(meta[result_key], [empty[1]])

    def test_failed_turn_does_not_reuse_previous_turn_result(self):
        for op_cls, result_key_attr, good, _ in MAPPER_CASES:
            with self.subTest(op=op_cls.__name__):
                # turn 1 succeeds; both attempts of turn 2 raise
                client = MagicMock(side_effect=["ok", RuntimeError("x"), RuntimeError("x")])
                op = op_cls(api_model="any-model", try_num=2)
                op.parse_output = MagicMock(return_value=good)
                with patch(f"{op_cls.__module__}.get_model", return_value=client):
                    sample = op.process_single(_make_sample())
                analysis = sample[Fields.meta][op.analysis_key]
                self.assertEqual(analysis, ["good analysis", ""])


if __name__ == "__main__":
    unittest.main()
