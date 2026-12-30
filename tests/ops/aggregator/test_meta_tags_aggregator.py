import unittest
from unittest.mock import MagicMock, patch

from loguru import logger

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.aggregator import MetaTagsAggregator
from data_juicer.ops.grouper import NaiveGrouper
from data_juicer.utils.constant import DEFAULT_API_MODEL, Fields, MetaKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, skip_if_from_fork


class MetaTagsAggregatorUnitTest(DataJuicerTestCaseBase):
    """Pure logic tests that do not require an external API."""

    def test_parse_output_tags_with_spaces_or_punctuation(self):
        op = MetaTagsAggregator(api_model="any-model")
        response = (
            "## 分析：**压力**和**挫败**都是负面情绪。\n"
            "## 标签合并：\n"
            "** 医疗归类为健康 **\n"
            "** 压力、疲惫、无助、焦虑归类为负面 **\n"
            "** mildly anxious 归类为 negative **\n"
            "** well-being归类为mental health **\n"
        )
        self.assertEqual(
            op.parse_output(response),
            {
                "医疗": "健康",
                "压力、疲惫、无助、焦虑": "负面",
                "mildly anxious": "negative",
                "well-being": "mental health",
            },
        )

    def test_ignores_malformed_mappings(self):
        op = MetaTagsAggregator(api_model="any-model")
        for response in [
            "** “医疗”归类为“健康” **",
            "** 医疗归类为健康（二者相关） **",
            "** 1. 医疗归类为健康 **",
            "**X**等标签归类为负面，**Y**",
        ]:
            with self.subTest(response=response):
                self.assertEqual(op.parse_output(response), {})

    def test_custom_tag_pattern_is_preserved(self):
        op = MetaTagsAggregator(api_model="any-model", output_pattern=r"(\w+):(\w+)")
        self.assertEqual(op.parse_output("foo:bar"), {"foo": "bar"})

    def test_only_applies_mappings_to_configured_targets(self):
        key = MetaKeys.dialog_sentiment_labels
        grouped = NaiveGrouper().run(Dataset.from_list([
            {"text": "a", Fields.meta: {key: ["positive", "upset"]}},
            {"text": "b", Fields.meta: {key: ["upset"]}},
        ]))
        op = MetaTagsAggregator(api_model="any-model", target_tags=["positive", "negative"], num_proc=1)
        model = MagicMock(return_value="** positive归类为joy **\n** upset归类为negative **")
        with patch("data_juicer.ops.aggregator.meta_tags_aggregator.get_model", return_value=(model, None)):
            result = op.run(grouped)

        self.assertEqual([meta[key] for meta in result[0][Fields.meta]], [["positive", "negative"], ["negative"]])
        self.assertEqual(model.call_count, 1)
        self.assertIn("| upset | 2 |", model.call_args.args[0][1]["content"])

    def test_retries_when_no_target_is_allowed(self):
        key = MetaKeys.query_sentiment_label
        op = MetaTagsAggregator(api_model="any-model", meta_tag_key=key, target_tags=["happy"], try_num=2)
        model = MagicMock(side_effect=["** glad归类为joy **", "** glad归类为happy **"])
        with patch("data_juicer.ops.aggregator.meta_tags_aggregator.get_model", return_value=(model, None)):
            result = op.process_single({Fields.meta: [{key: "glad"}]})

        self.assertEqual(result[Fields.meta], [{key: "happy"}])
        self.assertEqual(model.call_count, 2)

    def test_keeps_original_tag_after_invalid_custom_mapping(self):
        op = MetaTagsAggregator(
            api_model="any-model", target_tags=["happy"], output_pattern=r"(\w+):(\w+)", try_num=1
        )
        model = MagicMock(return_value="glad:joy")
        with patch("data_juicer.ops.aggregator.meta_tags_aggregator.get_model", return_value=(model, None)):
            result = op.process_single({Fields.meta: [{op.meta_tag_key: ["glad"]}]})
        self.assertEqual(result[Fields.meta], [{op.meta_tag_key: ["glad"]}])
        self.assertEqual(model.call_count, 1)

    def test_empty_target_tags_allow_generated_categories(self):
        op = MetaTagsAggregator(api_model="any-model", target_tags=[])
        self.assertEqual(op.parse_output("** glad归类为joy **"), {"glad": "joy"})

    def test_maps_dialog_sentiment_labels(self):
        # dialog_sentiment_detection_mapper keeps one label string per dialog turn
        sample = {
            Fields.meta: [
                {MetaKeys.dialog_sentiment_labels: ["压力、疲惫、无助、焦虑", "认同、感激"]},
                {MetaKeys.dialog_sentiment_labels: ["无力、挫败"]},
            ]
        }
        response = (
            "** 压力、疲惫、无助、焦虑归类为消极 **\n"
            "** 认同、感激归类为积极 **\n"
            "** 无力、挫败归类为消极 **\n"
        )
        op = MetaTagsAggregator(api_model="any-model")
        op.meta_map = lambda meta_cnts, rank=None: op.parse_output(response)

        result = op.process_single(sample)

        self.assertEqual(
            [meta[MetaKeys.dialog_sentiment_labels] for meta in result[Fields.meta]],
            [["消极", "积极"], ["消极"]],
        )

    def test_keeps_invalid_samples_unchanged(self):
        op = MetaTagsAggregator(
            api_model="any-model",
            meta_tag_key=MetaKeys.dialog_sentiment_labels,
        )

        no_meta = {"text": "row"}
        self.assertIs(op.process_single(no_meta), no_meta)

        not_batch = {Fields.meta: {MetaKeys.dialog_sentiment_labels: "happy"}}
        self.assertIs(op.process_single(not_batch), not_batch)

        invalid_tag = {Fields.meta: [{MetaKeys.dialog_sentiment_labels: 7}]}
        self.assertIs(op.process_single(invalid_tag), invalid_tag)

    def test_skips_missing_metadata_without_writing_new_tags(self):
        key = MetaKeys.query_sentiment_label
        op = MetaTagsAggregator(api_model="any-model", meta_tag_key=key)
        with patch.object(op, "meta_map", return_value={"开心": "积极"}) as merge:
            missing = [None, {}, {key: None}]
            op.process_single({Fields.meta: missing})
            merge.assert_not_called()
            sample = {Fields.meta: missing + [{key: "开心"}]}
            op.process_single(sample)
            merge.assert_called_once_with({"开心": 1}, rank=None)
            self.assertEqual(sample[Fields.meta], [None, {}, {key: None}, {key: "积极"}])

    def test_skips_grouped_samples_without_tag(self):
        samples = [
            {"text": "a", Fields.meta: {MetaKeys.query_sentiment_label: "开心"}},
            {"text": "b", Fields.meta: {"chunk_id": 1}},
            {"text": "c", Fields.meta: {MetaKeys.query_sentiment_label: "难过"}},
        ]
        grouped = NaiveGrouper().run(Dataset.from_list(samples))
        model = MagicMock(return_value="** 开心归类为积极 **\n** 难过归类为消极 **")
        op = MetaTagsAggregator(
            api_model="any-model",
            meta_tag_key=MetaKeys.query_sentiment_label,
        )
        with patch(
            "data_juicer.ops.aggregator.meta_tags_aggregator.get_model",
            return_value=(model, None),
        ):
            result = op.process_single(grouped[0])

        tags = [meta[MetaKeys.query_sentiment_label] for meta in result[Fields.meta]]
        self.assertEqual(tags, ["积极", None, "消极"])
        prompt = model.call_args.args[0][1]["content"]
        self.assertNotIn("None", prompt)

@skip_if_from_fork("Skipping API-based test because running from a fork repo")
class MetaTagsAggregatorTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples):

        # before running this test, set below environment variables:
        # export OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/
        # export OPENAI_API_KEY=your_dashscope_key

        dataset = Dataset.from_list(samples)
        new_dataset = op.run(dataset)

        for data in new_dataset:
            for k in data:
                logger.info(f"{k}: {data[k]}")

        self.assertEqual(len(new_dataset), len(samples))

    def test_default_aggregator(self):
        samples = [
            {
                Fields.meta: [
                    {
                        MetaKeys.query_sentiment_label: '开心'
                    },
                    {
                        MetaKeys.query_sentiment_label: '快乐'
                    },
                    {
                        MetaKeys.query_sentiment_label: '难过'
                    },
                    {
                        MetaKeys.query_sentiment_label: '不开心'
                    },
                    {
                        MetaKeys.query_sentiment_label: '愤怒'
                    }
                ]
            },
        ]
        op = MetaTagsAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            meta_tag_key=MetaKeys.query_sentiment_label,
        )
        self._run_helper(op, samples)
    

    def test_target_tags(self):
        samples = [
            {
                Fields.meta: [
                    {
                        MetaKeys.query_sentiment_label: '开心'
                    },
                    {
                        MetaKeys.query_sentiment_label: '快乐'
                    },
                    {
                        MetaKeys.query_sentiment_label: '难过'
                    },
                    {
                        MetaKeys.query_sentiment_label: '不开心'
                    },
                    {
                        MetaKeys.query_sentiment_label: '愤怒'
                    }
                ]
            },
        ]
        op = MetaTagsAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            meta_tag_key=MetaKeys.query_sentiment_label,
            target_tags=['开心', '难过', '其他']
        )
        self._run_helper(op, samples)

    def test_tag_list(self):
        samples = [
            {
                Fields.meta: [
                    {
                        MetaKeys.dialog_sentiment_labels: ['开心', '平静']
                    },
                    {
                        MetaKeys.dialog_sentiment_labels: ['快乐', '开心', '幸福']
                    },
                    {
                        MetaKeys.dialog_sentiment_labels: ['难过']
                    },
                    {
                        MetaKeys.dialog_sentiment_labels: ['不开心', '没头脑', '不高兴']
                    },
                    {
                        MetaKeys.dialog_sentiment_labels: ['愤怒', '愤慨']
                    }
                ]
            },
        ]
        op = MetaTagsAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            meta_tag_key=MetaKeys.dialog_sentiment_labels,
            target_tags=['开心', '难过', '其他']
        )
        self._run_helper(op, samples)

if __name__ == '__main__':
    unittest.main()
