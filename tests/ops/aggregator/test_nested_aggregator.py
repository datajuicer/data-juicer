import unittest
from unittest.mock import MagicMock, patch

from loguru import logger

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.aggregator import NestedAggregator
from data_juicer.ops.grouper import NaiveGrouper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, skip_if_from_fork

from data_juicer.utils.constant import DEFAULT_API_MODEL, Fields, MetaKeys


class NestedAggregatorUnitTest(DataJuicerTestCaseBase):
    """Pure logic tests that do not require an external API."""

    def test_rejects_missing_or_non_string_meta(self):
        op = NestedAggregator(api_model="any-model")

        missing = {Fields.meta: [{"other": "text"}], Fields.batch_meta: {}}
        self.assertIs(op.process_single(missing), missing)

        not_text = {
            Fields.meta: [{MetaKeys.event_description: 3}],
            Fields.batch_meta: {},
        }
        self.assertIs(op.process_single(not_text), not_text)

    def test_respects_existing_batch_meta_output(self):
        op = NestedAggregator(api_model="any-model")

        existing = {
            Fields.meta: [{MetaKeys.event_description: "text"}],
            Fields.batch_meta: {MetaKeys.event_description: "kept"},
        }
        self.assertIs(op.process_single(existing), existing)
        self.assertEqual(
            existing[Fields.batch_meta][MetaKeys.event_description], "kept"
        )

    def test_resumes_groups_with_missing_summary(self):
        op = NestedAggregator(api_model="any-model", input_key="doc", output_key="summary", num_proc=1)
        dataset = Dataset.from_list([
            {Fields.meta: [{"doc": "old"}], Fields.batch_meta: {"summary": "saved", "id": 1}},
            {Fields.meta: [{"doc": "new"}], Fields.batch_meta: {"id": 2}},
            {Fields.meta: [{"doc": "other"}], Fields.batch_meta: {"summary": "", "id": 3}},
        ])

        # Arrow fills in an absent struct field with null on the second row.
        self.assertIsNone(dataset[1][Fields.batch_meta]["summary"])
        result = op.run(dataset)
        self.assertEqual(
            [row[Fields.batch_meta] for row in result],
            [{"summary": "saved", "id": 1}, {"summary": "new", "id": 2}, {"summary": "", "id": 3}],
        )

    def test_empty_group_before_first_summary(self):
        op = NestedAggregator(api_model="any-model", input_key="doc", output_key="summary", num_proc=1)
        for initial in ({"summary": None}, {}):
            with self.subTest(initial=initial):
                dataset = Dataset.from_list([
                    {Fields.meta: [{"doc": None}], Fields.batch_meta: {"id": 0, **initial}},
                    {Fields.meta: [{"doc": "title"}], Fields.batch_meta: {"id": 1, **initial}},
                ])
                result = op.run(dataset)
                self.assertEqual(
                    list(result[Fields.batch_meta]),
                    [{"id": 0, "summary": None}, {"id": 1, "summary": "title"}],
                )
                # A shard with no summaries still needs the same schema as the populated one.
                empty = op.run(dataset.shard(num_shards=2, index=0))
                self.assertEqual(empty.features, result.features)
                self.assertEqual(list(empty[Fields.batch_meta]), [{"id": 0, "summary": None}])

    def test_null_batch_meta_is_only_created_for_usable_documents(self):
        op = NestedAggregator(api_model="any-model", num_proc=1)
        dataset = Dataset.from_list([
            {Fields.meta: [{op.input_key: None}], Fields.batch_meta: None},
            {Fields.meta: [{op.input_key: "second"}], Fields.batch_meta: None},
        ])
        result = op.run(dataset)
        self.assertEqual(
            [row[Fields.batch_meta] for row in result],
            [None, {op.output_key: "second"}],
        )

    def test_skips_group_without_any_documents(self):
        op = NestedAggregator(api_model="any-model")
        with patch.object(op, "recursive_summary") as summarize:
            for metas in ([], [None, {}, {op.input_key: None}]):
                sample = {Fields.meta: metas, Fields.batch_meta: {}}
                op.process_single(sample)
                self.assertEqual(sample[Fields.batch_meta], {})
            summarize.assert_not_called()

    def test_skips_grouped_samples_without_input_key(self):
        samples = [
            {"text": "a", Fields.meta: {MetaKeys.event_description: "event a"}},
            {"text": "b", Fields.meta: {"chunk_id": 1}},
            {"text": "c", Fields.meta: {MetaKeys.event_description: "event c"}},
        ]
        grouped = NaiveGrouper().run(Dataset.from_list(samples))
        sample = {**grouped[0], Fields.batch_meta: {}}
        model = MagicMock(return_value="summary")
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text: list(text)
        with patch(
            "data_juicer.ops.aggregator.nested_aggregator.get_model",
            return_value=(model, tokenizer),
        ):
            result = NestedAggregator(api_model="any-model").process_single(sample)

        self.assertEqual(
            result[Fields.batch_meta][MetaKeys.event_description], "summary"
        )
        prompt = model.call_args.args[0][1]["content"]
        self.assertIn("event a", prompt)
        self.assertIn("event c", prompt)
        self.assertNotIn("None", prompt)

@skip_if_from_fork("Skipping API-based test because running from a fork repo")
class NestedAggregatorTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, output_key=MetaKeys.event_description):

        # before running this test, set below environment variables:
        # export OPENAI_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1/
        # export OPENAI_API_KEY=your_dashscope_key

        dataset = Dataset.from_list(samples)
        new_dataset = op.run(dataset)

        for data in new_dataset:
            for k in data:
                logger.info(f"{k}: {data[k]}")
            self.assertIn(output_key, data[Fields.batch_meta])
            self.assertNotEqual(data[Fields.batch_meta][output_key], '')

        self.assertEqual(len(new_dataset), len(samples))

    def test_default_aggregator(self):
        samples = [
            {
                Fields.meta: [
                    {MetaKeys.event_description: "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {MetaKeys.event_description: "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {MetaKeys.event_description: '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {MetaKeys.event_description: '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {MetaKeys.event_description: '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]
        op = NestedAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
        )
        self._run_helper(op, samples)
    
    def test_input_output(self):
        samples = [
            {
                Fields.meta: [
                    {'sub_docs': "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {'sub_docs': "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {'sub_docs': '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {'sub_docs': '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {'sub_docs': '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]
        op = NestedAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            input_key='sub_docs',
            output_key='text'
        )
        self._run_helper(op, samples, output_key='text')

    def test_max_token_num_1(self):
        samples = [
            {
                Fields.meta: [
                    {MetaKeys.event_description: "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {MetaKeys.event_description: "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {MetaKeys.event_description: '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {MetaKeys.event_description: '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {MetaKeys.event_description: '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]
        op = NestedAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            max_token_num=2
        )
        self._run_helper(op, samples)

    def test_max_token_num_2(self):
        samples = [
            {
                Fields.meta: [
                    {MetaKeys.event_description: "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {MetaKeys.event_description: "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {MetaKeys.event_description: '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {MetaKeys.event_description: '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {MetaKeys.event_description: '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]
        op = NestedAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            max_token_num=90
        )
        self._run_helper(op, samples)

    def test_max_token_num_3(self):
        samples = [
            {
                Fields.meta: [
                    {MetaKeys.event_description: "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {MetaKeys.event_description: "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {MetaKeys.event_description: '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {MetaKeys.event_description: '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {MetaKeys.event_description: '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]
        op = NestedAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            max_token_num=200
        )
        self._run_helper(op, samples)

if __name__ == '__main__':
    unittest.main()
