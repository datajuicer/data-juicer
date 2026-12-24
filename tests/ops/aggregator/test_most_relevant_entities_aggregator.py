import unittest
from unittest.mock import MagicMock, patch

from loguru import logger

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.aggregator import MostRelevantEntitiesAggregator
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, skip_if_from_fork

from data_juicer.utils.constant import DEFAULT_API_MODEL, Fields, BatchMetaKeys, MetaKeys


class MostRelevantEntitiesAggregatorUnitTest(DataJuicerTestCaseBase):
    """Pure logic tests that do not require an external API."""

    def test_parse_output_extracts_entity_list(self):
        op = MostRelevantEntitiesAggregator(
            api_model="any-model",
            entity="李莲花",
            query_entity_type="人物",
        )
        self.assertEqual(
            list(op.parse_output("## 列表\nrolea, roleb")), ["rolea", "roleb"]
        )

    def test_parse_output_returns_empty_without_entity_list(self):
        op = MostRelevantEntitiesAggregator(
            api_model="any-model",
            entity="李莲花",
            query_entity_type="人物",
        )
        self.assertEqual(list(op.parse_output("no list here")), [])
        self.assertEqual(list(op.parse_output("## 列表\n")), [])

    def test_retries_when_response_has_no_entity_list(self):
        op = MostRelevantEntitiesAggregator(
            api_model="any-model",
            entity="李莲花",
            query_entity_type="人物",
            try_num=2,
        )
        responses = iter(["no list here", "## 列表\nrolea, roleb"])
        model = MagicMock(side_effect=lambda *args, **kwargs: next(responses))
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda text: list(text)
        with patch(
            "data_juicer.ops.aggregator.most_relevant_entities_aggregator.get_model",
            return_value=(model, tokenizer),
        ):
            result = op.query_most_relevant_entities(["doc"])
        self.assertEqual(list(result), ["rolea", "roleb"])
        self.assertEqual(model.call_count, 2)

    def test_validates_required_fields(self):
        with self.assertRaises(ValueError):
            MostRelevantEntitiesAggregator(entity="李莲花", query_entity_type=None)

    def test_skips_missing_metadata_in_a_group(self):
        op = MostRelevantEntitiesAggregator(
            api_model="any-model",
            entity="李莲花",
            query_entity_type="人物",
            input_key=MetaKeys.event_description,
        )
        sample = {
            Fields.meta: [{}, {op.input_key: "first"}, None, {op.input_key: None}, {op.input_key: "last"}],
            Fields.batch_meta: {},
        }
        with patch.object(op, "query_most_relevant_entities", return_value="result") as summarize:
            op.process_single(sample)
            summarize.assert_called_once_with(["first", "last"], rank=None)
        self.assertEqual(sample[Fields.batch_meta][op.output_key], "result")


@skip_if_from_fork("Skipping API-based test because running from a fork repo")
class MostRelevantEntitiesAggregatorTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, output_key=BatchMetaKeys.most_relevant_entities):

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
        
        op = MostRelevantEntitiesAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            query_entity_type='人物'
        )
        self._run_helper(op, samples)
    
    def test_input_output(self):
        samples = [
            {
                Fields.meta: [
                    {'events': "十年前，李相夷十五岁战胜西域天魔成为天下第一高手，十七岁建立四顾门，二十岁问鼎武林盟主，成为传奇人物。"},
                    {'events': "有人视李相夷为中原武林的希望，但也有人以战胜他为目标，包括魔教金鸳盟盟主笛飞声。笛飞声设计加害李相夷的师兄单孤刀，引得李相夷与之一战。"},
                    {'events': '在东海的一艘船上，李相夷独自一人对抗金鸳盟的高手，最终击败了大部分敌人。笛飞声突然出现，两人激战，李相夷在战斗中中毒，最终被笛飞声重伤，船只爆炸，李相夷沉入大海。'},
                    {'events': '十年后，李莲花在一个寒酸的莲花楼内醒来，表现出与李相夷截然不同的性格。他以神医的身份在小镇上行医，但生活贫困。'},
                    {'events': '小镇上的皮影戏摊讲述李相夷和笛飞声的故事，孩子们争论谁赢了。风火堂管事带着人来找李莲花，要求他救治一个“死人”。'}
                ]
            },
        ]

        op = MostRelevantEntitiesAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            query_entity_type='人物',
            input_key='events',
            output_key='relevant_roles'
        )
        self._run_helper(op, samples, output_key='relevant_roles')

    def test_max_token_num(self):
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
        op = MostRelevantEntitiesAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            query_entity_type='人物',
            max_token_num=40
        )
        self._run_helper(op, samples)

if __name__ == '__main__':
    unittest.main()