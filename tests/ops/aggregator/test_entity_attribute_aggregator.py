import unittest
from unittest.mock import patch

from loguru import logger

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.aggregator import EntityAttributeAggregator
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, skip_if_from_fork
from data_juicer.utils.constant import DEFAULT_API_MODEL, Fields, BatchMetaKeys, MetaKeys


class EntityAttributeAggregatorUnitTest(DataJuicerTestCaseBase):
    """Pure logic tests that do not require an external API."""

    def test_parse_output_extracts_attribute_section(self):
        op = EntityAttributeAggregator(
            api_model="any-model",
            entity="李莲花",
            attribute="身份背景",
        )
        self.assertEqual(
            op.parse_output("# 李莲花\n## 身份背景\n旧身份是李相夷。"),
            "旧身份是李相夷。",
        )

    def test_parse_output_multiword_entity_and_attribute(self):
        op = EntityAttributeAggregator(
            api_model="any-model",
            entity="Harry Potter",
            attribute="early life",
        )
        self.assertEqual(
            op.parse_output("# Harry Potter\n## early life\nRaised by the Dursleys."),
            "Raised by the Dursleys.",
        )

    def test_parse_output_entity_with_regex_characters(self):
        op = EntityAttributeAggregator(
            api_model="any-model",
            entity="C++",
            attribute="history",
        )
        self.assertEqual(
            op.parse_output("# C++\n## history\nCreated by Bjarne Stroustrup."),
            "Created by Bjarne Stroustrup.",
        )

    def test_parse_output_returns_empty_for_unformatted_input(self):
        op = EntityAttributeAggregator(
            api_model="any-model",
            entity="李莲花",
            attribute="身份背景",
        )
        self.assertEqual(op.parse_output("not formatted"), "")

    def test_validates_required_fields(self):
        with self.assertRaises(ValueError):
            EntityAttributeAggregator(entity=None, attribute="身份背景")

    def test_resumes_only_missing_attributes(self):
        op = EntityAttributeAggregator(api_model="any-model", entity="Ada", attribute="work", num_proc=1)
        dataset = Dataset.from_list([
            {Fields.meta: [{op.input_key: "a"}], Fields.batch_meta: {op.output_key: "saved", "id": 1}},
            {Fields.meta: [{op.input_key: "b"}], Fields.batch_meta: {"id": 2}},
            {Fields.meta: [{op.input_key: "c"}], Fields.batch_meta: None},
            {Fields.meta: [{op.input_key: "d"}], Fields.batch_meta: {op.output_key: "", "id": 4}},
        ])
        with patch.object(op, "attribute_summary", side_effect=["second", "third"]) as summarize:
            result = op.run(dataset)
            self.assertEqual([call.args[0] for call in summarize.call_args_list], [["b"], ["c"]])
            summarize.reset_mock()
            self.assertEqual(op.run(result).to_list(), result.to_list())
            summarize.assert_not_called()
        self.assertEqual(
            [row[Fields.batch_meta] for row in result],
            [
                {op.output_key: "saved", "id": 1},
                {op.output_key: "second", "id": 2},
                {op.output_key: "third", "id": None},
                {op.output_key: "", "id": 4},
            ],
        )

    def test_empty_group_before_first_attribute(self):
        op = EntityAttributeAggregator(
            api_model="any-model", entity="Ada", attribute="work", output_key="summary", num_proc=1
        )
        for initial in (None, {"summary": None}):
            with self.subTest(initial=initial):
                dataset = Dataset.from_list([
                    {Fields.meta: [], Fields.batch_meta: initial},
                    {Fields.meta: [{op.input_key: "a"}, {op.input_key: "b"}], Fields.batch_meta: initial},
                ])
                with patch.object(op, "attribute_summary", return_value="combined") as summarize:
                    result = op.run(dataset)
                    summarize.assert_called_once_with(["a", "b"], rank=None)
                self.assertEqual(list(result[Fields.batch_meta]), [initial, {"summary": "combined"}])

    def test_skips_missing_metadata_in_a_group(self):
        op = EntityAttributeAggregator(
            api_model="any-model",
            entity="李莲花",
            attribute="身份背景",
            input_key=MetaKeys.event_description,
        )
        sample = {
            Fields.meta: [{}, {op.input_key: "first"}, None, {op.input_key: None}, {op.input_key: "last"}],
            Fields.batch_meta: {},
        }
        with patch.object(op, "attribute_summary", return_value="result") as summarize:
            op.process_single(sample)
            summarize.assert_called_once_with(["first", "last"], rank=None)
        self.assertEqual(sample[Fields.batch_meta][op.output_key], "result")


@skip_if_from_fork("Skipping API-based test because running from a fork repo")
class EntityAttributeAggregatorTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, output_key=BatchMetaKeys.entity_attribute):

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
        op = EntityAttributeAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            attribute='主要经历'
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
        op = EntityAttributeAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            attribute='身份背景',
            input_key='sub_docs',
            output_key='text'
        )
        self._run_helper(op, samples, output_key='text')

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
        op = EntityAttributeAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            attribute='身份背景',
            max_token_num=200
        )
        self._run_helper(op, samples)

    def test_word_limit_num(self):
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
        op = EntityAttributeAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            attribute='身份背景',
            word_limit=20
        )
        self._run_helper(op, samples)


    def test_example_prompt(self):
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
        example_prompt=(
            '- 例如，根据相关文档总结`孙悟空`的`另外身份`，样例如下：\n'
            '`孙悟空`的`另外身份`总结：\n'
            '# 孙悟空\n'
            '## 另外身份\n'
            '孙行者、齐天大圣、美猴王\n'
        )
        op = EntityAttributeAggregator(
            api_model=DEFAULT_API_MODEL,
            sampling_params={'enable_thinking': False},
            entity='李莲花',
            attribute='另外身份',
            example_prompt=example_prompt,
            word_limit=20
        )
        self._run_helper(op, samples)


if __name__ == '__main__':
    unittest.main()
