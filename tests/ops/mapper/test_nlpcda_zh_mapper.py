# flake8: noqa: E501

import unittest

from data_juicer.core import NestedDataset as Dataset
from data_juicer.ops.mapper.nlpcda_zh_mapper import NlpcdaZhMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class AddSuffix:
    def __init__(self, suffix):
        self.suffix = suffix

    def replace(self, text):
        if text == 'unchanged':
            return [text]
        return [text, text + self.suffix]


class NlpcdaZhMapperBatchTest(DataJuicerTestCaseBase):
    def test_batch_expansion_preserves_source_columns(self):
        rows = [
            {'content': 'first', 'id': 1, 'meta': {'tags': ['one']}},
            {'content': 'unchanged', 'id': 2, 'meta': None},
            {'content': 'last', 'id': 3, 'meta': {'tags': []}},
        ]
        for batch_size in (1, 3):
            for sequential in (False, True):
                for keep_original in (False, True):
                    with self.subTest(batch_size=batch_size, sequential=sequential, keep_original=keep_original):
                        op = NlpcdaZhMapper(
                            text_key='content', batch_size=batch_size, num_proc=1,
                            sequential=sequential, keep_original_sample=keep_original,
                        )
                        op.aug_pipeline = [AddSuffix('!'), AddSuffix('?')]
                        suffixes = ('!?',) if sequential else ('!', '?')

                        def variants(row):
                            if row['content'] == 'unchanged':
                                return []
                            return [dict(row, content=row['content'] + suffix) for suffix in suffixes]

                        if batch_size == 1:
                            expected = [result for row in rows
                                        for result in ([row] if keep_original else []) + variants(row)]
                        else:
                            expected = (rows if keep_original else []) + [v for row in rows for v in variants(row)]
                        self.assertEqual(op.run(Dataset.from_list(rows)).to_list(), expected)


@unittest.skip('unknown UnicodeEncodeError')
class NlpaugEnMapperTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()

        self.samples = Dataset.from_dict({
            'text': ['这里一共有5种不同的数据增强方法', '这是不带数字的测试样例'],
            'meta': ['meta information', 'meta information without numbers'],
        })

    def test_create_number_with_sequential_on(self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        create_nums = [method.create_num for method in op.aug_pipeline]
        target_nums = [aug_num + 1] + [2] * (aug_method_num - 1)
        self.assertEqual(create_nums, target_nums)

    def test_create_number_with_sequential_off(self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        create_nums = [method.create_num for method in op.aug_pipeline]
        target_nums = [aug_num + 1] * aug_method_num
        self.assertEqual(create_nums, target_nums)

    def test_number_of_generated_samples_with_sequential_on(self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             (aug_num + 1) * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_number_of_generated_samples_with_sequential_off(self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             (aug_num * aug_method_num + 1) *
                             len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_zero_aug_methods_with_sequential_on(self):
        aug_num = 3
        aug_method_num = 0
        # sequential on
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_zero_aug_methods_with_sequential_off(self):
        aug_num = 3
        aug_method_num = 0
        # sequential off
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_all_aug_methods_with_sequential_on(self):
        aug_num = 3
        aug_method_num = 5
        # sequential on
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
            swap_random_char=True,
            replace_equivalent_num=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             (aug_num + 1) * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_all_aug_methods_with_sequential_off(self):
        aug_num = 3
        aug_method_num = 5
        # sequential off
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
            swap_random_char=True,
            replace_equivalent_num=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             (aug_num * aug_method_num + 1) *
                             len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_number_of_generated_samples_with_sequential_on_remove_original_sample(
            self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            keep_original_sample=False,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             aug_num * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_number_of_generated_samples_with_sequential_off_remove_original_sample(
            self):
        aug_num = 3
        aug_method_num = 3
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            keep_original_sample=False,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(
            len(result['text']),
            aug_num * aug_method_num * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_zero_aug_methods_with_sequential_on_remove_original_sample(self):
        aug_num = 3
        aug_method_num = 0
        # sequential on
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            keep_original_sample=False,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertEqual(len(result['text']), 0)
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_zero_aug_methods_with_sequential_off_remove_original_sample(self):
        aug_num = 3
        aug_method_num = 0
        # sequential off
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            keep_original_sample=False,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertEqual(len(result['text']), 0)
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_all_aug_methods_with_sequential_on_remove_original_sample(self):
        aug_num = 3
        aug_method_num = 5
        # sequential on
        op = NlpcdaZhMapper(
            sequential=True,
            aug_num=aug_num,
            keep_original_sample=False,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
            swap_random_char=True,
            replace_equivalent_num=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(len(result['text']),
                             aug_num * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))

    def test_all_aug_methods_with_sequential_off_remove_original_sample(self):
        aug_num = 3
        aug_method_num = 5
        # sequential off
        op = NlpcdaZhMapper(
            sequential=False,
            aug_num=aug_num,
            keep_original_sample=False,
            replace_similar_word=True,
            replace_homophone_char=True,
            delete_random_char=True,
            swap_random_char=True,
            replace_equivalent_num=True,
        )
        self.assertEqual(len(op.aug_pipeline), aug_method_num)
        result = self.samples.map(op.process)
        self.assertLessEqual(
            len(result['text']),
            aug_num * aug_method_num * len(self.samples['text']))
        self.assertGreaterEqual(len(result['text']), len(self.samples['text']))
        self.assertEqual(len(result['meta']), len(result['text']))


if __name__ == '__main__':
    unittest.main()
