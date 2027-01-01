import unittest
import json
import os
import tempfile

import datasets
from datasets import ClassLabel, Features

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.base_op import convert_dict_list_to_list_dict
from data_juicer.ops.grouper.naive_grouper import NaiveGrouper
from data_juicer.ops.grouper.naive_reverse_grouper import NaiveReverseGrouper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase
from data_juicer.utils.constant import Fields


class NaiveReverseGrouperTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, target, meta_target=None, meta_path=None):
        dataset = Dataset.from_list(samples)
        new_dataset = op.run(dataset)

        for d, t in zip(new_dataset, target):
            self.assertEqual(d['text'], t['text'])
        
        if meta_target is not None:
            batch_meta = []
            with open(meta_path) as f:
                for line in f.readlines():
                    batch_meta.append(json.loads(line))
            self.assertEqual(batch_meta, meta_target)
            os.remove(meta_path)

    def test_one_batched_sample(self):

        ds_list = [
            {
                'text':[
                    "Today is Sunday and it's a happy day!",
                    "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                    'ces fonctionnalités sont conçues simultanément.',
                    '欢迎来到阿里巴巴！'
                ]
            }
        ]

        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]

        op = NaiveReverseGrouper()
        self._run_helper(op, ds_list, tgt_list)


    def test_two_batch_sample(self):

        ds_list = [
            {
                'text':[
                    "Today is Sunday and it's a happy day!",
                    "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                    'ces fonctionnalités sont conçues simultanément.'
                ]
            },
            {
                'text':[
                    '欢迎来到阿里巴巴！'
                ]
            }
        ]

        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
        ]

        op = NaiveReverseGrouper()
        self._run_helper(op, ds_list, tgt_list)
    
    def test_rm_unbatched_keys1(self):
        ds_list = [
            {
                'text':[
                    "Today is Sunday and it's a happy day!",
                    "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                    'ces fonctionnalités sont conçues simultanément.'
                ],
                Fields.batch_meta: {'batch_size': 2},
            }
        ]

        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                'ces fonctionnalités sont conçues simultanément.'
            }
        ]

        op = NaiveReverseGrouper()
        self._run_helper(op, ds_list, tgt_list)

    def test_rm_unbatched_keys2(self):
        ds_list = [
            {
                'text':[
                    '欢迎来到阿里巴巴！'
                ],
                'query':[
                    'Can I help you?'
                ],
                Fields.batch_meta: {
                    'response':[
                        'No',
                        'Yes'
                    ],
                    'batch_size': 1,
                }
            },
            {
                'text':[
                    'Can I help you?'
                ],
                'query':[
                    '欢迎来到阿里巴巴！'
                ],
                Fields.batch_meta: {
                    'response':[
                        'No',
                        'Yes'
                    ],
                    'batch_size': 1,
                }
            }
        ]

        target = [
            {
                'text': '欢迎来到阿里巴巴！',
                'query': 'Can I help you?',
            },
            {
                'text': 'Can I help you?',
                'query': '欢迎来到阿里巴巴！',
            },
        ]

        target_meta = [
            {
                'response':[
                    'No',
                    'Yes'
                ],
                'batch_size': 1,
            },
            {
                'response':[
                    'No',
                    'Yes'
                ],
                'batch_size': 1,
            }
        ]

        export_path = '__dj__naive_reverse_grouper_test_file.jsonl'
        op = NaiveReverseGrouper(export_path)
        self._run_helper(op, ds_list, target,
            meta_target=target_meta,
            meta_path=export_path)

    @staticmethod
    def _batched_rows():
        return [
            {
                'text': ['a', 'b'],
                'meta': [{'lang': 'en', 'score': 1}, {'lang': None, 'score': None}],
                'images': [['a.jpg'], []],
                Fields.batch_meta: {'summary': '总结', 'batch_size': 2},
            },
            {
                'text': ['c'],
                'meta': [{'lang': 'zh', 'score': 3}],
                'images': [['c1.jpg', 'c2.jpg']],
                Fields.batch_meta: {'summary': None, 'batch_size': 1},
            },
        ]

    @staticmethod
    def _legacy_unbatch(rows):
        samples = []
        for row in rows:
            row = {k: v for k, v in row.items() if k != Fields.batch_meta}
            samples.extend(convert_dict_list_to_list_dict(row))
        return samples

    def test_arrow_split_keeps_values_types_and_batch_meta(self):
        dataset = Dataset.from_list(self._batched_rows())
        with tempfile.TemporaryDirectory() as tmp:
            export_path = os.path.join(tmp, 'meta', 'batch_meta.jsonl')
            op = NaiveReverseGrouper(export_path)
            self.assertIsInstance(op.process(dataset), datasets.Dataset)
            result = op.run(dataset)
            with open(export_path, encoding='utf-8') as f:
                metas = [json.loads(line) for line in f]

        self.assertEqual(result.to_list(), self._legacy_unbatch(dataset.to_list()))
        self.assertEqual(result.features, Features({name: dataset.features[name].feature
                                                    for name in ('text', 'meta', 'images')}))
        self.assertEqual(metas, [{'summary': '总结', 'batch_size': 2}, {'summary': None, 'batch_size': 1}])

    def test_arrow_split_follows_index_mapping(self):
        dataset = Dataset.from_list(self._batched_rows()).select([1, 0])
        result = NaiveReverseGrouper().run(dataset)
        self.assertEqual([row['text'] for row in result], ['c', 'a', 'b'])
        self.assertEqual(result.to_list(), self._legacy_unbatch(dataset.to_list()))

    def test_round_trip_with_naive_grouper(self):
        rows = [
            {'text': 'a', 'meta': {'k': 1, 's': None}, 'images': ['x.jpg'], 'n': 1},
            {'text': 'b', 'meta': {'k': None, 's': 'q'}, 'images': [], 'n': 2},
            {'text': 'c', 'meta': {'k': 3, 's': 'r'}, 'images': ['y.jpg', 'z.jpg'], 'n': None},
        ]
        dataset = Dataset.from_list(rows)
        result = NaiveReverseGrouper().run(NaiveGrouper().run(dataset))
        self.assertEqual(result.to_list(), rows)
        self.assertEqual(result.features, dataset.features)

    def test_arrow_split_fingerprint_follows_input(self):
        dataset = Dataset.from_list(self._batched_rows())
        op = NaiveReverseGrouper()
        first = op.process(dataset)._fingerprint
        self.assertEqual(op.process(dataset)._fingerprint, first)
        self.assertNotEqual(op.process(dataset.select([1, 0]))._fingerprint, first)
        self.assertNotEqual(first, dataset._fingerprint)

    def test_arrow_split_keeps_item_features(self):
        features = Features({'label': datasets.List(ClassLabel(names=['neg', 'pos']))})
        dataset = Dataset(datasets.Dataset.from_dict({'label': [[0, 1], [1]]}, features=features))
        result = NaiveReverseGrouper().run(dataset)
        self.assertEqual(result.features['label'], ClassLabel(names=['neg', 'pos']))
        self.assertEqual(result['label'], [0, 1, 1])

    def test_other_inputs_are_split_row_by_row(self):
        rows = self._batched_rows()
        self.assertEqual(NaiveReverseGrouper().process(rows), self._legacy_unbatch(rows))

        uneven = Dataset.from_list([{'text': ['a', 'b'], 'query': ['q1', 'q2', 'q3']}])
        result = NaiveReverseGrouper().process(uneven)
        self.assertIsInstance(result, list)
        self.assertEqual(result, self._legacy_unbatch(uneven.to_list()))

    def test_empty_dataset_result_is_unchanged(self):
        dataset = Dataset.from_list(self._batched_rows()).select([])
        result = NaiveReverseGrouper().run(dataset)
        self.assertEqual(len(result), 0)
        self.assertEqual(result.column_names, [])


if __name__ == '__main__':
    unittest.main()