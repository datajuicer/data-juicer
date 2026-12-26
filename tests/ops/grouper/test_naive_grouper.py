import unittest
from itertools import count

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.grouper.naive_grouper import NaiveGrouper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class NaiveGrouperTest(DataJuicerTestCaseBase):

    def _run_helper(self, op, samples, target):
        dataset = Dataset.from_list(samples)
        new_dataset = op.run(dataset)

        for d, t in zip(new_dataset, target):
            self.assertEqual(d['text'], t['text'])

    def test_keeps_transformed_text_and_labels_together(self):
        # Model an on-the-fly augmentation that yields a new pair on each read.
        versions = count()

        def augment(batch):
            texts = [f"{key}-{next(versions)}" for key in batch["id"]]
            return {"id": batch["id"], "text": texts, "label": [text.upper() for text in texts]}

        dataset = Dataset.from_dict({"id": ["a", "b", "c"]}).select([2, 0, 2])
        grouped = NaiveGrouper().run(dataset.with_transform(augment))

        self.assertEqual(len(grouped), 1)
        group = grouped[0]
        self.assertEqual(group["id"], ["c", "a", "c"])
        self.assertEqual(group["label"], [text.upper() for text in group["text"]])

    def test_keeps_selected_rows_and_nullable_columns(self):
        dataset = Dataset.from_dict({"text": ["a", "b", "c"], "meta": [{"id": 1}, None, {"id": 3}]})
        grouped = NaiveGrouper().run(dataset.select([1, 2, 1]))
        self.assertEqual(grouped.to_list(), [{"text": ["b", "c", "b"], "meta": [None, {"id": 3}, None]}])

    def test_naive_group(self):

        ds_list = [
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
        tgt_list = [
            {
                'text':[
                    "Today is Sunday and it's a happy day!",
                    "Sur la plateforme MT4, plusieurs manières d'accéder à \n"
                    'ces fonctionnalités sont conçues simultanément.',
                    '欢迎来到阿里巴巴！'
                ]
            }
        ]

        op = NaiveGrouper()
        self._run_helper(op, ds_list, tgt_list)

if __name__ == '__main__':
    unittest.main()
