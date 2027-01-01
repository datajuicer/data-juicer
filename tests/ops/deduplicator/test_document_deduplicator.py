import unittest
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.deduplicator.document_deduplicator import \
    DocumentDeduplicator
from data_juicer.ops.mapper.text_chunk_mapper import TextChunkMapper
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class DocumentDeduplicatorTest(DataJuicerTestCaseBase):

    def test_run_hashes_in_memory_dataset_inline_with_one_worker(self):
        dataset = Dataset.from_dict({
            'id': [7, 3, 5, 2, 9, 1],
            'text': ['gamma', 'alpha', ' gamma ', 'beta', 'alpha', 'beta'],
        })
        op = DocumentDeduplicator(accelerator='cpu', auto_op_parallelism=False, num_proc=1)
        self.assertEqual(dataset.cache_files, [])

        # Observe the map arguments while still executing real hashing and reduction.
        with patch.object(dataset, 'map', wraps=dataset.map) as hash_map:
            result = op.run(dataset)

        hash_map.assert_called_once()
        self.assertIsNone(hash_map.call_args.kwargs['num_proc'])
        self.assertEqual(list(result['id']), [7, 3, 2])
        self.assertEqual(list(result['text']), ['gamma', 'alpha', 'beta'])

    def _run_doc_dedup(self, dataset: Dataset, target_list, op, show_num=0):
        dataset = dataset.map(op.compute_hash)
        dataset, dup_pairs = op.process(dataset, show_num=show_num)
        dataset = dataset.select_columns(column_names=['text'])
        res_list = dataset.to_list()
        self.assertEqual(res_list, target_list)
        return dup_pairs

    def test_english_deduplication(self):
        ds_list = [
            {
                'text': 'Today is Sunday and it\'s a happy day!'
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': 'Today is sunday and it\'s a happy day!'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [{
            'text': 'Today is Sunday and it\'s a happy day!'
        }, {
            'text': 'Do you need a cup of coffee?'
        }, {
            'text': 'Today is sunday and it\'s a happy day!'
        }, {
            'text':
            'This paper proposed a novel method on LLM pretraining.'
        }]
        dataset = Dataset.from_list(ds_list)
        op = DocumentDeduplicator(lowercase=False, ignore_non_character=False)
        dup_pairs = self._run_doc_dedup(dataset, tgt_list, op)
        self.assertEqual(len(dup_pairs), 0)
        
    def test_english_deduplication_with_params(self):
        ds_list = [
            {
                'text': 'Today is Sunday and it\'s a happy day!'
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': 'Today is sunday and it\'s a happy day!'
            },
            {
                'text': 'Today is sunday and it\'s a happy day?'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [{
            'text': 'Today is Sunday and it\'s a happy day!'
        }, {
            'text': 'Do you need a cup of coffee?'
        }, {
            'text':
            'This paper proposed a novel method on LLM pretraining.'
        }]
        dataset = Dataset.from_list(ds_list)
        op = DocumentDeduplicator(lowercase=True, ignore_non_character=True)
        dup_pairs = self._run_doc_dedup(dataset, tgt_list, op)
        self.assertEqual(len(dup_pairs), 0)

    def test_chinese_deduplication(self):
        ds_list = [
            {
                'text': '你好，请问你是谁'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
            {
                'text':
                '第九届会议\n2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1.'
            },
            {
                'text':
                '第九届会议\n2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1.'
            },
            {
                'text':
                '第九届会议\n时间：2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1.'
            },
        ]
        tgt_list = [
            {
                'text': '你好，请问你是谁'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
            {
                'text':
                '第九届会议\n2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1.'
            },
            {
                'text':
                '第九届会议\n时间：2003年7月28日至8月8日\n牙买加金斯敦\n为来自发展中国家的法'
                '律和技术委员会以及财务委员会成员\n参加委员会会议支付费用的方式\n1.'
            },
        ]
        dataset = Dataset.from_list(ds_list)
        op = DocumentDeduplicator(lowercase=False, ignore_non_character=False)
        dup_pairs = self._run_doc_dedup(dataset, tgt_list, op)
        self.assertEqual(len(dup_pairs), 0)
    
    def test_repeated_hashes_across_batches_in_indexed_dataset(self):
        from data_juicer.utils.constant import HashKeys

        # Make the first and last occurrences lie on opposite sides of a batch boundary.
        size = 10003
        ds = Dataset.from_dict({
            "id": list(range(size)),
            HashKeys.hash: [str(i % 10000) for i in range(size)],
        }).select(range(size - 1, -1, -1))
        op = DocumentDeduplicator()
        with patch.object(ds, "select_columns", wraps=ds.select_columns) as project:
            result, pairs = op.process(ds)
        project.assert_called_once_with([HashKeys.hash])
        self.assertEqual(list(result["id"]), list(range(size - 1, 2, -1)))
        self.assertEqual(pairs, {})
        traced, pairs = op.process(ds, show_num=1)
        self.assertEqual(list(result["id"]), list(traced["id"]))
        self.assertEqual([row["id"] for row in pairs["2"]], [10002, 2])

    def test_show_num(self):
        ds_list = [
            {
                'text': 'Today is Sunday and it\'s a happy day!'
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': 'Today is sunday and it\'s a happy day!'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [{
            'text': 'Today is Sunday and it\'s a happy day!'
        }, {
            'text': 'Do you need a cup of coffee?'
        }, {
            'text': 'Today is sunday and it\'s a happy day!'
        }, {
            'text':
            'This paper proposed a novel method on LLM pretraining.'
        }]
        dataset = Dataset.from_list(ds_list)
        op = DocumentDeduplicator(lowercase=False, ignore_non_character=False)
        dup_pairs = self._run_doc_dedup(dataset, tgt_list, op, show_num=1)
        self.assertEqual(len(dup_pairs), 1)

    def test_rehash_chunks_that_inherit_the_document_hash(self):
        dataset = Dataset.from_list([
            {'text': 'Alpha intro.\n\nShared footer.'},
            {'text': 'Beta intro.\n\nShared footer.'},
            {'text': 'Alpha intro.\n\nShared footer.'},
        ])
        op = DocumentDeduplicator(accelerator='cpu', auto_op_parallelism=False, num_proc=1)
        chunker = TextChunkMapper(split_pattern='\n\n', accelerator='cpu', auto_op_parallelism=False, num_proc=1)

        dataset = chunker.run(op.run(dataset))
        result = op.run(dataset)

        self.assertEqual(list(result['text']), ['Alpha intro.', 'Shared footer.', 'Beta intro.'])


if __name__ == '__main__':
    unittest.main()
