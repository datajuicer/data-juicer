import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
from datasets import ClassLabel, Features, Value
from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.base_op import Deduplicator
from data_juicer.ops.deduplicator import document_deduplicator

from data_juicer.ops.deduplicator.document_deduplicator import \
    DocumentDeduplicator
from data_juicer.utils.cache_utils import DatasetCacheControl
from data_juicer.utils.constant import Fields, HashKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class DocumentDeduplicatorTest(DataJuicerTestCaseBase):
    def test_projected_hashes_preserve_rows_and_features(self):
        dataset = Dataset.from_dict(
            {"text": [" Cats 123!", "公式。", "cats 456?", ""], "label": [1, 0, 0, 1]},
            features=Features({"text": Value("large_string"), "label": ClassLabel(names=["math", "other"])}),
            split="train",
        )
        op = DocumentDeduplicator(lowercase=True, ignore_non_character=True, batch_size=2, skip_op_error=True)
        with patch.object(op, "runtime_np", return_value=None):
            with patch.object(DocumentDeduplicator, "_map_hashes", Deduplicator._map_hashes):
                expected = op.run(dataset, reduce=False)
            actual = op.run(dataset, reduce=False)

        self.assertEqual(actual.features, expected.features)
        self.assertEqual(actual.split, expected.split)
        self.assertEqual(actual.format, expected.format)
        self.assertEqual(actual.to_list(), expected.to_list())
        self.assertEqual(actual[HashKeys.hash][0], actual[HashKeys.hash][2])
        self.assertEqual(
            actual.data.column("label").chunk(0).buffers()[1].address,
            dataset.data.column("label").chunk(0).buffers()[1].address,
        )

    def test_projected_hashing_defers_to_existing_row_mapping(self):
        op = DocumentDeduplicator()
        dataset = Dataset.from_dict({"text": ["one", "two"], "id": [1, 2]})
        variants = (
            Dataset.from_dict({"text": [str(i) for i in range(12)]}).select([11, 0]),
            dataset.with_format("numpy"),
            dataset.with_format(None, columns=["text"]),
            dataset.add_column(HashKeys.hash, ["given", "given"]),
            Dataset.from_dict({"text": ["one", None]}),
            Dataset.from_dict({"text": [None, "one", "two"]}).select([2, 0]),
        )
        for fallback in variants:
            with self.subTest(format=fallback.format, columns=fallback.column_names):
                with patch.object(Deduplicator, "_map_hashes", return_value=fallback) as map_rows:
                    self.assertIs(op._map_hashes(fallback), fallback)
                    map_rows.assert_called_once_with(fallback)

    def test_indexed_projection_preserves_logical_rows_payload_and_cache(self):
        with DatasetCacheControl(on=True), tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input"
            Dataset.from_dict(
                {"text": [" Cats 123!", "公式。", None, "cats 456?"], "id": [0, 1, 2, 3]},
                split="train",
            ).save_to_disk(path)
            source = Dataset.load_from_disk(path).with_format(None, columns=["id", "text"])
            indexed = source.select([3, 1, 0, 3])
            op = DocumentDeduplicator(lowercase=True, ignore_non_character=True, batch_size=2)
            with (
                patch.object(op, "runtime_np", return_value=None),
                patch.object(
                    document_deduplicator, "_hash_document", wraps=document_deduplicator._hash_document
                ) as hash_text,
            ):
                mapped = op.run(indexed, reduce=False)
                self.assertEqual(hash_text.call_count, 3)
                self.assertEqual(mapped.split, indexed.split)
                self.assertEqual(mapped.format["columns"], sorted(mapped.column_names))
                self.assertEqual(mapped.remove_columns(HashKeys.hash).to_list(), indexed.to_list())
                self.assertEqual(
                    mapped.data.column("id").chunk(0).buffers()[1].address,
                    source.data.column("id").chunk(0).buffers()[1].address,
                )
                retained, pairs = op.process(mapped, show_num=1)
                self.assertEqual(retained["id"][:], [3, 1])
                self.assertEqual([row["id"] for row in next(iter(pairs.values()))], [3, 0])

                shards = list(path.glob("cache-*.arrow"))
                self.assertEqual(len(shards), 1)
                with pa.memory_map(str(shards[0]), "r") as stream:
                    self.assertEqual(pa.ipc.open_stream(stream).schema.names, [HashKeys.hash])
                modified = shards[0].stat().st_mtime_ns
                self.assertEqual(op.run(indexed, reduce=False).to_list(), mapped.to_list())
                self.assertEqual(shards[0].stat().st_mtime_ns, modified)
                reordered = op.run(source.select([0, 1, 3, 0, 3]), reduce=False)
                self.assertEqual(reordered["id"][:], [0, 1, 3, 0, 3])
                self.assertEqual(hash_text.call_count, 3)
                self.assertEqual(list(path.glob("cache-*.arrow")), shards)
                self.assertEqual(shards[0].stat().st_mtime_ns, modified)

                subset = op.run(source.select([3, 1, 3]), reduce=False)
                self.assertEqual(subset["id"][:], [3, 1, 3])
                self.assertEqual(hash_text.call_count, 5)
                self.assertEqual(len(list(path.glob("cache-*.arrow"))), 2)

                contiguous = op.run(source.select([1, 0, 1]), reduce=False)
                self.assertEqual(contiguous["id"][:], [1, 0, 1])
                self.assertEqual(contiguous[HashKeys.hash][:], [mapped[i][HashKeys.hash] for i in (1, 2, 1)])
                self.assertEqual(hash_text.call_count, 7)
                self.assertEqual(len(list(path.glob("cache-*.arrow"))), 3)

    def test_failed_batch_retries_with_sample_level_error_handling(self):
        dataset = Dataset.from_dict(
            {
                "text": ["one", "broken", "two"],
                "id": [1, 2, 3],
                Fields.source_file: ["input"] * 3,
                Fields.stats: [{"score": 1}] * 3,
            }
        )
        op = DocumentDeduplicator(skip_op_error=True)
        original_hash = document_deduplicator._hash_document

        def fail_one_hash(text, *args):
            if text == "broken":
                raise ValueError("test digest error")
            return original_hash(text, *args)

        with (
            patch.object(op, "runtime_np", return_value=None),
            patch.object(document_deduplicator, "_hash_document", fail_one_hash),
        ):
            actual = op.run(dataset, reduce=False)

        self.assertEqual(actual["id"][:], [1, 3])
        self.assertEqual(actual["text"][:], ["one", "two"])

    def test_projected_cache_reuses_each_normalization_mode(self):
        with DatasetCacheControl(on=True), tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input"
            rows = {"text": [" Cat 12!", "cat 34?"], "label": [1, 2]}
            Dataset.from_dict(rows).save_to_disk(source)
            dataset = Dataset.load_from_disk(source)

            def map_texts(normalize):
                op = DocumentDeduplicator(lowercase=normalize, ignore_non_character=normalize)
                with patch.object(op, "runtime_np", return_value=None):
                    return op.run(dataset, reduce=False)

            def cache_files(dataset):
                return {
                    path.name: path.stat().st_mtime_ns
                    for entry in dataset.cache_files
                    if (path := Path(entry["filename"])).name.startswith("cache-")
                }

            literal = map_texts(False)
            normalized = map_texts(True)
            initial = cache_files(normalized)
            replay = map_texts(True)
            self.assertTrue(initial)
            self.assertEqual(initial, cache_files(replay))
            self.assertTrue(cache_files(literal).keys().isdisjoint(initial))
            literal_first, literal_second = literal[HashKeys.hash][:]
            normalized_first, normalized_second = normalized[HashKeys.hash][:]
            self.assertNotEqual(literal_first, literal_second)
            self.assertEqual(normalized_first, normalized_second)
            self.assertEqual(normalized.to_list(), replay.to_list())

    def test_trace_limit_keeps_largest_groups_and_breaks_ties_by_first_row(self):
        hashes = ["first", "singleton", "tied", "largest", "tied", "first", "largest", "largest"]
        dataset = Dataset.from_dict({HashKeys.hash: hashes, "id": list(range(len(hashes)))})
        op = DocumentDeduplicator()

        retained, pairs = op.process(dataset, show_num=2)
        self.assertEqual(retained["id"][:], [0, 1, 2, 3])
        self.assertEqual(
            {value: [row["id"] for row in rows] for value, rows in pairs.items()},
            {"largest": [3, 6], "first": [0, 5]},
        )

        untraced, pairs = op.process(dataset, show_num=0)
        self.assertEqual(untraced.to_list(), retained.to_list())
        self.assertEqual(pairs, {})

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


if __name__ == '__main__':
    unittest.main()
