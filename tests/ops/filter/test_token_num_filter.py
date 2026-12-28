import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from data_juicer.core.data import NestedDataset as Dataset

from data_juicer.ops.filter.token_num_filter import TokenNumFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class TokenNumFilterTest(DataJuicerTestCaseBase):

    def test_local_tokenizer_without_model_config(self):
        from transformers import AutoProcessor, BertTokenizerFast

        with (
            TemporaryDirectory() as temp_dir,
            patch.object(AutoProcessor, "from_pretrained", wraps=AutoProcessor.from_pretrained) as load_processor,
        ):
            vocab = Path(temp_dir) / "vocab.txt"
            vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nlocal\ncache\n!\n")
            tokenizer = BertTokenizerFast(vocab_file=str(vocab))
            for name in ("media", "git", "training", "adapter", "processor"):
                with self.subTest(name=name):
                    path = Path(temp_dir) / name
                    tokenizer.save_pretrained(path)
                    if name == "training":
                        (path / "training_args.bin").touch()
                    elif name == "adapter":
                        (path / "adapter_model.safetensors").touch()
                    elif name == "processor":
                        config = path / "tokenizer_config.json"
                        settings = json.loads(config.read_text())
                        settings["processor_class"] = "SmolVLMProcessor"
                        config.write_text(json.dumps(settings))

                    dataset = Dataset.from_list([{"text": "Local cache!"}, {"text": "Cache"}])
                    op = TokenNumFilter(hf_tokenizer=str(path), min_num=3, max_num=3, num_proc=1)
                    result = dataset.process(op)
                    load_processor.assert_not_called()
                    self.assertEqual(list(result["text"]), ["Local cache!"])
                    self.assertEqual(result[0][Fields.stats][StatsKeys.num_token], 3)

    def test_invalid_local_tokenizer_still_raises(self):
        with TemporaryDirectory() as temp_dir:
            op = TokenNumFilter(hf_tokenizer=temp_dir, skip_op_error=False)
            with self.assertRaises((ValueError, OSError)):
                op.compute_stats({"text": ["Cache"], Fields.stats: [{}]})

    def test_corrupt_local_tokenizer_still_raises(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "media"
            path.mkdir()
            (path / "tokenizer_config.json").write_text("{")
            op = TokenNumFilter(hf_tokenizer=str(path), skip_op_error=False)
            with self.assertRaises(json.JSONDecodeError):
                op.compute_stats({"text": ["Cache"], Fields.stats: [{}]})

    def test_token_num(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': '你好，请问你是谁'
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [
            10,
            8,
            9,
            31,
            14,
            12,
        ]
        ds = Dataset.from_list(ds_list)
        op = TokenNumFilter()
        ds = ds.add_column(Fields.stats, [{}] * len(ds))
        ds = ds.map(op.compute_stats)
        stats = ds[Fields.stats]
        self.assertEqual([item[StatsKeys.num_token] for item in stats], tgt_list)

    def test_token_num_filter(self):
        ds_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': 'Do you need a cup of coffee?'
            },
            {
                'text': '你好，请问你是谁'
            },
            {
                'text':
                "Sur la plateforme MT4, plusieurs manières d'accéder à "
                'ces fonctionnalités sont conçues simultanément.'
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        tgt_list = [
            {
                'text': "Today is Sunday and it's a happy day!"
            },
            {
                'text': '欢迎来到阿里巴巴！'
            },
            {
                'text':
                'This paper proposed a novel method on LLM pretraining.'
            },
        ]
        ds = Dataset.from_list(ds_list)
        tgt_list = Dataset.from_list(tgt_list)
        op = TokenNumFilter(min_num=10, max_num=20)
        ds = ds.add_column(Fields.stats, [{}] * len(ds))
        ds = ds.map(op.compute_stats)
        ds = ds.filter(op.process)
        self.assertEqual(ds['text'], tgt_list['text'])


if __name__ == '__main__':
    unittest.main()
