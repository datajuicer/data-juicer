import json
import os
import tempfile
import unittest
from pathlib import Path

import torch.distributions
from transformers import BertTokenizer

from data_juicer.analysis.collector import TextTokenDistCollector

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

class TextTokenDistCollectorTest(DataJuicerTestCaseBase):

    test_data_path = os.path.join(os.path.dirname(os.path.realpath(__file__)),
                                  '..',
                                  '..',
                                  'demos',
                                  'data',
                                  'demo-dataset.jsonl')

    tokenizer_model = 'EleutherAI/pythia-6.9b-deduped'

    @classmethod
    def tearDownClass(cls) -> None:
        super().tearDownClass(cls.tokenizer_model)

    def test_basic_func(self):
        collector = TextTokenDistCollector(self.tokenizer_model)
        dist = collector.collect(self.test_data_path, 'text')
        self.assertIsInstance(dist, torch.distributions.Categorical)


class LocalTextTokenDistCollectorTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        vocab = self.root / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\n", encoding="utf-8")
        BertTokenizer(str(vocab)).save_pretrained(tmp.name)
        self.collector = TextTokenDistCollector(tmp.name)

    def check_distribution(self, texts):
        path = self.root / "data.jsonl"
        path.write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
        dist = self.collector.collect(str(path), "text")
        expected = torch.zeros(self.collector.vocab_size)
        expected[self.collector.tokenizer.convert_tokens_to_ids("a")] = 0.75
        expected[self.collector.tokenizer.convert_tokens_to_ids("b")] = 0.25
        torch.testing.assert_close(dist.probs, expected)

    def test_nonempty_first_batch(self):
        self.check_distribution(["a a b", "a"] + [""] * 1000)

    def test_empty_first_batch(self):
        # The first 1,000 rows fill the default datasets.map writer batch.
        self.check_distribution([""] * 1000 + ["a a b", "a"])


if __name__ == '__main__':
    unittest.main()
