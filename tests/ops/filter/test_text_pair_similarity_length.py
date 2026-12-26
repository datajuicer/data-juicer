import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import CLIPConfig, CLIPModel, CLIPTokenizer

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.text_pair_similarity_filter import TextPairSimilarityFilter
from data_juicer.utils.constant import Fields, StatsKeys


class TextPairLengthTest(unittest.TestCase):
    def setUp(self):
        # Leave room for three words plus CLIP's start and end tokens.
        layer = dict(hidden_size=8, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2)
        config = CLIPConfig(
            text_config=dict(**layer, vocab_size=4, max_position_embeddings=5, bos_token_id=2, eos_token_id=3),
            vision_config=layer,
            projection_dim=8,
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            model = CLIPModel(config).eval()
        with tempfile.TemporaryDirectory() as tmp:
            vocab = Path(tmp) / "vocab.json"
            merges = Path(tmp) / "merges.txt"
            vocab.write_text(json.dumps({"a</w>": 0, "b</w>": 1, "<|startoftext|>": 2, "<|endoftext|>": 3}))
            merges.write_text("#version: 0.2\n")
            tokenizer = CLIPTokenizer(str(vocab), str(merges), model_max_length=32)

        self.op = TextPairSimilarityFilter(text_key_second="target", accelerator="cpu", skip_op_error=True)
        loader = patch("data_juicer.ops.filter.text_pair_similarity_filter.get_model", return_value=(model, tokenizer))
        loader.start()
        self.addCleanup(loader.stop)

    def score(self, first, second):
        sample = {"text": first, "target": second, Fields.stats: {}}
        self.op.compute_stats(sample)
        self.assertEqual((sample["text"], sample["target"]), (first, second))
        return sample[Fields.stats][StatsKeys.text_pair_similarity][0]

    def test_at_limit(self):
        self.assertAlmostEqual(self.score("a b a", "a b a"), 1.0, places=5)

    def test_long_text_on_either_side(self):
        expected = self.score("a b a", "b")
        for first, second in [("a b a b a", "b"), ("b", "a b a b a")]:
            with self.subTest(first=first, second=second):
                self.assertAlmostEqual(self.score(first, second), expected, places=5)

    def test_overlong_pair_survives_error_skipping(self):
        dataset = NestedDataset.from_dict({"text": ["a b a b a", "b"], "target": ["b", "a"], Fields.stats: [{}, {}]})
        scored = dataset.map(self.op.compute_stats, num_proc=1)
        self.assertEqual(list(scored["text"]), ["a b a b a", "b"])
