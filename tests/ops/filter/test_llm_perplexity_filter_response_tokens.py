import json
import math
import tempfile
import unittest
from itertools import product
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import GPT2Tokenizer, PreTrainedTokenizerFast

from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.filter.llm_perplexity_filter import LLMPerplexityFilter
from data_juicer.utils.constant import Fields, StatsKeys
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

MODULE = "data_juicer.ops.filter.llm_perplexity_filter"


def build_tokenizer(bos):
    # "go" is one token with or without a leading space. " ok" is also one token,
    # but a standalone "ok" is two.
    vocab = ["<s>", "Ġ", "o", "k", "g", "?", "Ġo", "Ġok", "Ġg", "Ġgo", "go"]
    merges = [("Ġ", "o"), ("Ġo", "k"), ("Ġ", "g"), ("Ġg", "o"), ("g", "o")]
    tokenizer = Tokenizer(models.BPE(vocab={token: i for i, token in enumerate(vocab)}, merges=merges))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    if bos == "added":
        tokenizer.post_processor = processors.TemplateProcessing(single="<s> $A", special_tokens=[("<s>", 0)])
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer, bos_token=None if bos == "undefined" else "<s>", eos_token="?"
    )


class UnigramModel:
    """Predict " go" and " ok" with high confidence, so only the dialog context is surprising."""

    device = "cpu"

    def __init__(self, tokenizer):
        self.logits = torch.zeros(len(tokenizer))
        self.logits[tokenizer.convert_tokens_to_ids(["Ġgo", "Ġok"])] = 10.0

    def eval(self):
        return self

    def __call__(self, input_ids, labels):
        logits = self.logits.expand(labels.shape[1] - 1, -1)
        return SimpleNamespace(loss=torch.nn.functional.cross_entropy(logits, labels[0, 1:]))


def build_slow_tokenizer(tmp_path):
    # BPE can both merge and split an answer differently after the message separator.
    tokens = "? Ġ o k 6 9 4 Ġo Ġok Ġ6 94 694 ç Į « Ċ ĉ č".split()
    vocab, merges = tmp_path / "vocab.json", tmp_path / "merges.txt"
    vocab.write_text(json.dumps({t: i for i, t in enumerate(tokens)}), encoding="utf-8")
    merges.write_text("#version: 0.2\nĠ o\nĠo k\nĠ 6\n9 4\n6 94\n", encoding="utf-8")
    return GPT2Tokenizer(vocab_file=str(vocab), merges_file=str(merges))


class LLMPerplexityFilterResponseTokensTest(DataJuicerTestCaseBase):
    def test_dialog_perplexity_only_scores_the_last_response(self):
        for response, bos in product(("go", "ok"), ("undefined", "defined", "added")):
            with self.subTest(response=response, bos=bos):
                tokenizer = build_tokenizer(bos)
                model = UnigramModel(tokenizer)
                messages = [
                    {"role": "user", "content": "g k?"},
                    {"role": "assistant", "content": "k"},
                    {"role": "user", "content": "g?"},
                    {"role": "assistant", "content": response},
                ]
                dataset = Dataset.from_list([{"messages": messages, Fields.stats: {}}])

                with patch(f"{MODULE}.prepare_model"), patch(f"{MODULE}.get_model", return_value=(model, tokenizer)):
                    op = LLMPerplexityFilter(max_score=5.0)
                    dataset = dataset.map(op.compute_stats, batch_size=op.batch_size)
                    kept = dataset.filter(op.process, batch_size=op.batch_size)

                expected = torch.exp(-model.logits.log_softmax(dim=0).max()).item()
                actual = dataset[0][Fields.stats][StatsKeys.llm_perplexity]
                self.assertAlmostEqual(actual, expected, delta=expected * 1e-6)
                self.assertEqual(len(kept), 1)

    def test_truncated_dialog_keeps_response_and_trailing_special_token(self):
        for fast in (True, False):
            with self.subTest(fast=fast):
                tokenizer = build_tokenizer("defined")
                tokenizer.backend_tokenizer.post_processor = processors.TemplateProcessing(
                    single="$A ?", special_tokens=[("?", 5)]
                )
                model = Mock(device="cpu")
                model.return_value.loss.item.return_value = 1.0
                messages = [{"role": "user", "content": "g k g k?"}, {"role": "assistant", "content": "go"}]
                wrapped = Mock(wraps=tokenizer, is_fast=fast, bos_token_id=tokenizer.bos_token_id, pad_token="?")
                tokenizer.truncation_side = "left"
                with patch(f"{MODULE}.prepare_model"), patch(f"{MODULE}.get_model", return_value=(model, wrapped)):
                    op = LLMPerplexityFilter(model_params={"max_length": 4})
                    op._loss({"messages": messages})

                go_id = tokenizer.convert_tokens_to_ids("Ġgo")
                labels = model.call_args.kwargs["labels"].tolist()
                self.assertEqual(labels, [[-100, -100, go_id, tokenizer.eos_token_id]])

    def test_blank_response_has_no_loss(self):
        tokenizer = build_tokenizer("defined")
        model = Mock(device="cpu")
        messages = [{"role": "user", "content": "go?"}, {"role": "assistant", "content": "  "}]
        with patch(f"{MODULE}.prepare_model"), patch(f"{MODULE}.get_model", return_value=(model, tokenizer)):
            loss = LLMPerplexityFilter()._loss({"messages": messages})
        model.assert_not_called()
        self.assertTrue(math.isnan(loss))

    def test_slow_dialog_response_split_in_context(self):
        cases = [
            ("ok", ["Ġok"]),
            ("694", ["Ġ6", "94"]),
            ("猫", ["ç", "Į", "«"]),
            ("\nok", ["o", "k"]),
            ("\t694", ["694"]),
            ("\r\nok 694", ["o", "k", "Ġ6", "94"]),
        ]
        for response, expected in cases:
            with self.subTest(response=response), tempfile.TemporaryDirectory() as tmp:
                tokenizer = build_slow_tokenizer(Path(tmp))
                model = Mock(device="cpu")
                model.return_value.loss.item.return_value = 1.0
                messages = [{"role": "user", "content": "??"}, {"role": "assistant", "content": response}]
                with patch(f"{MODULE}.prepare_model"), patch(f"{MODULE}.get_model", return_value=(model, tokenizer)):
                    LLMPerplexityFilter()._loss({"messages": messages})

                labels = model.call_args.kwargs["labels"][0]
                self.assertEqual(tokenizer.convert_ids_to_tokens(labels[labels != -100].tolist()), expected)


if __name__ == "__main__":
    unittest.main()
