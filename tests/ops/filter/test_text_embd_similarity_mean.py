"""Model-independent checks against the original pairwise cosine calculation."""

import pickle
import unittest
from io import BytesIO
from unittest.mock import call, patch

import numpy as np
import pyarrow.json as paj
import torch
from datasets import Dataset

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.text_embd_similarity_filter import TextEmbdSimilarityFilter
from data_juicer.utils.constant import Fields, StatsKeys


class TextEmbdSimilarityMeanTest(unittest.TestCase):
    def setUp(self):
        with patch("data_juicer.ops.filter.text_embd_similarity_filter.prepare_model", return_value="unused"):
            self.op = TextEmbdSimilarityFilter(min_score=0.2, max_score=0.8)

    def prepare(self, references):
        with patch.object(self.op, "_get_embd", return_value=np.asarray(references, dtype=np.float64)):
            self.op.prepare_valid_feature(Dataset.from_dict({"text": ["reference"] * len(references)}))

    def score(self, query):
        sample = {"text": "candidate", Fields.stats: {}}
        with patch.object(self.op, "_get_embd_single", return_value=query):
            return self.op.compute_stats_single(sample)

    def test_matches_pairwise_cosines(self):
        rng = np.random.default_rng(17)
        references = rng.normal(size=(37, 64))
        references[0] = 0
        references[1] *= 1e-12
        references[2] *= 1e6
        self.prepare(references)
        for dtype in (np.float32, np.float64):
            for scale in (0.0, 1e-12, 1e-9, 1e-8, 1.0, 1e6):
                with self.subTest(dtype=dtype, scale=scale):
                    query = (rng.normal(size=64) * scale).astype(dtype)
                    expected = (
                        torch.nn.functional.cosine_similarity(torch.tensor(query).view(1, -1), torch.tensor(references))
                        .mean()
                        .item()
                    )
                    sample = self.score(query)
                    self.assertAlmostEqual(sample[Fields.stats][StatsKeys.text_embd_similarity], expected, delta=1e-12)
                    self.assertEqual(
                        self.op.process_single(sample),
                        self.op.get_keep_boolean(expected, self.op.min_score, self.op.max_score),
                    )

    def test_mean_is_not_renormalized_and_refreshes(self):
        self.prepare([[1, 0], [-1, 0], [0, 1]])
        self.assertAlmostEqual(self.score([0.0, 1.0])[Fields.stats][StatsKeys.text_embd_similarity], 1 / 3)
        self.prepare([[0, -1]])
        self.assertEqual(self.score([0.0, 1.0])[Fields.stats][StatsKeys.text_embd_similarity], -1)
        self.prepare([])
        self.assertNotIn("mean_normalized_embedding", self.op.valid_feature)

    def test_unusual_query_shapes_keep_original_behavior(self):
        references = np.array([[1.0, 0.0], [0.0, 1.0]])
        self.prepare(references)
        for query in ([1.0], [1.0, 2.0, 3.0], None, [1, 0], [1 + 1j, 0j]):
            with self.subTest(query=query):
                try:
                    expected = (
                        torch.nn.functional.cosine_similarity(torch.tensor(query).view(1, -1), torch.tensor(references))
                        .mean()
                        .item()
                    )
                except (TypeError, RuntimeError):
                    expected = None
                self.assertEqual(self.score(query)[Fields.stats][StatsKeys.text_embd_similarity], expected)

    def test_direct_features_and_cached_score(self):
        self.op.valid_feature = {"embeddings": np.array([[1.0, 0.0]])}
        self.assertEqual(self.score([1.0, 0.0])[Fields.stats][StatsKeys.text_embd_similarity], 1)
        sample = {Fields.stats: {StatsKeys.text_embd_similarity: 0.5}}
        with patch.object(self.op, "_get_embd_single", side_effect=AssertionError("must not embed cached sample")):
            self.assertIs(self.op.compute_stats_single(sample), sample)

    def test_nonfinite_references_remain_nonfinite(self):
        for invalid in (np.nan, np.inf):
            with self.subTest(invalid=invalid):
                self.prepare([[invalid, 1.0], [1.0, 0.0]])
                self.assertTrue(np.isnan(self.score([1.0, 0.0])[Fields.stats][StatsKeys.text_embd_similarity]))

    def test_threshold_decisions(self):
        self.prepare([[1.0, 0.0], [0.0, 1.0]])
        for similarity in (0.2 - 1e-8, 0.2, 0.2 + 1e-8):
            # Add two cancelling references to control the mean's magnitude.
            references = np.array([[1.0, 0.0], [-1.0, 0.0], [similarity * 3, (1 - (similarity * 3) ** 2) ** 0.5]])
            self.prepare(references)
            expected = (
                torch.nn.functional.cosine_similarity(torch.tensor([[1.0, 0.0]]), torch.tensor(references))
                .mean()
                .item()
            )
            sample = self.score([1.0, 0.0])
            self.assertEqual(self.op.process_single(sample), self.op.get_keep_boolean(expected, 0.2, 0.8))

    def test_prepared_features_survive_serialization(self):
        self.prepare([[1.0, 0.0], [0.0, 1.0]])
        self.op.valid_feature = pickle.loads(pickle.dumps(self.op.valid_feature))
        self.assertEqual(self.score([1.0, 0.0])[Fields.stats][StatsKeys.text_embd_similarity], 0.5)


class TextEmbdSimilarityTemplateTest(unittest.TestCase):
    def test_named_fields_take_priority_over_messages(self):
        with patch("data_juicer.ops.filter.text_embd_similarity_filter.get_model") as load:
            encode = load.return_value.encode
            encode.side_effect = lambda text: [1.0, 0.0] if text == "Query: keep." else [0.0, 1.0]
            op = TextEmbdSimilarityFilter(
                is_hf_model=True,
                input_template="Query: {text}.",
                valid_dataset=[{"text": "keep", "messages": [{"content": "keep"}]}],
                min_score=0.5,
            )
            sample = {"text": "drop", "messages": [{"content": "keep"}], Fields.stats: {}}
            op.compute_stats(sample)
            self.assertEqual(sample[Fields.stats][StatsKeys.text_embd_similarity], 0.0)
            self.assertFalse(op.process(sample))

    def test_literals_around_fields(self):
        op = TextEmbdSimilarityFilter(is_hf_model=True, input_template="{{query}} {text}\n")
        self.assertEqual(op._sample_to_text({"text": "hello"}), "{query} hello\n")

    def test_repeated_fields_consume_one_message_each(self):
        op = TextEmbdSimilarityFilter(is_hf_model=True, input_template="{q} {q} {a}")
        sample = {"messages": [{"content": "question"}, {"content": "answer"}]}
        self.assertEqual(op._sample_to_text(sample), "question question answer")

    def test_simple_message_fallback(self):
        op = TextEmbdSimilarityFilter(is_hf_model=True, input_template="{q} {a}")
        sample = {"messages": [{"content": "question"}, {"content": "answer"}]}
        self.assertEqual(op._sample_to_text(sample), "question answer")

    def test_sparse_jsonl_uses_messages_for_null_queries(self):
        rows = BytesIO(
            b'{"text":"0","query":"cat","messages":[{"content":"cat"}]}\n'
            b'{"text":"1","messages":[{"content":"cat"}]}\n'
            b'{"text":"2","messages":[{"content":"dog"}]}\n'
            b'{"text":"3","query":"dog","messages":[{"content":"cat"}]}\n'
        )
        dataset = NestedDataset(paj.read_json(rows, read_options=paj.ReadOptions(use_threads=False)))
        self.assertEqual(list(dataset["query"]), ["cat", None, None, "dog"])
        for template in ("Q: {query}.", "Q: {query:.3s}."):
            with (
                self.subTest(template=template),
                patch("data_juicer.ops.filter.text_embd_similarity_filter.get_model") as load,
            ):
                encode = load.return_value.encode
                encode.side_effect = lambda text: [1.0, 0.0] if text == "Q: cat." else [0.0, 1.0]
                op = TextEmbdSimilarityFilter(
                    is_hf_model=True,
                    input_template=template,
                    valid_dataset=[dataset[0]],
                    min_score=0.5,
                    accelerator="cpu",
                    num_proc=1,
                    skip_op_error=False,
                )
                result = op.run(dataset)
                self.assertEqual(encode.call_args_list, [call("Q: cat.")] * 3 + [call("Q: dog.")] * 2)
                self.assertEqual(list(result["text"]), ["0", "1"])

    def test_falsey_fields_and_null_without_messages(self):
        op = TextEmbdSimilarityFilter(is_hf_model=True, input_template="{query}")
        for value in ("", 0, False):
            sample = {"query": value, "messages": [{"content": "fallback"}]}
            self.assertEqual(op._sample_to_text(sample), str(value))
        for sample in ({"query": None}, {"query": None, "messages": None}, {"query": None, "messages": []}):
            self.assertEqual(op._sample_to_text(sample), "None")

    def test_only_null_columns_use_the_corresponding_message(self):
        op = TextEmbdSimilarityFilter(is_hf_model=True, input_template="{q} {q} {a}")
        sample = {"q": 0, "a": None, "messages": [{"content": "question"}, {"content": "answer"}]}
        self.assertEqual(op._sample_to_text(sample), "0 0 answer")
        self.assertIsNone(sample["a"])
