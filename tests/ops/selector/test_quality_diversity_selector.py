import tempfile
from pathlib import Path
from types import MappingProxyType, SimpleNamespace
from unittest.mock import Mock, call, patch

import numpy as np
import torch
import yaml
from datasets import Image

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset as Dataset
from data_juicer.ops.load import load_ops
from data_juicer.ops.selector import (
    QualityDiversitySelector,
    RandomSelector,
    TopkSpecifiedFieldSelector,
)
from data_juicer.ops.selector import quality_diversity_selector as qd
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def _unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _greedy(x, q, k, alpha, anchors):
    # Use the same precision for dot products and near-equal gains as the kernel.
    similarities = np.maximum(x.astype(np.float64) @ anchors.astype(np.float64).T, 0)
    q = q.astype(np.float64)
    covered = np.zeros(len(anchors))
    chosen = []
    for _ in range(k):
        gains = alpha * q / k + (1 - alpha) * np.maximum(similarities - covered, 0).mean(axis=1)
        gains[chosen] = -np.inf
        best = int(np.argmax(gains))
        chosen.append(best)
        covered = np.maximum(covered, similarities[best])
    return chosen


def _skewed():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(5), [80, 20, 20, 20, 20])
    x = _unit(np.eye(5)[labels] + rng.normal(0, 0.01, (len(labels), 5)))
    q = rng.uniform(0, 0.68, len(labels))
    q[:10] = np.linspace(1, 0.9, 10)
    for row in range(80, 160, 20):
        q[row : row + 2] = 0.89
    return Dataset.from_dict({"id": np.arange(len(x)), "x": x, "q": q}), x, q, labels


def _ids(dataset):
    return list(dataset["id"])


class _Encoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.batches = []

    def forward(self, values, attention_mask=None):
        self.batches.append((len(values), self.training, torch.is_grad_enabled()))
        if attention_mask is None:
            return SimpleNamespace(pooler_output=values)
        return SimpleNamespace(last_hidden_state=values)


def _processor(text=None, images=None, **kwargs):
    if text is not None:
        return {
            "values": torch.tensor([[[len(s), 1], [500, 500]] for s in text]),
            "attention_mask": torch.tensor([[1, 0]] * len(text)),
        }
    return {"values": torch.tensor(images)}


class QualityDiversitySelectorTest(DataJuicerTestCaseBase):
    def _op(self, **options):
        return QualityDiversitySelector(
            **{"embedding_key": "x", "quality_key": "q", "topk": 10, "accelerator": "cpu", **options}
        )

    def test_budget_validation(self):
        with self.assertRaisesRegex(ValueError, "Exactly one"):
            QualityDiversitySelector(embedding_key="x")
        with self.assertRaisesRegex(ValueError, "mutually exclusive"):
            self._op(top_ratio=0.5)
        for v in [-0.1, 1.01, True, float("nan"), float("inf"), "0.5"]:
            with self.subTest(value=v), self.assertRaises(ValueError):
                self._op(topk=None, top_ratio=v)
            with self.assertRaises(ValueError):
                self._op(quality_weight=v)

    def test_validation(self):
        for key in [
            "selection_strategy",
            "modality",
            "frame_sampling_method",
            "invalid_embedding_policy",
            "missing_quality_policy",
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                self._op(**{key: "unknown"})
        for key in [
            "seed",
            "topk",
            "anchor_size",
            "block_size",
            "read_batch_size",
            "encode_batch_size",
            "num_clusters",
            "kmeans_max_iter",
            "frame_num",
        ]:
            for value in [-1, False, 1.5] + ([] if key in ("seed", "topk") else [0]):
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    self._op(**{key: value})
        for options in [
            {"preserve_order": 1},
            {"higher_is_better": 0},
            {"embedding_key": ""},
            {"quality_key": " "},
            {"embedding_key": None},
            {"embedding_key": None, "model_path": " "},
        ]:
            with self.subTest(options=options), self.assertRaises(ValueError):
                self._op(**options)

    def test_quality(self):
        values = [None, np.nan, np.inf, False, [], [True], ["1"], [1.0, np.nan, 3.0], np.array([4, 6]), (8,)]
        for policy in ["min", "median", "drop"]:
            scores, raw, valid, keep = qd.extract_and_normalize_quality(values, False, policy)
            self.assertEqual(scores.dtype, np.float32)
            self.assertEqual(raw.dtype, np.float64)
            np.testing.assert_array_equal(raw[-3:], [-2, -5, -8])
            np.testing.assert_array_equal(valid, [False] * 7 + [True] * 3)
            np.testing.assert_array_equal(keep, valid if policy == "drop" else np.ones(10))
            np.testing.assert_array_equal(scores, [0.5 if policy == "median" else 0] * 7 + [1, 0.5, 0])
            scores, _, _, keep = qd.extract_and_normalize_quality([np.nan, None], True, policy)
            self.assertFalse(scores.any())
            self.assertEqual(keep.any(), policy != "drop")
            scores, _, _, _ = qd.extract_and_normalize_quality([2, 2, None], True, policy)
            np.testing.assert_array_equal(scores, [1, 1, int(policy == "median")])

    def test_k_center_radius_and_quality_tradeoff(self):
        ds, x, q, _ = _skewed()
        top = _ids(TopkSpecifiedFieldSelector(field_key="q", topk=10).process(ds))
        sweep = [_ids(self._op(quality_weight=a).process(ds)) for a in (0, 0.5, 1)]
        self.assertTrue(np.all(np.diff([q[rows].mean() for rows in sweep]) > 0))
        radius = 1 - (x @ x[sweep[1]].T).max(axis=1)
        baseline = 1 - (x @ x[top].T).max(axis=1)
        self.assertLess(radius.max(), baseline.max())
        self.assertLess(radius.mean(), baseline.mean())

    def test_tiled_lazy_greedy_matches_exhaustive(self):
        for data_seed, seed in [(9, 42), (0, 0), (7, 7), (42, 42)]:
            rng = np.random.default_rng(data_seed)
            x = _unit(rng.normal(size=(23, 8))).astype(np.float32)
            q = rng.random(len(x)).astype(np.float32)
            for size in [None, 13]:
                anchors = (
                    x if size is None else x[np.sort(np.random.default_rng(seed).choice(len(x), size, replace=False))]
                )
                for alpha in (0, 0.5):
                    expected = _greedy(x, q, 9, alpha, anchors)
                    for block in (2, 5, 64):
                        with self.subTest(data_seed=data_seed, seed=seed, block=block, alpha=alpha, size=size):
                            actual = qd.select_facility_location(
                                x, q, 9, alpha, block_size=block, anchor_size=size, use_cuda=False, seed=seed
                            )
                            self.assertEqual(actual, expected)

    def test_facility_accepts_tied_leader_without_reinsertion(self):
        # Orthogonal rows keep the same marginal gain as coverage grows.
        x = np.eye(8, dtype=np.float32)
        with patch.object(qd.heapq, "heappush", wraps=qd.heapq.heappush) as push:
            result = qd.select_facility_location(
                x, np.zeros(8), 8, 0, block_size=8, anchor_size=None, use_cuda=False, seed=42
            )
        self.assertEqual(result, list(range(8)))
        push.assert_not_called()

    def test_facility_objective(self):
        ds, x, q, _ = _skewed()
        chosen = _ids(self._op(selection_strategy="facility_location").process(ds))

        def objective(rows):
            return 0.5 * q[rows].mean() + 0.5 * np.maximum(0, x @ x[rows].T).max(axis=1).mean()

        for op in [RandomSelector(select_num=10), TopkSpecifiedFieldSelector(field_key="q", topk=10)]:
            self.assertGreater(objective(chosen), objective(_ids(op.process(ds))))

    def test_d4_balance(self):
        ds, x, q, labels = _skewed()
        rows = _ids(self._op(selection_strategy="d4", num_clusters=5, seed=7, quality_weight=0.8).process(ds))
        top = _ids(TopkSpecifiedFieldSelector(field_key="q", topk=10).process(ds))
        random = _ids(RandomSelector(select_num=10).process(ds))

        def entropy(ids):
            p = np.unique(labels[ids], return_counts=True)[1] / len(ids)
            return -(p * np.log2(p)).sum()

        self.assertEqual(len(set(labels[rows])), 5)
        self.assertEqual(len(set(labels[top])), 1)
        self.assertGreater(entropy(rows), entropy(top))
        self.assertGreater(q[rows].mean(), q[random].mean())

    def test_water_filling(self):
        ids = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2])
        q = np.array([0, 1, 1, 1, 0, 0, 0, 0, 0])
        for k in range(len(ids) + 1):
            quotas = qd.allocate_balanced_cluster_quotas(ids, q, 4, k, True)
            self.assertEqual(quotas.sum(), k)
            self.assertTrue(np.all(quotas <= np.bincount(ids, minlength=4)))
        np.testing.assert_array_equal(qd.allocate_balanced_cluster_quotas(ids, q, 4, 6, True), [1, 3, 2, 0])
        np.testing.assert_array_equal(qd.allocate_balanced_cluster_quotas(ids, q, 4, 6, False), [1, 2, 3, 0])

    def test_quality_only_exact(self):
        ds = Dataset.from_dict({"id": range(7), "x": [[1]] * 7, "q": [np.nan, 1, 2, 1, 1.00000000001, np.nan, 3]})
        for reverse in [True, False]:
            for k in [3, 6, 10]:
                expected = TopkSpecifiedFieldSelector(field_key="q", topk=k, reverse=reverse).process(ds)
                for strategy in ("k_center", "facility_location", "d4"):
                    op = self._op(
                        topk=k,
                        selection_strategy=strategy,
                        quality_weight=1,
                        higher_is_better=reverse,
                        preserve_order=False,
                    )
                    self.assertEqual(_ids(op.process(ds)), _ids(expected))

    def test_quality_only_large_integers(self):
        scores = [2**53, 2**53 + 1, 2**53 + 1, -(2**53), -(2**53) - 1]
        ds = Dataset.from_dict({"id": range(5), "x": [[1]] * 5, "q": scores})
        for reverse in (True, False):
            op = self._op(topk=4, quality_weight=1, higher_is_better=reverse, preserve_order=False)
            top = TopkSpecifiedFieldSelector(field_key="q", topk=4, reverse=reverse)
            self.assertEqual(_ids(op.process(ds)), _ids(top.process(ds)))

    def test_pure_diversity_deterministic_and_ties(self):
        ds = Dataset.from_dict({"id": range(8), "x": [[1, 0]] * 8})
        for strategy in ("k_center", "facility_location", "d4"):
            op = self._op(topk=4, quality_key=None, selection_strategy=strategy, preserve_order=False, seed=7)
            expected = [7, 0, 1, 2] if strategy == "k_center" else list(range(4))
            for _ in range(2):
                self.assertEqual(_ids(op.process(ds)), expected)

    def test_pure_diversity_on_reordered_view(self):
        ds, _, _, _ = _skewed()
        view = ds.select([4, 82, 101, 4, 135, 156, 10, 75])
        for strategy in ("k_center", "facility_location", "d4"):
            options = dict(
                topk=5,
                selection_strategy=strategy,
                quality_key=None,
                seed=4,
                preserve_order=False,
                num_clusters=3,
                anchor_size=5,
            )
            first = self._op(**options, quality_weight=1).process(view)
            second = self._op(**options, quality_weight=0).process(view)
            self.assertEqual(len(first), 5)
            self.assertEqual(_ids(first), _ids(second))

    def test_missing_quality_and_invalid_embeddings_intersect(self):
        ds = Dataset.from_dict({"id": range(5), "x": [[0], [1], [0], [0], [1]], "q": [None, np.inf, 1.0, 2.0, 3.0]})
        for weight in (0.5, 1.0):
            op = self._op(
                missing_quality_policy="drop", quality_weight=weight, higher_is_better=False, preserve_order=False
            )
            self.assertEqual(_ids(op.process(ds)), [4, 2, 3])
        missing = ds.select([0, 1])
        self.assertEqual(len(self._op(missing_quality_policy="drop").process(missing)), 0)
        self.assertEqual(_ids(self._op(preserve_order=False, quality_key=None).process(ds)), [1, 4, 0, 2, 3])

    def test_model_params_validation_and_copy(self):
        for invalid in (False, 1, "revision", [], [("revision", "v1")]):
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "model_params"):
                self._op(model_params=invalid)
        options = {"revision": "v1"}
        op = self._op(model_params=MappingProxyType(options))
        options["revision"] = "v2"
        self.assertIsInstance(op.model_params, dict)
        self.assertEqual(op.model_params, {"revision": "v1"})

    def test_non_tensor_processor_metadata(self):
        ds = Dataset.from_dict({"id": [0, 1], "text": ["a", "b"]})
        metadata = ["a", "b"]
        processor = Mock(return_value={"values": torch.eye(2), "metadata": metadata})
        encoder = _Encoder()
        encoder.get_text_features = Mock(return_value=torch.eye(2))
        with patch.object(qd, "prepare_model"), patch.object(qd, "get_model", return_value=(encoder, processor)):
            op = self._op(embedding_key=None, model_path="local", quality_key=None)
            self.assertEqual(_ids(op.process(ds)), [0, 1])
        self.assertIs(encoder.get_text_features.call_args.kwargs["metadata"], metadata)

    def test_no_quality_eligible_rows_skips_encoder(self):
        ds = Dataset.from_dict({"text": ["a", "b"], "q": [None, np.nan]})
        with patch.object(qd, "prepare_model") as prepare, patch.object(qd, "get_model") as get:
            for policy in ("tail", "drop"):
                op = self._op(
                    embedding_key=None,
                    model_path="local",
                    missing_quality_policy="drop",
                    invalid_embedding_policy=policy,
                )
                result = op.process(ds)
                self.assertEqual(len(result), 0)
                self.assertEqual(result.features, ds.features)
            prepare.assert_not_called()
            get.assert_not_called()
        invalid = Dataset.from_dict({"x": [[0, 0]], "q": [None]})
        with self.assertRaisesRegex(ValueError, "row 0"):
            self._op(missing_quality_policy="drop", invalid_embedding_policy="raise").process(invalid)

    def test_empty_schema_lazy_model(self):
        ds = Dataset.from_dict({"id": [1, 2]})
        with patch.object(qd, "prepare_model") as prepare, patch.object(qd, "get_model") as get:
            for view, budget in [
                (ds.select([]), {"topk": 1}),
                (ds, {"topk": 0}),
                (ds, {"top_ratio": 0.0}),
                (ds, {"top_ratio": 0.1}),
            ]:
                result = QualityDiversitySelector(model_path="unused", **budget).process(view)
                self.assertEqual(result.features, ds.features)
                self.assertEqual(len(result), 0)
            prepare.assert_not_called()
            get.assert_not_called()

    def test_invalid_vectors_tail_drop_raise(self):
        ds = Dataset.from_dict(
            {
                "id": range(7),
                "x": [[1, 0], [0, 0], [np.nan, 1], [np.inf, 1], [1], [0, 1], None],
                "q": [0.1, 0.4, None, 0.5, 0.5, 0.9, 0.7],
            }
        )
        self.assertEqual(_ids(self._op().process(ds)), list(range(7)))
        op = self._op(preserve_order=False)
        self.assertEqual(_ids(op.process(ds)), [5, 0, 6, 3, 4, 1, 2])
        self.assertEqual(_ids(self._op(topk=3).process(ds)), [0, 5, 6])
        self.assertEqual(_ids(self._op(missing_quality_policy="drop").process(ds)), [0, 1, 3, 4, 5, 6])
        self.assertEqual(_ids(self._op(invalid_embedding_policy="drop").process(ds)), [0, 5])
        for i in [1, 2, 3, 4, 6]:
            with self.assertRaisesRegex(ValueError, "row 1"):
                self._op(invalid_embedding_policy="raise").process(ds.select([0, i]))
        for value in ["1", b"x", True, 1, [False, 1], [[1]], [], [1e-14]]:
            self.assertIsNone(qd._embedding(value, None)[0])

    def test_nested_view_and_projection(self):
        key = "__dj__stats__"
        ds = Dataset.from_dict(
            {
                "id": range(6),
                key: [{"embedding": [1, i], "perplexity": i % 3} for i in range(6)],
                "sentinel": [{"bytes": b"not an image", "path": None}] * 6,
            }
        ).cast_column("sentinel", Image())
        view = Dataset(ds).select([4, 1, 3, 5, 2])
        op = self._op(
            topk=3,
            embedding_key=key + ".embedding",
            quality_key=key + ".perplexity",
            higher_is_better=False,
            quality_weight=1,
            preserve_order=False,
            read_batch_size=2,
        )
        with (
            patch.object(Image, "decode_example", side_effect=AssertionError("unexpected decode")),
            patch.object(qd, "prepare_model") as prepare,
        ):
            result = op.process(view)
            self.assertEqual(_ids(result), [3, 4, 1])
            self.assertIn("sentinel", result.features)
            prepare.assert_not_called()
        self.assertEqual(qd.extract_nested_value({"a": None}, ["a"]), (True, None))
        self.assertEqual(qd.extract_nested_value({"a": None}, ["a", "b"]), (False, None))
        with self.assertRaisesRegex(KeyError, "Missing required column"):
            self._op().process(view)

    def _encode(self, ds, modality, expected, **kwargs):
        model = _Encoder()
        with patch.object(qd, "prepare_model"), patch.object(qd, "get_model", return_value=(model, _processor)):
            op = QualityDiversitySelector(
                model_path="offline",
                modality=modality,
                topk=10,
                accelerator="cpu",
                encode_batch_size=2,
                read_batch_size=2,
                invalid_embedding_policy="drop",
                **kwargs,
            )
            result = op.process(ds)
        self.assertEqual(model.batches, [(n, False, False) for n in expected])
        return _ids(result)

    def test_text_masked_pooling(self):
        ds = Dataset.from_dict({"id": range(5), "text": ["a", None, "", "bb", "ccc"]})
        self.assertEqual(self._encode(ds, "text", [2, 1]), [0, 3, 4])
        inputs = _processor(text=["abc"])
        np.testing.assert_array_equal(qd._pool(_Encoder()(**inputs), inputs["attention_mask"]).numpy(), [[3, 1]])
        output = {"last_hidden_state": inputs["values"], "pooler_output": torch.tensor([[7, 8]])}
        np.testing.assert_array_equal(qd._pool(output, None).numpy(), [[7, 8]])
        np.testing.assert_array_equal(qd._pool(output, inputs["attention_mask"]).numpy(), [[3, 1]])

    def test_feature_methods_and_lazy_model(self):
        for modality, column, values in [("text", "text", ["a", "b", "c"]), ("image", "images", [["a"], ["b"], ["c"]])]:
            ds = Dataset.from_dict({"id": range(3), column: values, "q": [1.0, 0.9, 0.2]})
            encoder = _Encoder()

            def features(**inputs):
                self.assertFalse(torch.is_grad_enabled())
                self.assertFalse(encoder.training)
                return torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])

            method = Mock(side_effect=features)
            setattr(encoder, f"get_{modality}_features", method)
            with (
                patch.object(qd, "prepare_model") as prepare,
                patch.object(qd, "get_model", return_value=(encoder, _processor)) as get,
                patch.object(qd, "load_image", return_value=[1, 1]),
            ):
                op = self._op(
                    embedding_key=None,
                    model_path="local",
                    model_params={"revision": "test"},
                    modality=modality,
                    topk=2,
                    quality_weight=0.25,
                )
                prepare.assert_not_called()
                get.assert_not_called()
                self.assertEqual(_ids(op.process(ds)), [0, 2])
                prepare.assert_called_once_with(
                    model_type="huggingface", pretrained_model_name_or_path="local", revision="test"
                )
                get.assert_called_once_with(prepare.return_value, use_cuda=False)
                method.assert_called_once()

    def test_image_bytes_and_path_alignment(self):
        ds = Dataset.from_dict(
            {
                "id": range(4),
                "images": [["ignored", "b"], [], ["c"], []],
                "image_bytes": [[b"a", None], [], None, [b"d", b"e"]],
            }
        )
        with patch.object(qd, "load_image", side_effect=[[1, 0], [-1, 0], [0, 1], [1, 1], [2, 1]]) as load:
            self.assertEqual(self._encode(ds, "image", [2, 2, 1]), [2, 3])
            self.assertEqual(load.call_args_list, [call(v) for v in [b"a", "b", "c", b"d", b"e"]])

    def test_video_sampling_and_cleanup(self):
        ds = Dataset.from_dict({"id": range(3), "videos": [["a", "b"], [], ["c"]]})
        frame = Mock()
        frame.to_image.return_value = [1, 2]
        for method in ["uniform", "all_keyframes"]:
            with (
                patch.object(qd, "load_video", side_effect=lambda v: v),
                patch.object(qd, "close_video") as close,
                patch.object(qd, "extract_video_frames_uniformly", return_value=[frame]) as uniform,
                patch.object(qd, "extract_key_frames", return_value=[frame]) as key,
            ):
                self.assertEqual(self._encode(ds, "video", [2, 1], frame_sampling_method=method), [0, 2])
                self.assertEqual(close.call_args_list, [call(v) for v in "abc"])
                self.assertEqual(uniform.call_count, 3 if method == "uniform" else 0)
                self.assertEqual(key.call_count, 3 if method == "all_keyframes" else 0)

    def test_video_failure_releases_resources(self):
        ds = Dataset.from_dict({"videos": [["a"]]})
        with (
            patch.object(qd, "load_video", return_value="container"),
            patch.object(qd, "close_video") as close,
            patch.object(qd, "free_models") as free,
            patch.object(qd, "extract_video_frames_uniformly", side_effect=RuntimeError("broken")),
        ):
            with self.assertRaisesRegex(RuntimeError, "broken"):
                self._encode(ds, "video", [])
            close.assert_called_once_with("container")
            free.assert_called_once()

    def test_forward_error_closes_partially_consumed_video(self):
        ds = Dataset.from_dict({"videos": [["a"]]})
        frame = Mock()
        frame.to_image.return_value = [1, 2]
        with (
            patch.object(qd, "load_video", return_value="container"),
            patch.object(qd, "close_video") as close,
            patch.object(qd, "free_models") as free,
            patch.object(qd, "extract_video_frames_uniformly", return_value=[frame] * 3),
            patch.object(_Encoder, "forward", side_effect=RuntimeError("forward failed")),
        ):
            with self.assertRaisesRegex(RuntimeError, "forward failed"):
                self._encode(ds, "video", [])
            close.assert_called_once_with("container")
            free.assert_called_once()

    def test_recipe_and_tracer(self):
        ds = Dataset.from_dict({"id": [0, 1, 2], "x": [[1, 0], [0, 1], [1, 1]], "q": [0.2, 0.9, 0.4]})
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "input.jsonl"
            source.write_text('{"text":"sample"}\n')
            recipe = root / "recipe.yaml"
            recipe.write_text(
                yaml.safe_dump(
                    {
                        "dataset_path": str(source),
                        "export_path": str(root / "out.jsonl"),
                        "process": [{qd.OP_NAME: {"topk": 1, "embedding_key": "x", "quality_key": "q"}}],
                    }
                )
            )
            cfg = init_configs(args=["--config", str(recipe)], load_configs_only=True)
            op = load_ops(cfg.process)[0]
            with patch("loguru.logger.warning") as warning:
                result = ds.process([op], open_monitor=False, tracer=Mock())
                warning.assert_any_call("Selector OPs are not supported for tracing for now.")
            self.assertEqual(_ids(result), [1])
