import gzip
import io
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import yaml
from PIL import Image, ImageEnhance

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.filter import SemanticContaminationFilter
from data_juicer.ops.filter import semantic_contamination_filter as sc
from data_juicer.utils.constant import Fields
from data_juicer.utils.mm_utils import SpecialTokens
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


def picture(seed):
    pixels = np.random.default_rng(seed).integers(0, 230, (16, 16, 3), dtype=np.uint8)
    return Image.fromarray(pixels).resize((128, 128), Image.Resampling.BICUBIC)


def jpeg(image):
    output = io.BytesIO()
    image.save(output, "JPEG", quality=72)
    return output.getvalue()


class VisionStub(torch.nn.Module):
    device = "cpu"

    def __init__(self):
        super().__init__()
        self.calls = []
        self.structured = False
        self.feature = [1.0, 0.0]

    def get_image_features(self, pixel_values):
        self.calls.append((len(pixel_values), self.training, torch.is_grad_enabled()))
        vectors = torch.tensor([self.feature] * len(pixel_values))
        return SimpleNamespace(pooler_output=vectors) if self.structured else vectors


def image_processor(images, return_tensors):
    return {"pixel_values": torch.ones(len(images), 3, 2, 2)}


class SemanticContaminationFilterTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.write("a.jsonl", {"id": 42, "v": [1, 0]})
        self.image = self.root / "scene.png"
        picture(0).save(self.image)
        self.reference = self.write("images.jsonl", {"images": [str(self.image)]})

    def write(self, name, *rows):
        path = self.root / name
        path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
        return str(path)

    def op(self, **kwargs):
        options = dict(modality="embedding", embedding_key="v", eval_datasets=self.path, accelerator="cpu", num_proc=1)
        return SemanticContaminationFilter(**{**options, **kwargs})

    def visual(self, **kwargs):
        return self.op(modality="image", eval_datasets=self.reference, **kwargs)

    def score(self, op, **row):
        stats = op.compute_stats_single(row)[Fields.stats]
        return tuple(stats[k] for k in (op.score_key, op.matched_benchmark_key, op.matched_id_key, op.match_stage_key))

    def test_parameters(self):
        for name, value in [
            ("modality", "other"),
            ("index_dtype", "int8"),
            ("pooling", "max"),
            ("similarity_threshold", float("nan")),
            ("similarity_threshold", 1.01),
            ("similarity_threshold", -1.1),
            ("phash_threshold", 65),
            ("phash_threshold", -1),
            ("phash_threshold", 0.5),
            ("image_aggregation", "sum"),
            ("video_aggregation", "min"),
            ("video_frame_sampling_method", "first"),
            ("encode_batch_size", 0),
            ("block_size", -1),
            ("max_length", 0),
            ("video_frame_num", 0),
            ("embedding_key", ""),
            ("modality", "text"),
            ("max_gpu_index_bytes", -1),
        ]:
            with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                self.op(**{name: value})
        for kw in (dict(enable_phash_prefilter=False), dict(refine_with_embedding=True)):
            with self.assertRaises(ValueError):
                self.visual(**kw)
        op = SemanticContaminationFilter()
        self.assertTrue(op.is_batched_op())
        self.assertEqual(self.score(op, text="a"), (0.0, "", "", "none"))
        self.assertEqual(op._supported_exec_modes, ("default",))
        self.assertEqual(len(op.run(NestedDataset.from_list([]))), 0)

    def test_bad_sources(self):
        for sources in ([self.path, self.path + ".gz"], str(self.root / "missing.json"), str(self.image)):
            with self.assertRaises(ValueError):
                self.op(eval_datasets=sources)

    def test_index_only_requires_manifest(self):
        index = self.root / "missing"
        for exists in (False, True):
            if exists:
                index.mkdir()
            with self.subTest(directory_exists=exists), self.assertRaisesRegex(ValueError, "manifest.json"):
                self.op(eval_datasets=None, index_path=str(index))
        with self.assertLogs(sc.logger, level="WARNING") as logs:
            self.op(eval_datasets=None)
        self.assertIn("No benchmark configured", logs.output[0])

    def test_unusable_references_warn(self):
        for records in ([], [{"v": [0, 0]}]):
            with self.subTest(records=records), self.assertLogs(sc.logger, level="WARNING") as logs:
                op = self.op(eval_datasets=self.write("empty.jsonl", *records))
            self.assertIn("no embeddings or pHashes", logs.output[0])
            self.assertEqual(self.score(op, v=[1, 0]), (0.0, "", "", "none"))

    @patch.object(sc, "get_model")
    def test_loaded_visual_index_without_phashes_warns(self, get_model):
        get_model.return_value = VisionStub(), image_processor
        path = str(self.root / "visual")
        self.visual(model_path="fake", index_path=path, enable_phash_prefilter=False)
        with self.assertLogs(sc.logger, level="WARNING") as logs:
            op = self.op(modality="image", model_path="fake", index_path=path, eval_datasets=None)
        self.assertIn("no pHashes", logs.output[0])
        self.assertEqual(self.score(op, images=[str(self.image)])[-1], "embedding")

    def test_multi_benchmark_and_nested_keys(self):
        b = self.write("b.json", [{"data": {"vec": [0, 1]}, "id": "B"}])
        a = self.write("a.jsonl", {"data": {"vec": [1, 0]}, "id": 1})
        c = self.root / "c.parquet"
        pq.write_table(pa.Table.from_pylist([{"data": {"vec": [-1, 0]}}]), c)
        op = self.op(
            eval_datasets={"bench_a": a, "bench_b": b, "other": str(c)},
            embedding_key=f"{Fields.stats}.embedding",
            benchmark_embedding_key="data.vec",
            similarity_threshold=1.0,
        )
        for vector, name, rid in [([1, 0], "bench_a", "1"), ([0, 1], "bench_b", "B"), ([-1, 0], "other", "other:0")]:
            self.assertEqual(self.score(op, **{Fields.stats: {"embedding": vector}}), (1.0, name, rid, "embedding"))
        self.assertEqual(op._index.benchmark_counts, {"bench_a": 1, "bench_b": 1, "other": 1})

    def test_text_and_compression(self):
        for ext, content in (("txt", "hello"), ("jsonl", '{"text":"hello"}'), ("json", '[{"text":"hello"}]')):
            for compressed in (False, True):
                path = self.root / ("suite." + ext + (".gz" if compressed else ""))
                with (gzip.open if compressed else open)(path, "wt", encoding="utf-8") as stream:
                    stream.write(content)
                self.assertEqual(list(sc.iter_eval_records(str(path))), [("suite", "suite:0", {"text": "hello"})])

    def test_index_reload_rebuild_and_integrity(self):
        root = self.root / "index"
        op = self.op(index_path=str(root), index_dtype="float16")
        self.assertEqual(sorted(p.name for p in root.iterdir()), ["index.npz", "manifest.json"])
        with np.load(root / "index.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["embeddings"].dtype, np.float16)
            self.assertFalse(any(archive[key].dtype.hasobject for key in archive.files))
        same = self.op(eval_datasets=None, index_path=str(root))
        self.assertEqual(op._index_fingerprint, same._index_fingerprint)
        for kwargs in (dict(expected_modality="image"), dict(expected_modality="embedding", expected_dim=3)):
            with self.assertRaises(ValueError):
                sc.SemanticContaminationIndex.load(root, **kwargs)
        with self.assertRaisesRegex(ValueError, "dimension"):
            self.score(same, v=[1, 2, 3])
        self.write("a.jsonl", {"v": [0, 1]})
        updated = self.op(index_path=str(root), rebuild_index=True)
        self.assertNotEqual(op._index_fingerprint, updated._index_fingerprint)
        self.assertEqual(self.score(updated, v=[0, 1])[-1], "embedding")
        with patch.object(sc.os, "replace", side_effect=OSError), self.assertRaises(OSError):
            updated._index.save(root)
        self.assertFalse(list(root.glob("*.tmp")))
        with (root / "index.npz").open("ab") as out:
            out.write(b"corruption")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.op(index_path=str(root))

    def test_normalization_and_cosine_tiles(self):
        rng = np.random.default_rng(123)
        q, _ = sc.l2_normalize_rows(rng.normal(size=(13, 7)))
        refs, _ = sc.l2_normalize_rows(rng.normal(size=(17, 7)))
        refs[0] = refs[9] = q[0]
        for dtype in (np.float16, np.float32):
            index = refs.astype(dtype)
            expected = q @ index.astype(np.float32).T
            for block in (1, 3, 7, 64):
                values, indices = sc.tiled_cosine_top1_search(q, index, block_size=block)
                np.testing.assert_allclose(values, expected.max(axis=1), atol=1e-6)
                np.testing.assert_array_equal(indices, expected.argmax(axis=1))
                self.assertEqual(indices[0], 0)
        vectors, valid = sc.l2_normalize_rows([[0, 0], [np.inf, 1], [np.nan, 0], [1e-14, 0], [3, 4]])
        np.testing.assert_array_equal(valid, [False] * 4 + [True])
        np.testing.assert_array_equal(vectors[:-1], 0)
        np.testing.assert_allclose(vectors[-1], [0.6, 0.8])
        self.assertTrue((sc.tiled_cosine_top1_search(q, refs[:0])[1] == -1).all())
        with self.assertRaises(ValueError):
            sc.l2_normalize_rows([1, 2])

    def test_hash_stability_and_distance(self):
        image = picture(0)
        value, ok = sc.compute_phash_uint64(image)
        self.assertTrue(ok)
        for altered in (
            image.resize((64, 64)),
            sc.load_image(jpeg(image)),
            ImageEnhance.Brightness(image).enhance(0.96),
        ):
            self.assertLessEqual((value ^ sc.compute_phash_uint64(altered)[0]).bit_count(), 6)
        self.assertGreater((value ^ sc.compute_phash_uint64(picture(1))[0]).bit_count(), 10)
        for color in ("black", "white", "gray"):
            self.assertEqual(sc.compute_phash_uint64(Image.new("RGB", (90, 80), color)), (0, False))
        for block in (1, 3, 7, 64):
            distances, ids = sc.phash_hamming_search_tiled([0, 2**64 - 1], [3, 5, 2**64 - 1, 3], block)
            np.testing.assert_array_equal(distances, [2, 0])
            np.testing.assert_array_equal(ids, [0, 2])
        self.assertEqual(len(sc.phash_hamming_search_tiled([], [])[0]), 0)
        self.assertEqual(sc.phash_hamming_search_tiled([1], [])[1][0], -1)

    def test_hash_only_threshold_and_flat_images(self):
        image = picture(0)
        changed = picture(1)
        d = (sc.compute_phash_uint64(image)[0] ^ sc.compute_phash_uint64(changed)[0]).bit_count()
        changed.save(self.root / "other.png")
        for limit, expected in ((d, "phash"), (d - 1, "none")):
            op = self.visual(phash_threshold=limit, similarity_threshold=0)
            row = op.compute_stats_single({"images": [str(self.root / "other.png")]})
            self.assertEqual(row[Fields.stats][op.match_stage_key], expected)
            self.assertEqual(op.process_single(row), expected == "none")
        Image.new("RGB", (50, 50), "white").save(self.image)
        op = self.visual()
        self.assertEqual(self.score(op, image_bytes=[jpeg(Image.new("RGB", (50, 50), "black"))]), (0.0, "", "", "none"))

    @patch.object(sc, "get_model")
    def test_fast_path_fallback_and_refinement(self, get_model):
        model = VisionStub()
        get_model.return_value = model, image_processor
        op = self.visual(model_path="fake")
        self.assertEqual(model.calls, [(1, False, False)])
        model.calls.clear()
        model.structured = True
        leak = jpeg(picture(0).resize((64, 64)))
        self.assertEqual(self.score(op, image_bytes=[leak])[-1], "phash")
        self.assertFalse(model.calls)
        crop = jpeg(picture(0).crop((0, 0, 65, 65)))
        self.assertEqual(self.score(op, image_bytes=[crop])[-1], "embedding")
        self.assertEqual(model.calls, [(1, False, False)])
        refined = self.visual(model_path="fake", refine_with_embedding=True)
        model.feature = [0.0, 1.0]
        self.assertEqual(self.score(refined, image_bytes=[leak])[-1], "none")
        self.assertEqual(len(model.calls), 3)

    def test_image_slot_alignment(self):
        hit = jpeg(picture(0))
        miss = jpeg(picture(1))
        rows = {
            "images": [["repeat", "repeat"], [], ["repeat", "repeat"]],
            "image_bytes": [[miss, hit], [miss], [hit, miss]],
        }
        op = self.visual()
        stats = op.compute_stats_batched(rows)[Fields.stats]
        self.assertEqual([s[op.match_stage_key] for s in stats], ["phash", "none", "phash"])
        avg = self.visual(image_aggregation="avg")
        self.assertEqual(self.score(avg, image_bytes=[miss, hit])[-1], "none")
        self.assertEqual(self.score(op, images=["inline"], image_bytes=hit)[-1], "phash")

    def test_failed_query_does_not_cache_clean_verdict(self):
        op = self.op()
        row = {"v": [1, 2, 3], Fields.stats: {"prior": 0.5}}
        with self.assertRaisesRegex(ValueError, "dimension"):
            op.compute_stats_single(row)
        self.assertEqual(row[Fields.stats], {"prior": 0.5})
        row["v"] = [1, 0]
        self.assertFalse(op.process_single(op.compute_stats_single(row)))

    def test_vision_projection_and_structured_features(self):
        pixels = torch.ones(2, 3, 2, 2)
        features = torch.eye(2)
        for output in (SimpleNamespace(image_embeds=features), SimpleNamespace(last_hidden_state=features[:, None])):
            model = SimpleNamespace(get_image_features=Mock(return_value=output))
            torch.testing.assert_close(sc._vision_features(model, pixels), features)
        tower = Mock(return_value=SimpleNamespace(pooler_output=features))
        model = SimpleNamespace(vision_model=tower, visual_projection=lambda x: x * 2)
        torch.testing.assert_close(sc._vision_features(model, pixels), features * 2)
        tower.assert_called_once_with(pixel_values=pixels)

    def test_model_device_fallback(self):
        model = torch.nn.Linear(2, 2, device="meta")
        self.assertEqual(sc._model_device(model), model.weight.device)
        model.device = "cpu"
        self.assertEqual(sc._model_device(model), "cpu")
        self.assertEqual(sc._model_device(torch.nn.Identity()), "cpu")
        vision = VisionStub()
        vision.device = None
        vectors, valid = sc._encode_batch(vision, image_processor, [picture(0)], "image", "mean", 8)
        self.assertTrue(valid[0])
        np.testing.assert_array_equal(vectors, [[1.0, 0.0]])

    def test_text_encoder_setup(self):
        transformers = SimpleNamespace(AutoModel=Mock(), AutoTokenizer=Mock())
        with (
            patch.dict("sys.modules", {"transformers": transformers}),
            patch.object(sc, "check_model_home", return_value="local"),
        ):
            model, tokenizer = sc._prepare_text_encoder("encoder")
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with("local", trust_remote_code=False)
        transformers.AutoModel.from_pretrained.assert_called_once_with("local", trust_remote_code=False)
        self.assertIs(tokenizer, transformers.AutoTokenizer.from_pretrained.return_value)
        self.assertIs(model, transformers.AutoModel.from_pretrained.return_value.eval.return_value.to.return_value)

    def test_batched_image_context(self):
        op = self.visual()
        path = str(self.image)
        batch = op.compute_stats_batched({"images": [[path], []]}, context=True)
        first, second = batch[Fields.context]
        self.assertIsInstance(first[path], Image.Image)
        self.assertEqual(second, {})
        self.assertIsNot(first, second)

    def test_batched_video_context_owns_container(self):
        reference = self.write("frames.jsonl", {"videos": ["target"]})
        container = object()
        frame = SimpleNamespace(to_image=lambda: picture(0))
        with (
            patch.object(sc, "load_video", side_effect=[object(), container]),
            patch.object(sc, "extract_video_frames_uniformly", return_value=[frame]),
            patch.object(sc, "close_video") as close,
        ):
            op = self.op(modality="video", eval_datasets=reference)
            close.assert_called_once()
            close.reset_mock()
            samples = {"videos": [["query"], []], Fields.context: [{"prior": 1}, None]}
            batch = op.compute_stats_batched(samples, context=True)
            self.assertIs(batch[Fields.context][0]["query"], container)
            self.assertEqual(batch[Fields.context][0]["prior"], 1)
            self.assertEqual(batch[Fields.context][1], {})
            close.assert_not_called()

    def test_video_aggregation_and_cleanup(self):
        def frame(seed):
            return SimpleNamespace(to_image=lambda: picture(seed))

        reference = self.write("frames.jsonl", {"videos": ["target"]})
        with (
            patch.object(sc, "load_video", side_effect=lambda path: path),
            patch.object(sc, "close_video") as close,
            patch.object(sc, "extract_video_frames_uniformly") as uniform,
            patch.object(sc, "extract_key_frames") as keys,
        ):
            for method, sampler in (("uniform", uniform), ("all_keyframes", keys)):
                for agg, stage in (("max", "phash"), ("avg", "none")):
                    sampler.side_effect = [[frame(0)], [frame(1), frame(0)], RuntimeError("decode")]
                    op = self.op(
                        modality="video",
                        eval_datasets=reference,
                        video_frame_sampling_method=method,
                        video_aggregation=agg,
                    )
                    self.assertEqual(self.score(op, videos=["query"])[-1], stage)
                    with self.assertRaises(RuntimeError):
                        self.score(op, videos=["broken"])
                    close.assert_called_with("broken")
            self.assertEqual(close.call_count, 12)

    @patch.object(sc, "get_model")
    def test_text_pooling_rank_and_reload(self, get_model):
        class TextStub(torch.nn.Module):
            def forward(self, input_ids, attention_mask):
                self.state = (self.training, torch.is_grad_enabled())
                return SimpleNamespace(
                    last_hidden_state=torch.stack(
                        [torch.tensor([[1.0, 0.0], [0.0, 2.0 * v], [100.0, 100.0]]) for v in input_ids.tolist()]
                    )
                )

        def tokenize(items, **kwargs):
            return {
                "input_ids": torch.tensor([1 if text == "alpha" else -1 for text in items]),
                "attention_mask": torch.tensor([[1, 1, 0]] * len(items)),
            }

        model = TextStub()
        tokenizer = Mock(side_effect=tokenize)
        get_model.return_value = model, tokenizer
        path = self.write("text.jsonl", {"text": "alpha"})
        root = str(self.root / "text")
        for pooling, expected in (("mean", "none"), ("cls", "embedding")):
            op = self.op(
                modality="text",
                model_path="fake",
                eval_datasets=path,
                pooling=pooling,
                index_path=root,
                rebuild_index=True,
            )
            tokens = SpecialTokens.image + SpecialTokens.eoc + SpecialTokens.video + SpecialTokens.audio
            result = op.compute_stats_batched({"text": [tokens + "beta", "alpha", tokens, " "]}, rank=3)
            self.assertEqual(
                [s[op.match_stage_key] for s in result[Fields.stats]], [expected, "embedding", "none", "none"]
            )
            tokenizer.assert_called_with(
                ["beta", "alpha"], padding=True, truncation=True, max_length=512, return_tensors="pt"
            )
            self.assertEqual(model.state, (False, False))
            get_model.assert_called_with(model_key=op.model_key, rank=3, use_cuda=False)
        get_model.reset_mock()
        self.op(modality="text", model_path="fake", eval_datasets=None, pooling="cls", index_path=root)
        get_model.assert_not_called()
        for name, pool in (("wrong", "cls"), ("fake", "mean")):
            with self.assertRaisesRegex(ValueError, "mismatch"):
                sc.SemanticContaminationIndex.load(root, "text", name, pool)

    def test_cache_and_invalid_vectors(self):
        op = self.op()
        shared = {"extra": "keep", op.score_key: 0.2}
        full = dict(shared, **{op.match_stage_key: "none", op.matched_benchmark_key: "B", op.matched_id_key: "10"})
        rows = {
            "v": [[1, 0], [0, 1], [1, 2, 3], [1, 0]],
            Fields.stats: [shared, shared, full, {**full, op.score_key: np.nan}],
        }
        stats = op.compute_stats_batched(rows)[Fields.stats]
        self.assertEqual(stats[2], full)
        self.assertEqual([s[op.score_key] for s in stats], [1.0, 0.0, 0.2, 1.0])
        self.assertTrue(all(s["extra"] == "keep" for s in stats))
        self.assertEqual(shared, {"extra": "keep", op.score_key: 0.2})
        for value in ([], [0, 0], [np.nan, 0], None, [1, np.inf]):
            self.assertEqual(self.score(op, v=value), (0.0, "", "", "none"))
        self.assertTrue(op.process_single({}))

    def test_audit_batch_parity(self):
        dataset = NestedDataset.from_list([{"v": v} for v in [[0, 0], [], [1, 0], [-1, 0], [1, 0]]])
        for audit in (True, False):
            expected = None
            for mode, size in ((False, 1), (True, 1), (True, 2), (True, 3)):
                with self.subTest(audit=audit, mode=mode, size=size):
                    op = self.op(batch_mode=mode, batch_size=size, audit_only=audit)
                    result = op.run(dataset).to_list()
                    self.assertEqual(len(result), 5 if audit else 3)
                    if expected is None:
                        expected = result
                    self.assertEqual(expected, result)
                    for row in result:
                        stats = row[Fields.stats]
                        self.assertIs(type(stats[op.score_key]), float)
                        for key in (op.matched_benchmark_key, op.matched_id_key, op.match_stage_key):
                            self.assertIs(type(stats[key]), str)

    def test_yaml(self):
        source = self.write("queries.jsonl", {"v": [1, 0]}, {"v": [0, 1]})
        options = {
            "eval_datasets": {"suite": self.path},
            "modality": "embedding",
            "embedding_key": "v",
            "accelerator": "cpu",
        }
        config = {
            "dataset_path": source,
            "np": 1,
            "use_cache": False,
            "export_path": str(self.root / "out.jsonl"),
            "process": [{sc.OP_NAME: options}],
        }
        path = self.root / "recipe.yaml"
        path.write_text(yaml.safe_dump(config), encoding="utf-8")
        cfg = init_configs(args=["--config", str(path)], load_configs_only=True)
        ops = load_ops(cfg.process)
        ds = NestedDataset.from_list([{"v": [1, 0]}, {"v": [0, 1]}])
        result = ds.process(ops, work_dir=cfg.work_dir, open_monitor=False)
        self.assertEqual(result.to_list()[0]["v"], [0, 1])
        self.assertEqual(len(result), 1)
