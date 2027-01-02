from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from PIL import Image

from data_juicer.core.data import NestedDataset
from data_juicer.ops import OPERATORS, load_ops
from data_juicer.ops.deduplicator import SemanticDeduplicator
from data_juicer.ops.deduplicator import semantic_deduplicator as sem


def op(**kwargs):
    return SemanticDeduplicator(accelerator="cpu", auto_op_parallelism=False, **kwargs)


def dataset(vectors):
    return NestedDataset.from_dict({"id": list(range(len(vectors))), "v": vectors})


def test_registry():
    assert OPERATORS.modules["semantic_deduplicator"] is SemanticDeduplicator
    with patch.object(sem, "prepare_model") as prepare:
        (operator,) = load_ops([{"semantic_deduplicator": {"embedding_key": "v"}}])
        assert operator.model_key is None
        prepare.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [{"eps": x} for x in (-1, 2.1, np.inf, np.nan, True, "0")]
    + [
        {"modality": "audio"},
        {"keep_method": "last"},
        {"keep_method": "quality_score"},
        {"frame_sampling_method": "random"},
        {"pooling_method": "max"},
        {"num_clusters": 1.5},
        {"kmeans_max_iter": 0},
        {"block_size": False},
        {"frame_num": 0},
        {"max_length": -1},
        {"seed": -1},
    ],
)
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        op(**kwargs)


def test_dimension_and_invalid_vectors():
    with pytest.raises(ValueError, match="dimensions"):
        op(embedding_key="v").run(dataset([[1, 0], [2]]))
    bad = [None, [], [0, 0], [1e-14, 0], [np.nan, 1], [np.inf, 2]]
    valid, matrix, invalid = sem._prepare_normalized_embeddings(bad + [[[1, 2]], [3, 4]])
    assert valid.tolist() == [7] and invalid.tolist() == list(range(7))
    assert matrix.dtype == np.float32 and matrix.shape == (1, 2)
    np.testing.assert_allclose(matrix[0], [0.6, 0.8])
    result = op(embedding_key="v").run(dataset(bad + [[2, 0], [3, 0]]))
    assert result["id"][:] == list(range(7))


@pytest.mark.parametrize(
    "vectors,expected",
    [
        ([], []),
        ([[1, 0]], [0]),
        ([None, None], [0, 1]),
        ([[1, 1]] * 7, [0]),
        ([[1, 0], [-1, 0], [0, 1]], [0, 1, 2]),
    ],
)
def test_edge_cases(vectors, expected):
    source = dataset(vectors)
    operator = op(embedding_key="v", eps=0)
    result = operator.run(source)
    assert result["id"][:] == expected and result.column_names == source.column_names
    annotated = operator.run(source, reduce=False)
    assert operator._scratch_embedding_key in annotated.column_names
    cleaned, _ = operator.process(annotated)
    assert cleaned.to_list() == result.to_list()


def test_projected_nested_quality_and_logical_order(monkeypatch):
    source = NestedDataset.from_dict(
        {
            "id": list(range(6)),
            "payload": [b"large"] * 6,
            "__dj__stats__": [{"emb": [1, 0], "quality": q} for q in [10.0, None, 2.0, np.nan, 2.0, np.inf]],
        }
    ).select([5, 1, 4, 2, 3])
    operator = op(
        embedding_key="__dj__stats__.emb", quality_score_key="__dj__stats__.quality", keep_method="quality_score"
    )
    getitem = NestedDataset.__getitem__

    def read_column(ds, key):
        # HF Column[:] slices an already projected dataset internally.
        assert key == "__dj__stats__" or (isinstance(key, slice) and ds.column_names == ["__dj__stats__"])
        return getitem(ds, key)

    with monkeypatch.context() as context:
        context.setattr(NestedDataset, "__getitem__", read_column)
        context.setattr(NestedDataset, "map", Mock(side_effect=AssertionError("unexpected map")))
        context.setattr(sem, "get_model", Mock(side_effect=AssertionError("unexpected model")))
        result = operator.run(source)
    assert result.to_list() == [source[2]]
    assert operator.compute_hash(source[2])[operator._scratch_embedding_key] == [1.0, 0.0]
    assert operator.run(source.select([0, 1, 4]))["id"][:] == [5]


@pytest.mark.parametrize("cosine,expected", [(0.951, [0]), (0.949, [0, 1]), (0.95, [0])])
def test_threshold(cosine, expected):
    ds = dataset([[1.0, 0.0], [cosine, np.sqrt(1 - cosine**2)]])
    assert op(embedding_key="v", keep_method="first").run(ds)["id"][:] == expected


def test_tiling_matches_dense_reference_and_traces():
    x = np.random.default_rng(99).normal(size=(41, 6)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    sim = x @ x.T
    sim[np.tril_indices(len(x))] = -np.inf
    keep = sim.max(0) < 0.65
    best = sim.argmax(0)
    best[0] = -1
    source = dataset(x.tolist())
    expected = {int(i): [source[int(best[i])], source[int(i)]] for i in np.flatnonzero(~keep)}
    for size in (1, 3, 7, 1000):
        actual, matches = sem._deduplicate_cluster_tiled(x, 0.35, size, False)
        np.testing.assert_array_equal(actual, keep)
        np.testing.assert_array_equal(matches, best)
        reduced, pairs = op(embedding_key="v", eps=0.35, block_size=size, keep_method="first").process(source, 100)
        assert reduced["id"][:] == np.flatnonzero(keep).tolist()
        assert pairs == expected


def test_chain_uses_all_predecessors_without_transitive_union():
    angles = np.deg2rad([0, 20, 40])
    source = dataset(np.stack([np.cos(angles), np.sin(angles)], axis=1).tolist())
    operator = op(embedding_key="v", eps=0.1, keep_method="first")
    result, pairs = operator.process(source, 2)
    assert result["id"][:] == [0] and pairs[2][0]["id"] == 1
    assert operator.run(source.select([0, 2, 1]))["id"][:] == [0, 2]


@pytest.mark.parametrize("method,expected", [("first", 0), ("centroid", 1), ("farthest", 2), ("quality_score", 3)])
def test_priority(method, expected):
    source = dataset([[1.0, 0.1], [1.0, 0], [1.0, -0.2], [1.0, 0]]).add_column("q", [None, 2.0, np.nan, 3.0])
    result = op(embedding_key="v", keep_method=method, quality_score_key="q", eps=0.2).run(source)
    assert result["id"][:] == [expected]


def test_kmeans_seed_empty_clusters_and_reuse():
    x = np.array([[1, 0], [1, 0], [0, 1], [0, 1], [-1, 0]], dtype=np.float32)
    labels, centers, scores = sem._spherical_kmeans(x, 9, 20, 3, False, 2)
    assert centers.shape == x.shape and len(set(labels)) == 3
    np.testing.assert_allclose(np.linalg.norm(centers, axis=1), 1)
    np.testing.assert_allclose(scores, (x * centers[labels]).sum(1))
    for actual, expected in zip(sem._spherical_kmeans(x, 9, 20, 3, False, 1), (labels, centers, scores)):
        np.testing.assert_array_equal(actual, expected)
    operator = op(embedding_key="v", num_clusters=3, seed=8)
    ds = dataset(x.tolist())
    assert operator.run(ds)["id"][:] == [0, 2, 4]
    assert operator.run(ds.select([3, 4, 2]))["id"][:] == [3, 4]
    assert operator.run(ds)["id"][:] == [0, 2, 4]
    with patch.object(sem, "find_spec", return_value=None):
        for actual, expected in zip(sem._spherical_kmeans(x, 9, 20, 3, False, 2), (labels, centers, scores)):
            np.testing.assert_array_equal(actual, expected)


def test_precomputed_direct_and_trace():
    source = dataset([[3, 4], [6, 8], [3, 4]])
    operator = op(embedding_key="v", eps=0, keep_method="first")
    key = operator._scratch_embedding_key
    assert operator.compute_hash({"v": [3, 4]})[key] == pytest.approx([0.6, 0.8])
    assert operator.compute_hash({"v": []})[key] is None
    mapped = source.map(operator.compute_hash, batch_size=2)
    clean, pairs = operator.process(mapped, 1)
    assert clean.to_list() == [source[0]]
    assert pairs == {1: [source[0], source[1]]}
    tracer = Mock(show_num=1)
    assert operator.run(source, tracer=tracer).to_list() == clean.to_list()
    tracer.trace_deduplicator.assert_called_once_with("semantic_deduplicator", pairs)
    collision = source.rename_column("v", key)
    assert op(embedding_key=key).run(collision).to_list() == [collision[0]]


@pytest.fixture
def encoder(monkeypatch):
    torch = pytest.importorskip("torch")
    calls = []

    class Model(torch.nn.Module):
        def forward(self, values, attention_mask):
            assert not torch.is_grad_enabled() and not self.training
            calls.append(len(values))
            return SimpleNamespace(last_hidden_state=values)

        def get_image_features(self, pixels):
            assert not torch.is_grad_enabled() and not self.training
            calls.append(len(pixels))
            return pixels

    def processor(texts=None, images=None, **kwargs):
        if images is not None:
            return {"pixels": torch.tensor([image.getpixel((0, 0)) for image in images], dtype=torch.float32)}
        assert kwargs == dict(padding=True, truncation=True, max_length=512, return_tensors="pt")
        if "bad" in texts:
            raise ValueError("bad input")
        return {
            "values": torch.tensor([[[1.0, 0.0], [0.0, 1.0 if t == "a" else -1.0], [99.0, 0.0]] for t in texts]),
            "attention_mask": torch.tensor([[1, 1, 0]] * len(texts)),
        }

    getter = Mock(return_value=(Model(), processor))
    monkeypatch.setattr(sem, "get_model", getter)
    return calls, getter


def test_projected_batches_and_scratch_collision(encoder):
    calls, getter = encoder
    operator = op(batch_size=3, keep_method="first", text_key="sentence")
    key = operator._scratch_embedding_key
    source = NestedDataset.from_dict(
        {"sentence": ["a", "b", "a", "", None, "a"], key: list(range(6)), "extra": ["x"] * 6}
    )
    with patch.object(source, "select_columns", wraps=source.select_columns) as project:
        annotated = operator.run(source, reduce=False)
    project.assert_called_once_with(["sentence"])
    assert calls == [3, 1]
    result, pairs = operator.process(annotated, 1)
    assert result[key][:] == [0, 1, 3, 4] and result.column_names == source.column_names
    assert pairs == {2: [source[0], source[2]]}
    assert operator.run(source).to_list() == result.to_list()
    sample = operator.compute_hash({"sentence": "a"}, 2)
    getter.assert_called_with(operator.model_key, 2, False)
    assert sample[operator._scratch_embedding_key] == pytest.approx([2**-0.5] * 2)
    cls = op(pooling_method="cls")
    assert cls.compute_hash({"text": "a"})[cls._scratch_embedding_key] == [1.0, 0.0]


def test_failed_and_empty_batches_stay_aligned(encoder):
    source = NestedDataset.from_dict({"text": ["bad", "a", None, "", "b", "b", "a"], "id": list(range(7))})
    operator = op(skip_op_error=True, batch_size=2, keep_method="first")
    assert operator.run(source)["id"][:] == [0, 1, 2, 3, 4, 6]
    with patch.object(sem, "free_models") as free, pytest.raises(ValueError, match="bad input"):
        op(batch_size=2).run(source)
    free.assert_called_once()


def test_projection_realigns_dropped_batches(encoder, monkeypatch):
    source = NestedDataset.from_dict({"text": ["a", "a", "b", "b"], "id": [0, 1, 2, 3]})
    original_map = NestedDataset.map

    def drop_first_batch(ds, *args, **kwargs):
        return original_map(ds, *args, **kwargs).select([2, 3])

    monkeypatch.setattr(NestedDataset, "map", drop_first_batch)
    operator = op(batch_size=2, keep_method="first")
    assert operator.run(source)["id"][:] == [0, 1, 2]


def test_image_slots_and_pooling(encoder, tmp_path):
    def png(color):
        stream = BytesIO()
        Image.new("RGB", (2, 2), color).save(stream, format="PNG")
        return stream.getvalue()

    path = tmp_path / "green.png"
    path.write_bytes(png("lime"))
    source = NestedDataset.from_dict(
        {
            "images": [["same", "same"], [str(path)], [], None],
            "image_bytes": [[png("red"), png("blue")], [None], [png("red")], None],
        }
    )
    operator = op(modality="image", batch_size=4)
    vectors = operator.run(source, reduce=False)[operator._scratch_embedding_key][:]
    assert vectors[0] == pytest.approx([2**-0.5, 0, 2**-0.5])
    assert vectors[1:] == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], None]
    assert encoder[0] == [4]
    assert operator.compute_hash({"images": []})[operator._scratch_embedding_key] is None
    assert operator.compute_hash({"image_bytes": [png("blue")]})[operator._scratch_embedding_key] == [0.0, 0.0, 1.0]
    direct = source.add_column("id", list(range(4))).select_columns(["id", "images", "image_bytes"])
    annotated = direct.map(operator.compute_hash, batch_size=4)
    assert annotated[operator._scratch_embedding_key][:] == vectors


@pytest.mark.parametrize("sampling", ["all_keyframes", "uniform"])
def test_video_frames_and_cleanup(encoder, sampling):
    frame = Mock()
    frame.to_image.return_value = Image.new("RGB", (2, 2), "red")
    operator = op(modality="video", frame_sampling_method=sampling, frame_num=17, batch_size=2)
    method = "extract_key_frames" if sampling == "all_keyframes" else "extract_video_frames_uniformly"
    with (
        patch.object(sem, "load_video", return_value="container"),
        patch.object(sem, "close_video") as close,
        patch.object(sem, method, side_effect=[[frame] * 17, [], ValueError("decode")]) as extract,
    ):
        ds = NestedDataset.from_dict({"videos": [["a"], ["b"], []]})
        assert operator.run(ds, reduce=False)[operator._scratch_embedding_key][:] == [[1.0, 0.0, 0.0], None, None]
        assert encoder[0] == [16, 1]
        if sampling == "uniform":
            extract.assert_called_with("container", 17)
        with pytest.raises(ValueError, match="decode"):
            operator.compute_hash({"videos": ["bad"]})
        assert close.call_count == 3
