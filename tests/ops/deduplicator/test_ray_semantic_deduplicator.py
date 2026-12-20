"""Offline Ray Data integration and standalone parity tests."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import OPERATORS, load_ops
from data_juicer.ops.deduplicator import RaySemanticDeduplicator, SemanticDeduplicator
from data_juicer.ops.deduplicator import ray_semantic_deduplicator as sem

ray = pytest.importorskip("ray")


@pytest.fixture(scope="module", autouse=True)
def cluster():
    running = ray.is_initialized()
    ray.init(num_cpus=2, ignore_reinit_error=True, include_dashboard=False)
    try:
        yield
    finally:
        if not running:
            ray.shutdown()


def op(**kwargs):
    return RaySemanticDeduplicator(accelerator="cpu", embedding_key="v", **kwargs)


def source(vectors, blocks=2):
    return ray.data.from_items([{"id": i, "v": v} for i, v in enumerate(vectors)], override_num_blocks=blocks)


def ids(dataset):
    return sorted(row["id"] for row in dataset.take_all())


def test_recipe(tmp_path, monkeypatch):
    assert OPERATORS.modules[sem.OP_NAME] is RaySemanticDeduplicator
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.jsonl").write_text('{"text":"test","v":[1,0]}\n')
    config = tmp_path / "recipe.yaml"
    config.write_text(
        "dataset_path: ./data.jsonl\nexecutor_type: ray\nprocess:\n  - ray_semantic_deduplicator:\n"
        "      embedding_key: v\n      centroid_sample_size: 19\n"
    )
    with patch.object(sem, "prepare_model") as prepare:
        (operator,) = load_ops(init_configs(["--config", str(config)], load_configs_only=True).process)
        assert operator.model_key is None and operator.centroid_sample_size == 19
        prepare.assert_not_called()


@pytest.mark.parametrize(
    "kwargs",
    [{"eps": x} for x in (-1, 3, True, np.inf, np.nan)]
    + [{key: value} for key in ("centroid_sample_size", "max_cluster_size") for value in (0, False, 2.5)]
    + [
        {"modality": "sound"},
        {"keep_method": "last"},
        {"keep_method": "quality_score"},
        {"num_clusters": 0},
        {"block_size": 0},
        {"kmeans_max_iter": 0},
        {"seed": -1},
        {"frame_num": 0},
        {"max_length": 0},
        {"pooling_method": "sum"},
        {"frame_sampling_method": "other"},
    ],
)
def test_validation(kwargs):
    with pytest.raises(ValueError):
        op(**kwargs)


def test_resources(monkeypatch):
    monkeypatch.setattr(sem, "ray_gpu_count", lambda: 4)
    assert not op()._use_cuda_for_ray()
    operator = RaySemanticDeduplicator(embedding_key="v")
    assert operator._use_cuda_for_ray()
    monkeypatch.setattr(sem, "ray_gpu_count", lambda: 0)
    assert not operator._use_cuda_for_ray()


@pytest.mark.parametrize("method", ["first", "centroid", "farthest", "quality_score"])
@pytest.mark.parametrize("k", [1, 4])
def test_parity(method, k):
    matrix = np.random.default_rng(8).normal(size=(15, 6)).repeat(3, axis=0)
    matrix[1::3] += 0.01
    rows = [
        {"id": i, "v": v.tolist(), "meta": {"score": [None, np.nan, 4.0, 4.0, 2.0][i % 5]}}
        for i, v in enumerate(matrix)
    ]
    args = dict(keep_method=method, num_clusters=k, quality_score_key="meta.score", block_size=4)
    expected = SemanticDeduplicator(embedding_key="v", accelerator="cpu", **args).run(NestedDataset.from_list(rows))
    assert ids(op(**args).run(ray.data.from_items(rows, override_num_blocks=4))) == sorted(expected["id"])


def test_chain_and_zero_epsilon():
    angles = np.deg2rad([0, 20, 40])
    chain = np.stack([np.cos(angles), np.sin(angles)], axis=1).tolist()
    assert ids(op(keep_method="first", eps=0.1).run(source(chain))) == [0]
    boundary = [[1.0, 0.0], [1.0, 0.001], [1.0, 0.004]]
    assert ids(op(keep_method="first", eps=0.0).run(source(boundary))) == [0, 2]


def test_sample_bound_and_repeatability(monkeypatch):
    vectors = np.random.default_rng(7).normal(size=(60, 12)).repeat(2, axis=0).tolist()
    operator = op(num_clusters=4, centroid_sample_size=24)
    samples = []
    fit = sem._fit

    def record(matrix, *args):
        samples.append(matrix)
        return fit(matrix, *args)

    monkeypatch.setattr(sem, "_fit", record)
    collect = ray.data.Dataset.iter_batches
    sizes = []

    def track(self, *args, **kwargs):
        for batch in collect(self, *args, **kwargs):
            if isinstance(batch, pa.Table) and "_dj_sem_emb" in batch.column_names:
                sizes.append(len(batch))
            yield batch

    monkeypatch.setattr(ray.data.Dataset, "iter_batches", track)
    assert ids(operator.run(source(vectors, 2))) == ids(operator.run(source(vectors, 6))) == list(range(0, 120, 2))
    assert sum(sizes) == 48
    np.testing.assert_array_equal(*samples)


def test_subclusters():
    vectors = np.eye(5).repeat(6, axis=0).tolist()
    operator = op(max_cluster_size=8, keep_method="first")
    assert ids(operator.run(source(vectors, 2))) == ids(operator.run(source(vectors, 5))) == [0, 6, 12, 18, 24]
    with patch.object(sem, "_spherical_kmeans", wraps=sem._spherical_kmeans) as fit:
        table = pa.table({"uid": range(30), "emb": vectors})
        sem._dedup_group(
            table,
            SimpleNamespace(
                uid="uid",
                emb="emb",
                drop="drop",
                keep_method="first",
                max_cluster_size=8,
                kmeans_max_iter=5,
                seed=42,
                block_size=4,
                eps=0.05,
            ),
        )
        assert fit.call_args.args[1] == 4


@pytest.mark.parametrize(
    "vectors, expected",
    [
        ([[1, 0]], [0]),
        ([[1, 0]] * 8, [0]),
        ([[1, 0], [0, 1], [-1, 0]], [0, 1, 2]),
        ([None, [], [0.0, 0.0], [np.nan, 1.0], [np.inf, 1.0]], list(range(5))),
        ([None, [1.0, 0.0], [2.0, 0.0], [], [0.0, 0.0]], [0, 1, 3, 4]),
    ],
)
def test_edges(vectors, expected):
    result = op(keep_method="first").run(source(vectors, min(len(vectors), 2)))
    assert ids(result) == expected
    assert result.schema().names == ["id", "v"]


@pytest.mark.parametrize("method", ["farthest", "centroid"])
def test_empty_valid_block(method):
    invalid = pa.table({"id": [0, 1], "v": [None, [0, 0]]})
    valid = pa.table({"id": [2, 3], "v": [[1, 0], [1, 0]]})
    operator = op(keep_method=method, num_clusters=1)
    assert ids(operator.run(ray.data.from_arrow([invalid, valid]))) == [0, 1, 2]

    # Ray can combine small blocks or skip empty batches before routing.
    fields = SimpleNamespace(
        uid="id", emb="v", valid="valid", cluster="cluster", cos="cos", embedding_key="v", keep_method=method
    )
    empty = sem._valid_rows(sem._normalize(invalid, fields), fields)
    routed = sem._route(empty, fields, np.array([[1, 0]], dtype=np.float32))
    assert len(routed) == 0 and routed.column_names == ["id", "v", "cluster", "cos"]


def test_uint64_candidate_threshold():
    table = pa.table({"id": [0, 1]})
    fields = SimpleNamespace(uid="id", seed=42)
    maximum = (1 << 64) - 1
    with patch.object(sem, "_hashes", return_value=np.array([maximum - 1, maximum], dtype=np.uint64)):
        assert sem._candidates(table, fields, maximum).equals(table)
        assert sem._candidates(table, fields, maximum - 1).equals(table.slice(0, 1))


def test_empty_and_inconsistent():
    empty = ray.data.from_arrow(pa.table({"id": pa.array([], type=pa.int64())}))
    assert op().run(empty).schema() == empty.schema()
    assert op().run(empty).count() == 0
    with pytest.raises(ValueError, match="Inconsistent embedding dimensions"):
        op().run(source([[1, 0]] * 4096 + [[1, 2, 3]]))


def test_missing_column_and_invalid_scores():
    missing = ray.data.from_items([{"id": 1}, {"id": 2}])
    assert ids(op().run(missing)) == [1, 2]
    rows = [{"id": i, "v": [1, 0], "meta": {"s": s}} for i, s in enumerate(["unknown", None, "2", "2"])]
    result = op(keep_method="quality_score", quality_score_key="meta.s").run(ray.data.from_items(rows))
    assert ids(result) == [2]


def test_single_cluster_never_samples(monkeypatch):
    def unexpected(*args):
        raise AssertionError("Single cluster should use the global sum")

    monkeypatch.setattr(RaySemanticDeduplicator, "_sample", unexpected)
    monkeypatch.setattr(sem, "ray_cpu_count", lambda: 1)
    operator = RaySemanticDeduplicator(embedding_key="v", keep_method="first")
    assert ids(operator.run(source([[1, 0], [-1, 0], [1, 0], [-1, 0]]))) == [0, 1]


@pytest.mark.parametrize("fixed", [True, False])
def test_vectorized_arrow(fixed):
    column = pa.array([[4, 1], [3, 4], [0, 0], [1, np.inf]], type=pa.list_(pa.float32(), 2 if fixed else -1))
    with patch.object(sem, "_normalize_vector", side_effect=AssertionError):
        result = sem._vectors(pa.chunked_array([column.slice(1, 1), column.slice(2)]))
    np.testing.assert_allclose(result[0].as_py(), [0.6, 0.8])
    assert result.null_count == 2


@pytest.mark.parametrize("disk", [True, False])
def test_lazy_reuse_projection_and_collisions(tmp_path, disk, monkeypatch):
    rows = [
        {"id": i, "features": {"vector": v}, "_dj_sem_uid": 100 + i, "_dj_sem_emb": "keep", "blob": bytes([i]) * 65536}
        for i, v in enumerate([[1, 0], [1, 0], [0, 1]])
    ]
    operator = RaySemanticDeduplicator(
        embedding_key="features.vector",
        keep_method="first",
        work_dir=str(tmp_path) if disk else None,
        accelerator="cpu",
    )
    embed = RaySemanticDeduplicator._embed

    def check(self, inputs, use_cuda):
        assert set(inputs.schema().names) == {self.uid, "features"}
        if disk:
            anchors = list(tmp_path.glob(".tmp/*/*/anchor"))
            assert anchors
            for path in anchors:
                table = pq.read_table(path)
                assert sorted(zip(table[self.uid].to_pylist(), table["id"].to_pylist())) == list(
                    enumerate(range(len(table)))
                )
        result = embed(self, inputs, use_cuda)
        assert set(result.schema().names) == {self.uid, self.emb, self.valid}
        return result

    monkeypatch.setattr(RaySemanticDeduplicator, "_embed", check)
    drops = RaySemanticDeduplicator._drops

    def check_routed(self, routed, k, use_cuda):
        assert set(routed.schema().names) == {self.uid, self.emb, self.cluster, self.cos}
        return drops(self, routed, k, use_cuda)

    monkeypatch.setattr(RaySemanticDeduplicator, "_drops", check_routed)
    first = operator.run(ray.data.from_items(rows, override_num_blocks=2))
    other = [dict(row, extra=True) for row in rows[:2]]
    second = operator.run(ray.data.from_items(other))
    assert second.take_all() == other[:1]
    assert sorted(first.take_all(), key=lambda row: row["id"]) == [rows[0], rows[2]]
    assert len(list(tmp_path.glob(".tmp/*/*/anchor"))) == (2 if disk else 0)


def test_ray_wrapper():
    from data_juicer.core.data.ray_dataset import RayDataset

    wrapped = RayDataset(source([[1, 0], [1, 0], [0, 1]]))
    assert ids(wrapped.process([op(keep_method="first")]).data) == [0, 2]


@pytest.mark.parametrize(
    "modality,method,expected",
    [
        ("text", "mean", [0, 2]),
        ("text", "cls", [0]),
        ("image", "path", [0, 2]),
        ("video", "uniform", [0, 2]),
        ("video", "all_keyframes", [0, 2]),
        ("text", "error", [0, 1, 2]),
    ],
)
def test_worker_encoder(monkeypatch, tmp_path, modality, method, expected):
    pytest.importorskip("torch")
    from PIL import Image

    path = tmp_path / "red.png"
    Image.new("RGB", (2, 2), "red").save(path)
    blue = tmp_path / "blue.png"
    Image.new("RGB", (2, 2), "blue").save(blue)
    rows = [
        {
            "id": i,
            "text": text,
            "images": [str(path)],
            "image_bytes": [blue.read_bytes()] if i >= 2 else None,
            "videos": [text],
        }
        for i, text in enumerate(["a", "a", "b", "b"])
    ]
    original = sem._RaySemanticEmbedder

    # Install the doubles in the actor process, where model loading actually occurs.
    class Worker(original):
        def __init__(self, op, use_cuda):
            import torch

            class Model(torch.nn.Module):
                def forward(self, values):
                    assert not self.training and not torch.is_grad_enabled()
                    return SimpleNamespace(last_hidden_state=values)

                def get_image_features(self, values):
                    assert not self.training and not torch.is_grad_enabled()
                    return values

            def process(texts=None, images=None, **kwargs):
                if images is not None:
                    return {"values": torch.tensor([list(im.getpixel((0, 0))) for im in images], dtype=torch.float)}
                if method == "error" and "a" in texts:
                    raise ValueError("bad batch")
                return {"values": torch.tensor([[[1.0, 0.0], [1.0, 0.0] if t == "a" else [0.0, 3.0]] for t in texts])}

            with patch.object(sem, "get_model", return_value=(Model(), process)) as loader:
                super().__init__(op, use_cuda)
                loader.assert_called_once_with(op.model_key, rank=None, use_cuda=False)

        def __call__(self, table):
            if modality != "video":
                return super().__call__(table)
            from data_juicer.ops.deduplicator import semantic_deduplicator as standalone

            def frames(value, *args):
                return [SimpleNamespace(to_image=lambda: Image.new("RGB", (2, 2), "red" if value == "a" else "blue"))]

            name = "extract_key_frames" if method == "all_keyframes" else "extract_video_frames_uniformly"
            with (
                patch.object(standalone, "load_video", side_effect=lambda x: x),
                patch.object(standalone, name, side_effect=frames) as sampler,
                patch.object(standalone, "close_video") as close,
            ):
                result = super().__call__(table)
                assert sampler.call_count == close.call_count == len(table)
                return result

    map_batches = ray.data.Dataset.map_batches

    def substitute(self, fn, **kwargs):
        return map_batches(self, Worker if fn is original else fn, **kwargs)

    monkeypatch.setattr(ray.data.Dataset, "map_batches", substitute)
    with patch.object(sem, "prepare_model", return_value="offline"):
        operator = RaySemanticDeduplicator(
            modality=modality,
            accelerator="cpu",
            batch_size=2,
            keep_method="first",
            pooling_method="cls" if method == "cls" else "mean",
            skip_op_error=method == "error",
            frame_sampling_method=method if modality == "video" else "all_keyframes",
        )
    assert ids(operator.run(ray.data.from_items(rows, override_num_blocks=1))) == expected


def test_encoder_pool_limits(monkeypatch):
    from unittest.mock import MagicMock

    monkeypatch.setattr(sem, "ray_cpu_count", lambda: 4)
    with patch.object(sem, "prepare_model", return_value="offline"):
        operator = RaySemanticDeduplicator(num_proc=(1, 8))
    operator.options = {"batch_format": "pyarrow", "runtime_env": None}
    operator.gpu_workers = 4
    operator.gpu_per_actor = 1
    inputs = MagicMock()
    operator._embed(inputs, True)
    assert inputs.materialize.return_value.map_batches.call_args.kwargs["compute"].min_size == 4
    operator._embed(inputs, False)
    assert inputs.map_batches.call_args.kwargs["compute"].max_size == 3
