"""Offline Ray Data integration and parity with the single-machine selector."""

import inspect
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import OPERATORS, Selector, load_ops
from data_juicer.ops.selector import (
    QualityDiversitySelector,
    RayQualityDiversitySelector,
)
from data_juicer.ops.selector import quality_diversity_selector as local
from data_juicer.ops.selector import ray_quality_diversity_selector as qd

ray = pytest.importorskip("ray")
STRATEGIES = ("k_center", "facility_location", "d4")


@pytest.fixture(scope="module", autouse=True)
def cluster():
    running = ray.is_initialized()
    ray.init(num_cpus=1, include_dashboard=False, ignore_reinit_error=True)
    try:
        yield
    finally:
        if not running:
            ray.shutdown()


def op(**kwargs):
    return RayQualityDiversitySelector(**{"topk": 3, "embedding_key": "v", "accelerator": "cpu", **kwargs})


def data(n=30):
    rng = np.random.default_rng(11)
    return [dict(id=i, v=rng.normal(size=5).tolist(), q=float(rng.random())) for i in range(n)]


def source(rows, blocks=2):
    return ray.data.from_items(rows, override_num_blocks=blocks)


def ids(dataset):
    return [row["id"] for row in dataset.take_all()]


def test_dispatch():
    from data_juicer.core.data.ray_dataset import RayDataset

    class Incomplete(Selector):
        _supported_exec_modes = ("ray",)

    class First(Incomplete):
        def run_ray(self, dataset):
            return dataset.limit(1)

    dataset = RayDataset(source(data()))
    with pytest.raises(NotImplementedError, match="run_ray"):
        dataset._run_single_op(Incomplete())
    with pytest.raises(NotImplementedError, match="does not support"):
        dataset._run_single_op(QualityDiversitySelector(embedding_key="v", topk=1))
    dataset._run_single_op(First())
    assert ids(dataset.data) == [0]


def test_convergence_and_replay():
    from data_juicer.core.data.ray_dataset import RayDataset
    from data_juicer.core.executor.dag_execution_strategies import is_global_operation

    selector = op(num_clusters=1)
    assert selector.is_global_operation is True and is_global_operation(selector)
    assert "ray_partitioned" in selector._supported_exec_modes
    rows = data()
    ds = NestedDataset.from_list(rows)
    expected = list(selector.process(ds)["id"])
    assert len(expected) == 3 and list(selector.run(ds)["id"]) == expected
    result = RayDataset(source(rows), auto_op_parallelism=False).process([selector])
    assert ids(result.data) == expected
    assert not hasattr(selector, "uid")


def test_recipe(tmp_path, monkeypatch):
    assert OPERATORS.modules[qd.OP_NAME] is RayQualityDiversitySelector
    cfg_path = Path(qd.__file__).parents[2] / "config/config_all.yaml"
    entry = next(x[qd.OP_NAME] for x in yaml.safe_load(cfg_path.read_text())["process"] if qd.OP_NAME in x)
    params = inspect.signature(RayQualityDiversitySelector.__init__).parameters
    assert set(entry) == set(params) - {"self", "args", "kwargs"}
    for name, value in entry.items():
        if name not in ("top_ratio", "embedding_key"):
            assert params[name].default == value
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data.jsonl").write_text('{"text":"test","v":[1,0]}\n')
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "dataset_path: ./data.jsonl\nexecutor_type: ray\nprocess:\n  - ray_quality_diversity_selector:\n"
        "      topk: 1\n      embedding_key: v\n      centroid_sample_size: 17\n"
    )
    (selector,) = load_ops(init_configs(["--config", str(recipe)], load_configs_only=True).process)
    assert isinstance(selector, RayQualityDiversitySelector) and selector.centroid_sample_size == 17


@pytest.mark.parametrize(
    "args",
    [
        {"topk": None},
        {"top_ratio": 0.3},
        {"topk": True},
        {"topk": -1},
        {"topk": None, "top_ratio": 1.1},
        {"selection_strategy": "random"},
        {"quality_weight": np.nan},
        {"invalid_embedding_policy": "keep"},
        {"missing_quality_policy": "skip"},
        {"higher_is_better": 1},
        {"modality": "audio"},
        {"embedding_key": None},
        {"num_clusters": 0},
        {"block_size": 0},
        {"frame_num": 0},
        {"model_params": "bad"},
        {"seed": -1},
        {"centroid_sample_size": 0},
        {"centroid_sample_size": False},
        {"centroid_sample_size": 2.5},
    ],
)
def test_validation(args):
    with pytest.raises(ValueError):
        op(**args)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("policy", [None, "min", "median", "drop"])
def test_parity(strategy, policy):
    rows = data(18)
    rows[2]["v"] = [0.0] * 5
    rows[4]["v"] = [np.nan] * 5
    rows[6]["q"] = None
    rows[7]["q"] = np.nan
    rows[4]["q"] = 1e3
    kwargs = dict(
        topk=7,
        num_clusters=1,
        selection_strategy=strategy,
        embedding_key="v",
        accelerator="cpu",
        higher_is_better=False,
        quality_key="q" if policy else None,
        missing_quality_policy=policy or "min",
        invalid_embedding_policy="drop" if policy == "drop" else "tail",
    )
    expected = QualityDiversitySelector(**kwargs).process(NestedDataset.from_list(rows))
    assert ids(op(**kwargs).run_ray(source(rows, 3))) == list(expected["id"])


@pytest.mark.parametrize("quality", [[2**53, 2**53 + 1, 2**53 + 2, 2**53 + 1], [np.nan, 3.0, 3.0, 4.0]])
def test_exact_topk(quality):
    rows = [dict(id=i, v=[1, 0], q=q) for i, q in enumerate(quality)]
    selector = op(quality_key="q", quality_weight=1, topk=2)
    expected = list(selector.local.process(NestedDataset.from_list(rows))["id"])
    assert ids(selector.run_ray(source(rows))) == expected


def test_split_cluster_summaries():
    rows = pa.table({"cluster": [0, 2, 2, 0, 0], "quality": [0.25, 0.5, 1.0, 0.75, 0.5]})
    stats = pa.concat_tables([qd._counts(rows.slice(0, 2), 3), qd._counts(rows.slice(2), 3)])
    assert stats["cluster"].to_pylist() == [0, 1, 2, 0, 1, 2]
    # The first batch spans two summaries and repeats cluster 0.
    sizes, sums = qd._reduce_counts([stats.slice(0, 4), stats.slice(4)], 3)
    np.testing.assert_array_equal(sizes, [3, 0, 2])
    np.testing.assert_array_equal(sums, [1.5, 0, 1.5])


def test_quota_equivalence():
    rng = np.random.default_rng(2)
    for _ in range(100):
        n, c, k = rng.integers(1, 100, 3)
        labels = rng.integers(c, size=n)
        q = rng.random(n)
        for quality in (True, False):
            expected = local.allocate_balanced_cluster_quotas(labels, q, c, k, quality)
            actual = qd.allocate_quotas_from_stats(
                np.bincount(labels, minlength=c), np.bincount(labels, weights=q, minlength=c), k, quality
            )
            np.testing.assert_array_equal(actual, expected)


def test_global_quality():
    # The second cluster has the larger score span, but lower global mean.
    rows = [dict(id=i, v=[1.0, 0.0] if i < 2 else [0.0, 1.0], q=q) for i, q in enumerate([0.9, 0.95, 0.1, 0.2])]
    select = RayQualityDiversitySelector._select

    def check(operator, routed, quotas):
        scores = {row["uid"]: row["quality"] for row in routed.take_all()}
        assert scores[1] > scores[0] > scores[3] > scores[2]
        return select(operator, routed, quotas)

    with patch.object(RayQualityDiversitySelector, "_select", check):
        result = ids(op(quality_key="q", num_clusters=2).run_ray(source(rows)))
    assert result == [0, 1, 3]


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_sample_and_budget(strategy):
    rows = data(60)
    samples = []
    original = qd._fit

    def fit(sample, operator, cuda):
        samples.append(sample)
        return original(sample, operator, cuda)

    selector = op(quality_key="q", selection_strategy=strategy, num_clusters=6, centroid_sample_size=19, topk=13)
    with patch.object(qd, "_fit", fit):
        first, second = [ids(selector.run_ray(source(rows, n))) for n in (2, 6)]
    assert len(set(first)) == 13 and first == second == sorted(first)
    assert samples[0].shape == (19, 5)
    np.testing.assert_array_equal(*samples)
    assert len(set(ids(selector.run_ray(source(rows[::-1], 4))))) == 13


def test_payload_and_spill(tmp_path):
    rows = [dict(id=i, v=[i, 1], _dj_qd_uid=i + 7, emb=b"binary", payload=bytes([i])) for i in range(12)]
    selector = op(work_dir=str(tmp_path), num_clusters=4)
    output = selector.run_ray(source(rows))
    files = list(tmp_path.glob(".tmp/*/*/anchor/*.parquet"))
    assert files
    assert sorted(v for f in files for v in pq.read_table(f)["_dj_qd_uid_"].to_pylist()) == list(range(12))
    result = output.take_all()
    assert len(result) == 3 and result == [rows[i] for i in sorted(r["id"] for r in result)]
    unordered = op(preserve_order=False, num_clusters=4).run_ray(source(rows)).take_all()
    assert sorted(unordered, key=lambda r: r["id"]) == result


def test_invalid_and_tail():
    rows = [dict(id=i, v=v, q=float(i)) for i, v in enumerate(([1.0, 0.0], None, [np.nan, 0.0], [0.0, 0.0]))]
    ds = source(rows)
    assert ids(op(quality_key="q").run_ray(ds)) == [0, 2, 3]
    assert ids(op(invalid_embedding_policy="drop").run_ray(ds)) == [0]
    with pytest.raises(Exception, match="Invalid embedding at row"):
        op(invalid_embedding_policy="raise").run_ray(ds)
    invalid = source(rows[1:])
    assert ids(op(topk=2).run_ray(invalid)) == [1, 2]
    empty = op(invalid_embedding_policy="drop").run_ray(invalid)
    assert empty.count() == 0 and empty.schema().names == ds.schema().names


def test_dimensions_and_columns():
    with pytest.raises(ValueError, match="dimensions"):
        op().run_ray(source([dict(v=[1.0]), dict(v=[2.0, 3.0])]))
    with pytest.raises(KeyError, match="absent"):
        op(quality_key="absent.child").run_ray(source(data()))


def test_unordered_all_eligible_fit():
    rows = data(4)
    rows[1]["v"] = None
    selector = op(preserve_order=False, invalid_embedding_policy="drop")
    with (
        patch.object(RayQualityDiversitySelector, "_plan", side_effect=AssertionError("unexpected planning")),
        patch.object(RayQualityDiversitySelector, "_select", side_effect=AssertionError("unexpected selection")),
    ):
        assert sorted(ids(selector.run_ray(source(rows)))) == [0, 2, 3]


def test_empty_non_arrow_schema():
    dataset = Mock()
    dataset.schema.return_value.base_schema = object()
    assert op(topk=0).run_ray(dataset) is dataset.limit.return_value
    dataset.limit.assert_called_once_with(0)


def test_no_work():
    ds = source(data())
    with patch.object(qd, "prepare_model") as prepare:
        with patch.object(ds, "materialize", side_effect=AssertionError("zero budget read")):
            assert op(topk=0).run_ray(ds).count() == 0
        for dataset, budget in ((ds, 0), (ds.limit(0), 1)):
            out = op(embedding_key=None, model_path="unused", topk=budget).run_ray(dataset)
            assert out.count() == 0 and out.schema().names == ds.schema().names
        prepare.assert_not_called()
    assert ids(op(topk=100).run_ray(ds)) == list(range(30))
    assert ids(op().run_ray(source(data(1), 1))) == [0]


def test_dotted_paths():
    rows = [dict(id=i, stats=dict(vec=[1.0, i], score=None if i < 3 else i)) for i in range(6)]
    assert ids(op(embedding_key="stats.vec", quality_key="stats.score", quality_weight=1).run_ray(source(rows))) == [
        3,
        4,
        5,
    ]


@pytest.mark.parametrize("typ", [pa.list_(pa.float32()), pa.list_(pa.float32(), 2)])
def test_dense_slice(typ):
    arr = pa.array([[2.0, 3.0], [0.0, 1.0], [1.0, 0.0]], type=typ).slice(1)
    np.testing.assert_array_equal(qd._dense(pa.chunked_array([arr])), [[0, 1], [1, 0]])


@pytest.mark.parametrize(
    "modality,method",
    [("text", "uniform"), ("image", "uniform"), ("video", "uniform"), ("video", "all_keyframes"), ("video", "error")],
)
def test_actor(monkeypatch, tmp_path, modality, method):
    pytest.importorskip("torch")
    from PIL import Image

    red, blue = tmp_path / "red.png", tmp_path / "blue.png"
    Image.new("RGB", (2, 2), "red").save(red)
    Image.new("RGB", (2, 2), "blue").save(blue)
    rows = [
        dict(
            id=i,
            text=s,
            images=[str(red)],
            image_bytes=[blue.read_bytes() if s == "b" else b"broken"],
            videos=[s],
            q=1 if i == 0 else 0,
        )
        for i, s in enumerate("aabb")
    ]
    original = qd._RayMultimodalEmbedder

    class OfflineActor(original):
        # Patch dependencies inside the Ray worker process.
        def __init__(self, operator, use_cuda):
            import torch

            class Model(torch.nn.Module):
                def forward(self, values):
                    assert not self.training and not torch.is_grad_enabled()
                    if method == "error":
                        raise ValueError("broken forward")
                    return values

            def processor(text=None, images=None, **kwargs):
                if text is not None:
                    values = [[1, 0] if s == "a" else [0, 1] for s in text]
                else:
                    values = [list(im.getpixel((0, 0))) for im in images]
                return {"values": torch.tensor(values, dtype=torch.float32)}

            with (
                patch.object(qd, "prepare_model", return_value="offline") as prepare,
                patch.object(qd, "get_model", return_value=(Model(), processor)) as load,
            ):
                super().__init__(operator, use_cuda)
                prepare.assert_called_once()
                load.assert_called_once_with("offline", use_cuda=False)

        def __call__(self, table):
            if modality != "video":
                return super().__call__(table)
            from types import SimpleNamespace

            from data_juicer.ops.selector import (
                quality_diversity_selector as standalone,
            )

            def frames(value, *args):
                image = Image.new("RGB", (2, 2), "red" if value == "a" else "blue")
                return [SimpleNamespace(to_image=lambda: image)] * 3

            sampler = "extract_key_frames" if method == "all_keyframes" else "extract_video_frames_uniformly"
            with (
                patch.object(standalone, "load_video", side_effect=lambda v: v),
                patch.object(standalone, sampler, side_effect=frames) as sample,
                patch.object(standalone, "close_video") as close,
            ):
                try:
                    result = super().__call__(table)
                except ValueError as exc:
                    assert method == "error" and str(exc) == "broken forward"
                    close.assert_called_once()
                    raise RuntimeError("closed after forward failure") from exc
                assert close.call_count == sample.call_count == len(table)
                return result

    map_batches = ray.data.Dataset.map_batches

    def replace(self, fn, **kwargs):
        return map_batches(self, OfflineActor if fn is original else fn, **kwargs)

    monkeypatch.setattr(ray.data.Dataset, "map_batches", replace)
    operator = op(
        topk=2,
        quality_key="q",
        embedding_key=None,
        model_path="offline",
        modality=modality,
        invalid_embedding_policy="raise",
        frame_sampling_method="uniform" if method == "error" else method,
        num_clusters=1,
        encode_batch_size=2,
    )
    if method == "error":
        with pytest.raises(Exception, match="closed after forward failure"):
            operator.run_ray(source(rows))
    else:
        assert ids(operator.run_ray(source(rows))) == [0, 2]


def test_partitioned_preflight(monkeypatch):
    from datasets import enable_caching, is_caching_enabled

    from data_juicer.core.executor.gpu_memory_probe import (
        _run_probe_stage,
        needs_gpu_probe,
    )

    monkeypatch.setattr(qd, "ray_gpu_count", lambda: 0)
    selector = op(accelerator="cuda", num_clusters=1)
    assert needs_gpu_probe(selector)
    assert not needs_gpu_probe(op(accelerator="cuda", num_gpus=1))
    rows = data(12)
    caching = is_caching_enabled()
    try:
        output = _run_probe_stage(type(selector), (), selector._init_kwargs, rows, measure_memory=False)
    finally:
        if caching:
            enable_caching()
    assert ids(selector.run_ray(source(rows))) == [r["id"] for r in output["rows"]]


def test_fractional_gpus(monkeypatch):
    monkeypatch.setattr(qd, "ray_gpu_count", lambda: 4)
    selector = op(accelerator="cuda", num_gpus=0.6)
    selector._resources()
    assert selector.gpu_workers == 4
    with pytest.raises(ValueError, match="GPU"):
        op(accelerator="cuda", num_gpus=5)._resources()


def test_empty_clusters_and_filtering():
    rows = [dict(id=i, v=[1.0, 0.0], q=None if i % 2 else float(i)) for i in range(16)]
    selected = op(
        quality_key="q",
        selection_strategy="d4",
        missing_quality_policy="drop",
        num_clusters=8,
        topk=None,
        top_ratio=0.25,
    )
    assert ids(selected.run_ray(source(rows, 4))) == [8, 10, 12, 14]
    # More clusters than slots exercises zero-quota filtering before shuffle.
    assert len(ids(op(num_clusters=10, topk=2).run_ray(source(data(), 3)))) == 2


def test_scoring_overflow_and_constant():
    for raw in ([-1.7e308, 0, 1.7e308], [1.0, 1.0, 1.0]):
        expected = local.extract_and_normalize_quality(raw, True, "min")[0]
        np.testing.assert_array_equal(qd._normalize(np.array(raw), min(raw), max(raw)), expected)
