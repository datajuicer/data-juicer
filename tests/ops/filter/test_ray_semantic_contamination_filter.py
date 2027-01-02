import copy
import json
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pyarrow as pa
import pytest
import ray
import ray.cloudpickle as pickle
import torch
import yaml
from PIL import Image

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.core.data.ray_dataset import RayDataset
from data_juicer.ops import load_ops
from data_juicer.ops.filter import (
    RaySemanticContaminationFilter,
    SemanticContaminationFilter,
)
from data_juicer.ops.filter import ray_semantic_contamination_filter as distributed
from data_juicer.ops.filter import semantic_contamination_filter as sc
from data_juicer.utils.constant import Fields


@pytest.fixture(scope="module", autouse=True)
def runtime():
    ray.init(local_mode=False, num_cpus=2, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


def references(root, *rows):
    paths = {}
    for i, row in enumerate(rows):
        path = root / f"bench{i}.json"
        path.write_text(json.dumps(dict(id=i, **row)), encoding="utf-8")
        paths[f"suite{i}"] = str(path)
    return paths


def vectors(root, **kwargs):
    return RaySemanticContaminationFilter(
        modality="embedding",
        embedding_key="v",
        accelerator="cpu",
        num_proc=2,
        num_cpus=0.5,
        eval_datasets=references(root, {"v": [1, 0]}, {"v": [0, 1]}),
        **kwargs,
    )


def dataset(rows):
    return RayDataset(ray.data.from_items(rows, override_num_blocks=min(len(rows), 4)), auto_op_parallelism=False)


def ordered(data):
    return sorted(data.take_all(), key=lambda row: row["qid"])


class _Encoder(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        assert not self.training and not torch.is_grad_enabled()
        return SimpleNamespace(last_hidden_state=input_ids[:, None, :])

    def get_image_features(self, pixel_values):
        assert not self.training and not torch.is_grad_enabled()
        return pixel_values


def _processor(items=None, images=None, **kwargs):
    if images is not None:
        return {"pixel_values": torch.tensor([im.getpixel((0, 0)) for im in images])}
    return {
        "input_ids": torch.tensor([[word == "a", word == "b", word == "c"] for word in items]),
        "attention_mask": torch.ones(len(items), 1),
    }


class _Offline:
    def _encode(self, items, rank):
        if self.modality == "embedding":
            return super()._encode(items, rank)
        return sc._encode_batch(_Encoder(), _processor, items, self.modality, self.pooling, self.max_length)

    def _items(self, row, reference=False, context=False):
        if self.modality != "video":
            yield from super()._items(row, reference, context)
            return
        frame = SimpleNamespace(to_image=lambda: Image.open(row["videos"][0]).convert("RGB"))
        with patch.multiple(
            sc,
            load_video=lambda path: object(),
            close_video=lambda obj: None,
            extract_video_frames_uniformly=lambda obj, n: [frame] * n,
        ):
            yield from super()._items(row, reference, context)


class _Local(_Offline, SemanticContaminationFilter):
    pass


class _Distributed(_Offline, RaySemanticContaminationFilter):
    pass


@pytest.mark.parametrize("modality", ["embedding", "text", "image", "video"])
@pytest.mark.parametrize("audit_only", [False, True])
def test_parity(tmp_path, modality, audit_only):
    if modality == "embedding":
        rows = [{"v": v} for v in ([1, 0], [0, 1], [-1, -1], [0, 0])]
    elif modality == "text":
        rows = [{"text": word} for word in ("a", "b", "c", "")]
    else:
        rows = []
        for i in range(4):
            pixels = np.random.default_rng(i).integers(0, 255, (32, 32, 3), dtype=np.uint8)
            pixels[0, 0] = np.eye(3, dtype=np.uint8)[i % 3] * 255
            path = tmp_path / f"{i}.png"
            Image.fromarray(pixels).save(path)
            rows.append({modality + "s": [str(path)]})
    args = dict(
        eval_datasets=references(tmp_path, *rows[:2]),
        modality=modality,
        embedding_key="v",
        model_path=None if modality == "embedding" else "stub",
        audit_only=audit_only,
        accelerator="cpu",
        num_proc=2,
        num_cpus=0.5,
        batch_size=2,
        phash_threshold=0,
    )
    inputs = [dict(row, qid=i) for i, row in enumerate(rows * 2)]
    local = _Local(**args)
    expected = [local.compute_stats_single(dict(row)) for row in inputs]
    kept = [row for row in expected if local.process_single(row)]
    assert len(kept) == len(inputs) if audit_only else 0 < len(kept) < len(inputs)
    if modality in ("image", "video"):
        assert [row[Fields.stats][local.match_stage_key] for row in expected[:4]] == [
            "phash",
            "phash",
            "none",
            "embedding",
        ]
    op = _Distributed(**args, ray_execution_mode="task")
    assert ordered(dataset(inputs).process([op]).data) == kept
    assert ordered(op.run(dataset(inputs)).data) == kept
    assert ordered(op.run(dataset(inputs).data, reduce=False)) == expected


@pytest.mark.parametrize("mode", ["actor", "task"])
@pytest.mark.parametrize("saved", [True, False])
def test_one_driver_index(tmp_path, mode, saved):
    path = tmp_path / "index"
    opts = dict(
        modality="embedding",
        embedding_key="v",
        accelerator="cpu",
        batch_size=2,
        num_proc=2,
        num_cpus=0.5,
        ray_execution_mode=mode,
    )
    if saved:
        vectors(tmp_path, index_path=str(path))
        opts["index_path"] = str(path)
    else:
        opts["eval_datasets"] = references(tmp_path, {"v": [1, 0]})
    with (
        patch.object(sc, "iter_eval_records", wraps=sc.iter_eval_records) as records,
        patch.object(sc.SemanticContaminationIndex, "load", wraps=sc.SemanticContaminationIndex.load) as load,
        patch.object(distributed.ray, "put", wraps=ray.put) as put,
    ):
        op = RaySemanticContaminationFilter(**opts)
        original = op._init_kwargs
        # Any worker opening a source or a saved manifest would now fail.
        for file in tmp_path.rglob("*"):
            if file.is_file():
                file.unlink()
        assert not op._prepare_for_ray_map_batches()
        assert op._init_kwargs is not original and original == opts
        assert op._init_kwargs["index_path"] is op._init_kwargs["eval_datasets"] is None
        assert op._init_kwargs["rebuild_index"] is False
        rows = [{"v": [1, i % 2], "qid": i} for i in range(16)]
        got = ordered(dataset(rows).process([op]).data)
        assert [x["qid"] for x in got] == list(range(1, 16, 2))
        assert (records.call_count, load.call_count) == (int(not saved), int(saved))
        assert [c.args[0] for c in put.call_args_list if isinstance(c.args[0], sc.SemanticContaminationIndex)] == [
            op._index
        ]


def test_pickle_and_partition(tmp_path):
    v = np.random.default_rng(3).standard_normal(32768).tolist()
    op = RaySemanticContaminationFilter(
        references(tmp_path, {"v": v}), "embedding", embedding_key="v", accelerator="cpu"
    )
    before = op._fingerprint_bytes()
    op._prepare_for_ray_map_batches()
    assert op._fingerprint_bytes() == before
    for value in (op, op.process, op.compute_stats):
        raw = pickle.dumps(value)
        assert len(raw) < 32768 and op._index.embeddings.tobytes() not in raw
    with patch.object(distributed.ray, "get", wraps=ray.get) as get:
        clone = copy.deepcopy(op)
        assert clone._local_index is None
        assert pickle.loads(pickle.dumps(op.process))({Fields.stats: [{op.match_stage_key: "none"}]}) == [True]
        get.assert_not_called()
        actor = type(op)(*op._init_args, **op._init_kwargs)
        assert clone._index is actor._index
        assert not clone._index.embeddings.flags.writeable
        get.assert_called_once()
    assert actor.compute_stats_single({"v": v})[Fields.stats][op.match_stage_key] == "embedding"


def test_partition_copies_before_preparation(tmp_path):
    op = vectors(tmp_path)
    with patch.object(distributed.ray, "put", wraps=ray.put) as put, ThreadPoolExecutor(2) as pool:
        copies = list(pool.map(copy.deepcopy, [op, op]))
        put.assert_called_once_with(op._index)
    for clone in copies:
        assert clone._local_index is None
        assert clone._ray_index_ref == op._ray_index_ref
        assert not clone._prepare_for_ray_map_batches()
    copies[0].audit_only = True
    hits = {Fields.stats: [{op.match_stage_key: "embedding"}]}
    assert copies[0].process(hits) == [True]
    assert copies[1].process(hits) == op.process(hits) == [False]
    assert copies[0].compute_stats({"v": [[1, 0]]})[Fields.stats][0][op.match_stage_key] == "embedding"


def test_joint_visual_audit_and_refinement(tmp_path):
    image = tmp_path / "image.png"
    Image.fromarray(np.random.default_rng(5).integers(0, 255, (32, 32, 3), dtype=np.uint8)).save(image)
    src = references(tmp_path, {"images": [str(image)]})
    rows = [{"qid": 0, "images": [str(image)]}, {"qid": 1, "images": []}]
    for refine, stage in [(False, "phash"), (True, "embedding")]:
        op = _Distributed(
            eval_datasets=src,
            modality="image",
            model_path="stub",
            accelerator="cpu",
            num_proc=1,
            num_cpus=0.5,
            ray_execution_mode="actor",
            refine_with_embedding=refine,
        )
        path = tmp_path / "joint.json"
        result = op.run(dataset(rows), audit_report_path=str(path))
        assert [r["qid"] for r in ordered(result.data)] == [1]
        report = json.loads(path.read_text())
        assert report["stage_counts"][stage] == 1
        assert report["benchmark_stage_hits"]["suite0"][stage] == 1
        assert report["benchmark_hit_rates"] == {"suite0": 0.5}


def test_audit(tmp_path, caplog):
    path = tmp_path / "report.json"
    op = vectors(tmp_path, audit_report_path=str(path), audit_only=True)
    rows = [{"qid": i, "v": v} for i, v in enumerate(([1, 0], [0, 1], [-1, -1], [0, 0]))]
    scored = dataset(rows).process([op]).data.materialize()
    assert "summarize_audit" in caplog.text and not path.exists()
    report = op.summarize_audit(scored)
    assert json.loads(path.read_text()) == report
    assert (report["total_rows"], report["clean_rows"], report["contaminated_rows"]) == (4, 2, 2)
    assert report["contamination_rate"] == 0.5
    assert report["stage_counts"] == dict(embedding=2, phash=0, none=2)
    assert report["benchmark_hits"] == {"suite0": 1, "suite1": 1}
    assert report["benchmark_hit_rates"] == {"suite0": 0.25, "suite1": 0.25}
    assert report["benchmark_stage_hits"] == {key: dict(embedding=1, phash=0) for key in report["benchmarks"]}
    assert report["score_summary"] == pytest.approx(
        dict(count=4, min=-(2**-0.5), max=1, mean=(2 - 2**-0.5) / 4, p50=0, p90=0.9999, p95=0.9999, p99=0.9999)
    )
    assert op.summarize_audit(RayDataset(scored.repartition(1))) == report
    with patch.object(distributed.os, "replace", side_effect=OSError("replace failed")), pytest.raises(OSError):
        distributed._publish({}, path)
    assert json.loads(path.read_text()) == report and not list(tmp_path.glob(".audit-*"))


def test_empty_and_filter_report(tmp_path):
    path = tmp_path / "audit.json"
    op = vectors(tmp_path)
    rows = [{"qid": i, "v": v} for i, v in enumerate(([1, 0], [0, 1], [-1, -1]))]
    assert [row["qid"] for row in ordered(op.run(dataset(rows).data, audit_report_path=str(path)))] == [2]
    assert json.loads(path.read_text())["total_rows"] == 3
    empty = ray.data.from_items([])
    with patch.object(empty, "materialize", wraps=empty.materialize) as materialize:
        assert op.run(empty, audit_report_path=str(path)) is empty
        materialize.assert_not_called()
    report = json.loads(path.read_text())
    assert report["total_rows"] == report["contamination_rate"] == report["score_summary"]["count"] == 0
    assert report["score_summary"]["mean"] is report["score_summary"]["p99"] is None


def test_empty_arrow_audit(tmp_path):
    path = tmp_path / "empty.json"
    empty = ray.data.from_arrow(pa.table({"v": pa.array([], type=pa.list_(pa.float32()))}))
    op = vectors(tmp_path, audit_report_path=str(path))
    assert op.run(empty).take_all() == []
    report = json.loads(path.read_text())
    assert report["total_rows"] == report["score_summary"]["count"] == 0
    assert report["benchmark_hits"] == {"suite0": 0, "suite1": 0}


def test_excluded_tracer_skips_predicate_wrapper(tmp_path):
    op = vectors(tmp_path)
    tracer = SimpleNamespace(should_trace_op=lambda name: name != op._name)
    with (
        patch("data_juicer.core.tracer.is_ray_mode", return_value=False),
        patch.object(distributed, "wrap_filter_with_tracer") as wrap,
    ):
        result = op.run(dataset([{"v": [1, 0]}, {"v": [-1, -1]}]), tracer=tracer)
        wrap.assert_not_called()
    assert [row["v"] for row in result.data.take_all()] == [[-1, -1]]


def test_audit_requires_scored_rows(tmp_path):
    with pytest.raises(ValueError, match=Fields.stats):
        vectors(tmp_path).summarize_audit(dataset([{"v": [1, 0]}]))


def test_driver_cuda_cleanup_on_build_failure(tmp_path):
    with (
        patch.object(RaySemanticContaminationFilter, "use_cuda", return_value=True),
        patch.object(SemanticContaminationFilter, "_build_index", side_effect=RuntimeError("encoder failed")),
        patch.object(distributed, "free_models") as release,
    ):
        with pytest.raises(RuntimeError, match="encoder failed"):
            RaySemanticContaminationFilter(model_path="stub", eval_datasets=references(tmp_path, {"text": "a"}))
        release.assert_called_once_with()


@pytest.mark.parametrize("batched", [True, False])
def test_payload_cache_and_invalid(tmp_path, batched):
    op = vectors(tmp_path, batch_mode=batched, score_key="similarity", match_stage_key="decision")
    blob = bytes(range(256)) * 4096
    cached = dict(zip(op._stats_keys, (0.1, "saved", "42", "none")))
    rows = [
        dict(qid=i, v=v, **{Fields.stats: cached if i == 0 else {"similarity": 0.2}}, payload=blob, image_bytes=[blob])
        for i, v in enumerate(([1, 0], [1, 0], [0, 0], [float("nan"), 0], [0, float("inf")]))
    ]
    result = ordered(op.run(dataset(rows)).data)
    assert [row["qid"] for row in result] == [0, 2, 3, 4]
    assert result[0][Fields.stats] == cached
    for row in result:
        assert set(row) == set(rows[0]) and row["payload"] == blob and row["image_bytes"] == [blob]
        if row["qid"]:
            assert row[Fields.stats]["similarity"] == 0 and row[Fields.stats]["decision"] == "none"


def test_recipe(tmp_path):
    sources = references(tmp_path, {"v": [1, 0]})
    args = dict(
        eval_datasets=sources,
        modality="embedding",
        embedding_key="v",
        accelerator="cpu",
        audit_report_path=str(tmp_path / "audit.json"),
    )
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        yaml.safe_dump(
            dict(
                dataset_path=sources["suite0"],
                np=1,
                use_cache=False,
                export_path=str(tmp_path / "out.jsonl"),
                process=[{distributed.OP_NAME: args}],
            )
        )
    )
    cfg = init_configs(args=["--config", str(recipe)], load_configs_only=True)
    (op,) = load_ops(cfg.process)
    assert isinstance(op, RaySemanticContaminationFilter) and op.is_batched_op()
    assert op.audit_report_path == args["audit_report_path"]
    with pytest.raises(RuntimeError, match="SemanticContaminationFilter"):
        op.run(NestedDataset.from_list([{"v": [1, 0]}]))
    for bad in ("", " ", 42):
        with pytest.raises(ValueError, match="audit_report_path"):
            RaySemanticContaminationFilter(audit_report_path=bad)
