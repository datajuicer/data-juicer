import json
import random
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml

from data_juicer.core.data import NestedDataset
from data_juicer.ops.deduplicator import RaySubstringDeduplicator, SubstringDeduplicator
from data_juicer.ops.deduplicator import ray_substring_deduplicator as module
from data_juicer.ops.deduplicator._substring_span_index import INTERVAL_DTYPE
from data_juicer.ops.deduplicator.substring_deduplicator import _audit_type
from data_juicer.ops.load import load_ops

from .test_substring_deduplicator import _oracle

ray = pytest.importorskip("ray")
AUDIT = "substring_dedup_audit"


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    started = not ray.is_initialized()
    if started:
        ray.init(address="local", num_cpus=2, include_dashboard=False)
    yield
    if started:
        ray.shutdown()


def _rows(texts, strings=False):
    return [
        {"order": f"doc-{i:04}" if strings else 10 * i - 30, "text": text, "id": f"source-{i}", "extra": [i]}
        for i, text in enumerate(texts)
    ]


def _canonical(rows):
    ordered = sorted(rows, key=lambda row: row["order"])
    return json.dumps(ordered, sort_keys=True, ensure_ascii=False).encode()


def _parity(rows, blocks=4, mask=None, **kwargs):
    ordered = sorted(rows, key=lambda row: row["order"])
    reference_args = {
        name: value
        for name, value in kwargs.items()
        if name in ("min_length", "action", "replacement_separator", "source_id_key", "audit_field")
    }
    expected = SubstringDeduplicator(num_proc=1, **reference_args).run(NestedDataset.from_list(ordered))
    kwargs.setdefault("num_partitions", 4)
    op = RaySubstringDeduplicator(order_key="order", num_workers=2, batch_size=3, **kwargs)
    op._fingerprint_mask = mask
    result = op.run(ray.data.from_items(rows, override_num_blocks=blocks))
    actual = result.take_all()
    assert [row["order"] for row in actual] == [row["order"] for row in rows]
    assert _canonical(actual) == _canonical(list(expected))
    stats = op._last_run_stats
    assert stats["total_docs"] == len(rows)
    assert stats["total_postings"] * 16 == stats["shuffle_posting_bytes"]
    assert stats["candidate_postings"] == stats["normal_postings"] + stats["hot_postings"]
    assert stats["total_shuffle_bytes"] == sum(
        stats[f"shuffle_{kind}_bytes"] for kind in ("posting", "slice", "interval")
    )
    return sorted(actual, key=lambda row: row["order"]), stats


@pytest.mark.parametrize(
    "strings,source,blocks", [(True, "order", 4), (False, "order", 8), (False, "id", 4), (True, None, 8)]
)
@pytest.mark.parametrize("action,audit", [("audit", AUDIT), ("rewrite", "report"), ("rewrite", None)])
def test_exact_parity(strings, source, blocks, action, audit):
    texts = [
        "",
        "ab",
        "abc",
        "xabc",
        "abcabc",
        "cde",
        "fgh",
        "abcdefgh",
        "abcfgh",
        "我🧡中\r\n文\n字",
        "🧡中\r\n文\n字🌟",
        "a\nb",
        "a\r\nb",
        "aaaaaaa",
        "aaaaaa",
    ]
    rows = _rows(texts, strings)
    random.Random(5).shuffle(rows)
    _parity(
        rows,
        blocks,
        min_length=3,
        action=action,
        replacement_separator="〈删〉",
        audit_field=audit,
        source_id_key=source,
    )


@pytest.mark.parametrize("mask", [3, 0])
@pytest.mark.parametrize("hot", [False, True])
def test_forced_collisions_and_bounded_overflow(mask, hot, tmp_path):
    text = "".join(chr(700 + i) for i in range(225))
    texts = [text, "X" + text[30:120] + "Y", text[100:] + "unrelated", "别的内容🌟", text + text[:48]]
    rows, stats = _parity(
        _rows(texts)[::-1],
        mask=mask,
        min_length=5,
        action="rewrite",
        replacement_separator="*",
        hot_key_threshold=2 if hot else 10**9,
        max_memory_bytes=1024,
        temp_dir=tmp_path,
    )
    assert [(r[AUDIT], r["text"]) for r in rows] == _oracle(texts, 5, "*")
    assert stats["hot_key_passes_triggered"] == int(hot)
    assert stats["hot_bucket_splits" if hot else "collision_spills"] > 0
    assert not list(tmp_path.iterdir())


def test_hot_template_retains_every_owner_occurrence():
    template = "shared\n中文🧡"
    rows = _rows([template * 3] + [f"{i}{template}{template}" for i in range(9)])[::-1]
    hot, stats = _parity(rows, min_length=4, action="rewrite", hot_key_threshold=3, hot_key_salts=4)
    normal, cold_stats = _parity(rows, min_length=4, action="rewrite", hot_key_threshold=10**9)
    assert stats["hot_key_passes_triggered"] == 1
    assert stats["hot_postings"] == cold_stats["normal_postings"] > 0
    assert stats["hot_fingerprints"] == len(template)
    assert hot[0]["text"] == template * 3
    assert [r["text"] for r in hot[1:]] == list("012345678")
    assert _canonical(hot) == _canonical(normal)


def test_only_coalesced_cross_document_slices_are_fetched():
    rows = _rows(["aaa重复🧡xyz", "bb重复🧡xyz", "tttttttttt", "zzzzzzzzzz"])
    _, stats = _parity(rows, min_length=3, num_partitions=1)
    assert stats["shuffle_slice_bytes"] == 2 * len("重复🧡xyz".encode())
    assert stats["shuffle_interval_bytes"] == 16
    assert stats["candidate_postings"] == 8


@pytest.mark.parametrize("n", [0, 1])
def test_typed_empty_or_singleton(n):
    block = pa.table({"order": pa.array([1] * n, pa.int32()), "data": pa.array(["abcabc"] * n, pa.large_string())})
    op = RaySubstringDeduplicator(
        order_key="order", text_key="data", source_id_key="order", action="rewrite", min_length=3
    )
    result = op.run(ray.data.from_arrow_refs([ray.put(block)]))
    out = ray.get(result.to_arrow_refs()[0])
    assert out.column_names == ["order", "data", AUDIT]
    assert out.column(AUDIT).type == _audit_type(pa.int32())
    assert out.column("data").equals(block.column("data"))
    assert len(out) == n
    if n:
        assert out.column(AUDIT)[0].as_py()["source_references"] == []


@pytest.mark.parametrize(
    "keys",
    [None, [None, 1], [None, None], [1, 1], [True, False], [1.0, float("nan")], [["a"], ["b"]], [{"v": 1}, {"v": 2}]],
)
def test_invalid_order(keys):
    columns = {"text": ["a", "b"]}
    if keys is not None:
        columns["order"] = keys
    ds = ray.data.from_arrow_refs(ray.put(pa.table(columns)))
    with pytest.raises(ValueError, match="order"):
        RaySubstringDeduplicator(order_key="order").run(ds)


@pytest.mark.parametrize("key,values", [("order", [1, 1]), ("order", [1, "a"]), ("id", ["a", 1])])
def test_invalid_cross_block_keys(key, values):
    rows = _rows(["abc", "abc"])
    refs = [ray.put(pa.Table.from_pylist([{**row, key: val}])) for row, val in zip(rows, values)]
    ds = ray.data.from_arrow_refs(refs)
    with pytest.raises(ValueError):
        RaySubstringDeduplicator(order_key="order", source_id_key="id").run(ds)


@pytest.mark.parametrize("column,value", [("text", None), ("text", 1), ("id", True), ("id", None), ("id", ["a"])])
def test_invalid_text_or_source(column, value):
    row = {**_rows(["abc"])[0], column: value}
    ds = ray.data.from_arrow_refs(ray.put(pa.Table.from_pylist([row])))
    with pytest.raises(ValueError, match=column):
        RaySubstringDeduplicator(order_key="order", source_id_key="id").run(ds)


def test_invalid_parameters_and_non_ray():
    invalid = {
        "order_key": ["", None, True],
        "min_length": [0, -1, True, 1.2],
        "action": ["drop", None],
        "replacement_separator": [None, 5],
        "audit_field": [None, "", "text", "__dj__uid", False],
        "source_id_key": ["", False, AUDIT],
        "num_partitions": [0, 257, True, 2.5],
        "hot_key_threshold": [1, False, 3.5],
        "hot_key_salts": [1, 65, True, 2.0],
        "max_memory_bytes": [1023, True, 1024.0],
        "batch_size": [0, True, 2.0],
        "num_workers": [0, False, 2.5],
        "temp_dir": ["", 42, b"path"],
    }
    for name, values in invalid.items():
        for value in values:
            with pytest.raises(ValueError):
                RaySubstringDeduplicator(**{name: value})
    op = RaySubstringDeduplicator()
    assert op._supported_exec_modes == ("ray",)
    with pytest.raises(NotImplementedError, match="Ray datasets only"):
        op.run(NestedDataset.from_dict({"text": ["abc"]}))
    assert op._last_run_stats["total_docs"] == 0


def test_partition_convergence():
    rows = _rows(["abcd", "cde", "abcde", "abclll", "abcdefgh", "xyz", "lllabc", "abcdef", "deff"])
    random.Random(8).shuffle(rows)
    results = set()
    for p in (1, 2, 4, 8):
        for salts in (2, 4):
            out, _ = _parity(
                rows, min_length=3, num_partitions=p, hot_key_threshold=3, hot_key_salts=salts, action="rewrite"
            )
            results.add(_canonical(out))
    assert len(results) == 1


def test_balanced_hot_shards():
    rows = np.array([(fp, doc, 0) for fp in range(10) for doc in (0, 1)], dtype=module.RECORD_DTYPE)
    locations = np.array([[0, 0], [1, 0]], dtype=np.uint32)
    normal, *shards, metadata = module._partition_filter_and_split(2, 4, locations, 3, rows)
    assert not len(normal)
    assert metadata[1] == (0, 20, 10)
    assert [len(shard) for shard in shards] == [5] * 4
    assert sorted(np.concatenate(shards).tolist()) == sorted(rows.tolist())


@pytest.mark.parametrize("order,source", [("text", None), ("order", "text"), ("text", "text")])
def test_driver_never_fetches_text(monkeypatch, order, source):
    texts = ["a-private-document", "b-private-document"]
    ds = ray.data.from_items(_rows(texts)[::-1], override_num_blocks=2)

    original_get = ray.get

    def metadata_only(ref, *args, **kwargs):
        result = original_get(ref, *args, **kwargs)
        assert not isinstance(result, pa.Table)
        assert "private-document" not in repr(result)
        return result

    op = RaySubstringDeduplicator(
        order_key=order, source_id_key=source, min_length=4, hot_key_threshold=2, num_partitions=1
    )
    with monkeypatch.context() as patch:
        patch.setattr(ray, "get", metadata_only)
        output = op.run(ds)
    rows = output.take_all()
    assert rows[0][AUDIT]["source_doc_indices"] == [0]
    if source:
        assert rows[0][AUDIT]["source_doc_ids"] == [texts[0]]


def test_interval_replay():
    a = np.array([(2, 1, 6, 1), (2, 2, 4, 1)], dtype=INTERVAL_DTYPE)
    b = np.array([(2, 4, 7, 0), (2, 6, 7, 1)], dtype=INTERVAL_DTYPE)
    replay = [b, a, b, a, a]
    assert np.array_equal(module._reduce_doc_intervals([a, b]), module._reduce_doc_intervals(replay))
    block = pa.table({"text": ["AabcdefB"], "order": [17]})

    def apply(parts):
        return module._apply_block_intervals(block, [2], parts, "text", "rewrite", "*", AUDIT, None, None, None, 1)

    out = apply([a, b])
    assert out.equals(apply(replay))
    assert out["text"].to_pylist() == ["A*B"]
    record = out[AUDIT][0].as_py()
    assert record["duplicate_spans"] == [[1, 7]]
    assert record["source_references"] == [
        {"source_doc_idx": 1, "start": 1, "end": 7},
        {"source_doc_idx": 0, "start": 4, "end": 7},
    ]


def test_ray_verification_retry(monkeypatch, tmp_path):
    marker = tmp_path / "first-attempt"
    verify = module._verify_normal_partition

    def fail_once(*args):
        if not marker.exists():
            marker.touch()
            raise RuntimeError("transient verification error")
        return verify(*args)

    monkeypatch.setattr(module, "_verify_normal_partition", fail_once)
    _parity(_rows(["abc", "zabc", "xyz", "abcz"])[::-1], min_length=3, num_partitions=1, action="rewrite")
    assert marker.exists()


def test_worker_failure_cleans_scratch(monkeypatch, tmp_path):
    def fail_after_spill(*args):
        from data_juicer.ops.deduplicator import ray_substring_deduplicator as worker

        original = worker._read_spill

        def fail(path, budget):
            assert path.exists()
            raise ValueError("failed after spill")

        worker._read_spill = fail
        try:
            return worker._verify_normal_partition(*args)
        finally:
            worker._read_spill = original

    monkeypatch.setattr(module, "_verify_normal_partition", fail_after_spill)
    text = "".join(chr(700 + i) for i in range(180))
    op = RaySubstringDeduplicator(
        order_key="order", min_length=4, num_partitions=1, max_memory_bytes=1024, temp_dir=tmp_path
    )
    op._fingerprint_mask = 0
    with pytest.raises(ValueError, match="failed after spill"):
        op.run(ray.data.from_items(_rows([text, text])))
    assert not list(tmp_path.iterdir())
    assert op._last_run_stats["normal_postings"] == 354


def test_yaml_and_ray_dataset():
    from data_juicer.core.data.ray_dataset import RayDataset

    config = Path(module.__file__).resolve().parents[2] / "config" / "config_all.yaml"
    process = yaml.safe_load(config.read_text(encoding="utf-8"))["process"]
    entry = next(item for item in process if module.OP_NAME in item)
    (op,) = load_ops([entry])
    assert isinstance(op, RaySubstringDeduplicator)
    text = "a" * 50
    ds = RayDataset(ray.data.from_items([{"__dj__uid": 2, "text": "z" + text}, {"__dj__uid": 1, "text": text}]))
    rows = ds.process([op]).data.take_all()
    assert rows[0][AUDIT]["source_doc_indices"] == [0]
    assert rows[0][AUDIT]["duplicate_spans"] == [[1, 51]]
    assert rows[1][AUDIT]["source_doc_indices"] == []
