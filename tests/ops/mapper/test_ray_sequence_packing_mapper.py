"""Offline Ray Data tests for the terminal sequence packing adapter."""

from functools import partial

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops.mapper import SequencePackingMapper
from data_juicer.ops.mapper import sequence_packing_mapper as packing
from data_juicer.utils.constant import RAY_JOB_ENV_VAR

from . import test_sequence_packing_mapper as standalone

ray = pytest.importorskip("ray")
tiny_lm = standalone.tiny_lm


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    if ray.is_initialized():
        yield
        return
    ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False)
    try:
        yield
    finally:
        ray.shutdown()


def _table(n=19, source_type=pa.string()):
    tokens = [[i + 1] * (i % 5 + 2) for i in range(n)]
    ids = [f"id-{i}" if pa.types.is_string(source_type) else i + 100 for i in range(n)]
    return pa.table(
        {
            "tokens": tokens,
            "targets": [[row[0], -100] + [v + 10 for v in row[2:]] for row in tokens],
            "doc_id": pa.array(ids, source_type),
            "text": [" x " * 1024] * n,
            "meta": [{"unused": i} for i in range(n)],
        }
    )


def _op(**options):
    kwargs = dict(input_ids_key="tokens", labels_key="targets", window_size=8, max_seq_len=12, num_proc=1)
    return SequencePackingMapper(auto_op_parallelism=False, **{**kwargs, **options})


def _verify(table, rows, source_key):
    expected = {}
    for i, row in enumerate(table.to_pylist()):
        key = row[source_key] if source_key else i
        expected[key] = {
            "source_id": key,
            "input_ids": row["tokens"],
            "position_ids": list(range(len(row["tokens"]))),
            "labels": [-100] + row["targets"][1:],
        }
    actual = {}
    total = 0
    for pack in rows:
        assert 0 < len(pack["input_ids"]) <= 12
        total += len(pack["input_ids"])
        for doc in packing.unpack_packed_sequence(pack):
            assert doc["source_id"] not in actual
            actual[doc["source_id"]] = doc
    assert len(actual) == len(table)
    assert actual == expected
    assert total == sum(map(len, table["tokens"].to_pylist()))


@pytest.mark.parametrize("strategy", ["bfd", "ffd", "next_fit"])
@pytest.mark.parametrize("labels", [None, "targets"])
@pytest.mark.parametrize("source_type", [None, pa.string(), pa.int32(), pa.int64()])
def test_same_window_exact_parity(strategy, labels, source_type):
    table = _table(source_type=source_type or pa.string())
    op = _op(
        source_id_key="doc_id" if source_type else None,
        labels_key=labels,
        pack_strategy=strategy,
        batch_size=2,
    )
    expected = op.run(NestedDataset(table))
    result = op.run_ray(ray.data.from_arrow(table)).materialize()
    assert result.schema().base_schema == expected.features.arrow_schema
    assert result.take_all() == expected.to_list()


@pytest.mark.parametrize("source_key", [None, "doc_id"])
@pytest.mark.parametrize("workers", [1, 4])
def test_uneven_blocks_conserve_tokens_and_unique_sources(source_key, workers):
    from data_juicer.core.data.ray_dataset import RayDataset

    table = _table(36)
    blocks = [table.slice(i, size) for i, size in [(0, 0), (0, 7), (7, 13), (20, 0), (20, 5), (25, 11)]]
    dataset = RayDataset(ray.data.from_arrow(blocks))
    op = _op(source_id_key=source_key, num_proc=workers)
    assert op._requires_shared_arrow_schema is (source_key is None)
    expected = standalone._features("string" if source_key else "int64", labels=True)
    assert dataset._run_single_op(op, set(table.column_names)) == set(expected)
    result = dataset.data.materialize()
    assert result.schema().base_schema == expected.arrow_schema
    _verify(table, result.take_all(), source_key)


def test_internal_index_name_cannot_shadow_tokens_or_labels():
    name = "__dj_sequence_packing_source_id__"
    table = _table().select(["tokens", "targets"]).rename_columns([name, name + "_"])
    op = _op(input_ids_key=name, labels_key=name + "_")
    result = op.run_ray(ray.data.from_arrow(table))
    _verify(_table(), result.take_all(), None)


def test_implicit_indices_are_repeatable_without_driver_row_reads(monkeypatch):
    table = _table()
    dataset = ray.data.from_arrow([table.slice(0, 8), table.slice(8)])
    original_order = dataset.context.execution_options.preserve_order
    op = _op(num_proc=2)
    with monkeypatch.context() as guard:
        for method in ("take", "take_all", "iter_rows", "iter_batches"):
            guard.setattr(ray.data.Dataset, method, lambda *a, **kw: pytest.fail("unexpected driver read"))
        first = op.run_ray(dataset).materialize()
        second = op.run_ray(dataset).materialize()
    assert dataset.context.execution_options.preserve_order == original_order
    for result in (first, second):
        _verify(table, result.take_all(), None)


def test_direct_arrow_explicit_indices_and_reused_labels():
    table = _table(5)
    op = _op(window_size=2, labels_key="tokens")
    indices = [70, 5, 7, 8, 9]
    expected = op.process_batched(table.select(["tokens"]).to_pydict(), indices)
    assert op.process(table, indices).to_pydict() == expected
    with pytest.raises(ValueError, match="indices"):
        op.process(table, indices=indices[:-1])


@pytest.mark.parametrize("mask", [True, False])
@pytest.mark.parametrize("ignore", [-100, -1])
def test_prompt_and_segment_masks(mask, ignore):
    table = pa.table({"tokens": [[3, 2, 1], [4, 5]], "targets": [[3, -100, 1], [4, 5]]})
    op = _op(ignore_index=ignore, mask_segment_first_label=mask)
    (row,) = op.run_ray(ray.data.from_arrow(table)).take_all()
    assert row["labels"] == [ignore if mask else 3, -100, 1, ignore if mask else 4, 5]


def test_ray_attention_and_shifted_loss_isolation(tiny_lm):
    import torch

    table = pa.table({"tokens": [[3, 2, 1, 9], [4, 5, 6]]})
    (row,) = _op(labels_key="tokens").run_ray(ray.data.from_arrow(table)).take_all()
    ids, positions, offsets = row["input_ids"], row["position_ids"], row["cu_seqlens"]
    start = offsets[1]
    logits, embeddings = tiny_lm(ids, positions, offsets)
    assert logits.dtype == torch.float64 and logits.device.type == "cpu"
    losses = standalone._shifted_loss(logits, row["labels"])[start - 1 :]
    assert losses[0].item() == 0
    (grad,) = torch.autograd.grad(losses.sum(), embeddings)
    assert grad[:start].abs().max().item() == 0
    assert grad[start:].abs().max().item() > 0
    for i in range(start):
        changed = ids.copy()
        changed[i] += 1
        other, _ = tiny_lm(changed, positions, offsets)
        assert torch.equal(logits[start:], other[start:])
        assert torch.equal(losses, standalone._shifted_loss(other, row["labels"])[start - 1 :])


@pytest.mark.parametrize("source_key", [None, "doc_id"])
@pytest.mark.parametrize("labels", [None, "targets"])
@pytest.mark.parametrize("n", [0, 19])
def test_empty_or_all_dropped_schema(source_key, labels, n):
    table = _table().slice(0, n)
    op = _op(source_id_key=source_key, labels_key=labels, max_seq_len=1, oversize_policy="drop")
    expected = standalone._features("string" if source_key else "int64", labels is not None).arrow_schema
    result = op.run_ray(ray.data.from_arrow(table)).materialize()
    assert result.schema().base_schema == expected
    assert result.count() == 0
    assert op.process(table).equals(expected.empty_table())


@pytest.mark.parametrize(
    "column,values,reason",
    [
        ("tokens", [[], [1]], "Empty input_ids"),
        ("tokens", [[1] * 13, [1]], "exceeding max_seq_len"),
        ("targets", [[1], [2, 3, 4]], "lengths differ"),
        ("doc_id", [None, "valid"], "source_id cannot be None"),
    ],
)
def test_bad_rows_raise_value_error(column, values, reason, monkeypatch):
    monkeypatch.setattr(ray.data.DataContext.get_current(), "raise_original_map_exception", True)
    table = _table(2)
    table = table.set_column(table.column_names.index(column), column, pa.array(values))
    op = _op(source_id_key="doc_id", labels_key=None if column == "tokens" else "targets")
    with pytest.raises(ValueError, match=reason):
        op.process(table)
    with pytest.raises(ValueError, match=reason):
        op.run_ray(ray.data.from_arrow(table)).materialize()


@pytest.mark.parametrize("missing", ["tokens", "targets", "doc_id"])
def test_missing_column_fails_before_projection(missing, monkeypatch):
    dataset = ray.data.from_arrow(_table().drop([missing]))
    monkeypatch.setattr(dataset, "select_columns", lambda *a: pytest.fail("unexpected projection"))
    with pytest.raises(ValueError, match=f"Missing required columns.*{missing}"):
        _op(source_id_key="doc_id").run_ray(dataset)


def test_missing_dataset_schema(monkeypatch):
    dataset = ray.data.from_arrow(_table())
    monkeypatch.setattr(dataset, "schema", lambda: None)
    with pytest.raises(ValueError, match="Missing required columns.*tokens"):
        _op().run_ray(dataset)


@pytest.mark.parametrize("source", [1.0, True, [1], {"id": 3}, None, b"id"])
def test_unsupported_id_schema_fails_before_projection(source, monkeypatch):
    table = pa.table({"tokens": [[1]], "doc_id": [source]})
    dataset = ray.data.from_arrow(table)
    monkeypatch.setattr(dataset, "map_batches", lambda *a, **kw: pytest.fail("unexpected scheduling"))
    op = _op(source_id_key="doc_id", labels_key=None)
    with pytest.raises(ValueError, match="scalar string or integer"):
        op.run_ray(dataset)
    with pytest.raises(ValueError, match="scalar string or integer"):
        op.process(table)


@pytest.mark.parametrize("source_type", [pa.large_string(), pa.uint64()])
def test_arrow_source_dtype_preserved(source_type):
    value = "x" if pa.types.is_large_string(source_type) else 2**64 - 1
    table = pa.table({"tokens": [[1]], "doc_id": pa.array([value], source_type)})
    result = _op(source_id_key="doc_id", labels_key=None).run_ray(ray.data.from_arrow(table)).materialize()
    assert result.schema().base_schema.field("source_ids").type == pa.list_(source_type)
    assert result.take_all()[0]["source_ids"] == [value]


@pytest.mark.parametrize("policy", ["drop", "truncate"])
def test_oversize_retains_expected_labels_and_sources(policy):
    table = pa.table({"tokens": [[1, 2, 3], [4, 5]], "targets": [[6, 7, 8], [9, 10]]})
    result = _op(oversize_policy=policy, max_seq_len=2).run_ray(ray.data.from_arrow(table))
    docs = [doc for row in result.take_all() for doc in packing.unpack_packed_sequence(row)]
    expected = [(0, [1, 2], [-100, 7]), (1, [4, 5], [-100, 10])]
    if policy == "drop":
        expected = expected[1:]
    assert [(doc["source_id"], doc["input_ids"], doc["labels"]) for doc in docs] == expected


def test_skipping_is_scoped_to_the_invalid_window():
    table = pa.table({"tokens": [[1], [2], [], [4], [5], [6]], "text": ["unused"] * 6})
    op = _op(window_size=2, skip_op_error=True, labels_key=None)
    direct = op.process(table)
    assert direct["source_ids"].to_pylist() == [[0, 1], [4, 5]]
    assert direct.schema == standalone._features().arrow_schema
    assert op.process(table.slice(2, 2)).equals(direct.schema.empty_table())
    result = op.run_ray(ray.data.from_arrow(table)).materialize()
    assert result.schema().base_schema == direct.schema
    assert result.take_all() == direct.to_pylist()


def test_projection_precedes_conversion_on_driver_and_workers(monkeypatch):
    table = _table()
    original = packing._pack_arrow_batch

    def check_projection(batch, **kwargs):
        assert batch.column_names == ["tokens", "targets", "doc_id"]
        return original(batch, **kwargs)

    monkeypatch.setattr(packing, "_pack_arrow_batch", check_projection)
    op = _op(source_id_key="doc_id")
    direct = op.process(table)
    assert direct.schema == standalone._features("string", labels=True).arrow_schema
    result = op.run_ray(ray.data.from_arrow(table)).materialize()
    assert result.schema().base_schema == direct.schema
    assert result.take_all() == direct.to_pylist()


def test_actor_pool_packs_stateless_windows():
    table = _table()
    op = _op(ray_execution_mode="actor", num_proc=1)
    result = op.run_ray(ray.data.from_arrow(table))
    assert result.take_all() == op.process(table).to_pylist()


@pytest.mark.parametrize("mode", ["ray", "ray_partitioned"])
@pytest.mark.parametrize("source_key", [None, "doc_id"])
def test_yaml_executor_parquet_round_trip(tmp_path, monkeypatch, mode, source_key):
    from data_juicer.core.executor.ray_executor import RayExecutor
    from data_juicer.core.executor.ray_executor_partitioned import (
        PartitionedRayExecutor,
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(RAY_JOB_ENV_VAR, "1")
    monkeypatch.setattr(ray, "init", partial(ray.init, include_dashboard=False))
    monkeypatch.setattr(ray.data.DataContext.get_current().execution_options, "preserve_order", True)
    table = _table(33)
    pq.write_table(table, tmp_path / "input.parquet")
    recipe = {
        "executor_type": mode,
        "ray_address": "local",
        "dataset_path": str(tmp_path / "input.parquet"),
        "export_path": str(tmp_path / "out.parquet"),
        "work_dir": str(tmp_path / "work"),
        "np": 2,
        "partition": {"mode": "manual", "num_of_partitions": 3},
        "checkpoint": {"enabled": False},
        "skip_op_error": False,
        "process": [
            # Force real per-partition work before the implicit-ID convergence point.
            {"whitespace_normalization_mapper": {}},
            {
                "sequence_packing_mapper": dict(
                    input_ids_key="tokens",
                    labels_key="targets",
                    source_id_key=source_key,
                    max_seq_len=12,
                    window_size=8,
                )
            },
        ],
    }
    path = tmp_path / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe))
    cfg = init_configs(["--config", str(path)], load_configs_only=True)
    executor = RayExecutor(cfg) if mode == "ray" else PartitionedRayExecutor(cfg)
    executor.run()
    if mode == "ray_partitioned":
        assert executor.num_partitions == 3
        assert executor._execution_boundaries(executor._dag_ops) == ([1] if source_key is None else [])
    exported = pq.read_table(cfg.export_path)
    assert exported.schema == standalone._features("string" if source_key else "int64", labels=True).arrow_schema
    _verify(table, exported.to_pylist(), source_key)
