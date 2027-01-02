"""Offline tests of the Arrow streaming summary and its mergeable states."""

import csv
import json
import struct
import sys
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from datasets import Dataset

from data_juicer.analysis import (
    BuiltinKLLSketch,
    DatasetQuantileState,
    FieldQuantileState,
    OverallAnalysis,
    StreamingQuantileAnalysis,
    merge_states,
)
from data_juicer.analysis.streaming_quantiles import (
    DEFAULT_STREAMING_PERCENTILES,
    DataSketchesKLLSketch,
    iter_arrow_chunks,
    resolve_kll_backend,
    tie_aware_rank_error,
)
from data_juicer.config.config import build_base_parser
from data_juicer.core import Analyzer, NestedDataset
from data_juicer.utils.constant import Fields, StatsKeys

RANKS = (0.5, 0.95, 0.99)


def _state(batch, **kwargs):
    state = DatasetQuantileState(backend="builtin", **kwargs)
    state.update_arrow_batch(batch)
    return state


def _check_estimates(field, finite):
    exact = np.sort(finite)
    assert field.finite_count == len(exact) == field.sketch.n
    assert field.min_value == field.sketch.get_quantile(0) == exact[0]
    assert field.max_value == field.sketch.get_quantile(1) == exact[-1]
    assert field.mean == pytest.approx(exact.mean())
    assert field.std == pytest.approx(exact.std(ddof=1))
    estimates = field.sketch.get_quantiles(RANKS)
    assert list(estimates.values()) == sorted(estimates.values())
    for q, estimate in estimates.items():
        assert tie_aware_rank_error(exact, q, estimate) <= 0.005


def test_rank_intervals():
    exact = np.array([1, 2, 2, 2, 7])
    for rank in (0.2, 0.5, 0.8):
        assert tie_aware_rank_error(exact, rank, 2) == 0
    assert tie_aware_rank_error(exact, 0.95, 2) == pytest.approx(0.15)
    assert tie_aware_rank_error(exact, 0.5, 4) == pytest.approx(0.3)
    assert tie_aware_rank_error(exact, 1, -1) == 1


def test_skew_ties_sparse_and_lists():
    rng = np.random.default_rng(6)
    n = 100000
    sparse = rng.exponential(size=n)
    absent = rng.random(n) < 0.8
    data = {
        "lognormal": rng.lognormal(2, 2, n),
        "pareto": rng.pareto(1.5, n),
        "exponential": rng.exponential(size=n),
        "buckets": rng.integers(5, size=n),
        "zeros": np.where(rng.random(n) < 0.9, 0, sparse),
        "constant": np.full(n, 7.0),
    }
    offsets = np.r_[0, (~absent).cumsum()].astype(np.int32)
    table = pa.table(
        dict(data, sparse=pa.array(sparse, mask=absent), lists=pa.ListArray.from_arrays(offsets, sparse[~absent]))
    )
    analysis = StreamingQuantileAnalysis(table, backend="builtin", chunk_size=4097)
    summary = analysis.analyze()
    assert summary["total_rows"] == n
    assert summary["fields"]["sparse"]["null_count"] == absent.sum()
    assert summary["fields"]["lists"]["empty_list_count"] == absent.sum()
    for name, field in analysis.state.fields.items():
        _check_estimates(field, data[name] if name in data else sparse[~absent])


@pytest.mark.parametrize("dtype", [pa.list_(pa.float64()), pa.large_list(pa.float64()), pa.list_(pa.float64(), 3)])
def test_list_nulls_and_nonfinite(dtype):
    values = [[2, None, 5], None, [np.nan, -np.inf, np.inf], [1, 7, None]]
    variable = not pa.types.is_fixed_size_list(dtype)
    if variable:
        values += [[], [3]]
    field = _state(pa.table({"x": pa.array(values, type=dtype)})).fields["x"]
    assert field.sample_count == len(values)
    assert field.null_count == 3
    assert field.null_list_count == 1
    assert field.null_element_count == 2
    assert field.empty_list_count == int(variable)
    assert field.nan_count == field.neg_inf_count == field.pos_inf_count == 1
    assert field.non_finite_count == 3
    _check_estimates(field, [1, 2, 5, 7] + ([3] if variable else []))


def test_fixed_size_list_masks_physical_children_and_slice():
    arr = pa.FixedSizeListArray.from_arrays(
        pa.array([0, 0, 1, 2, 99999, None, 3, 4]), 2, mask=pa.array([False, False, True, False])
    )
    field = _state(pa.record_batch({"a": arr.slice(1)})).fields["a"]
    assert field.null_count == field.null_list_count == 1
    assert field.null_element_count == 0
    _check_estimates(field, [1, 2, 3, 4])


def test_contaminated_blocks_and_null_sublists():
    first = pa.table({"scalar": [np.inf, None, 5.0, np.nan], "list": [[None], [], None, []]})
    second = pa.table({"scalar": [-np.inf, np.nan, -4.0, 6.0], "list": [[7.0, np.nan], [], [2.0], None]})
    combined = merge_states(map(_state, [first, second]))
    scalar, lists = combined.fields["scalar"], combined.fields["list"]
    assert (scalar.null_count, scalar.nan_count, scalar.pos_inf_count, scalar.neg_inf_count) == (1, 2, 1, 1)
    assert scalar.non_finite_count == 4
    assert (lists.empty_list_count, lists.null_list_count, lists.null_element_count, lists.nan_count) == (3, 2, 1, 1)
    _check_estimates(scalar, [-4, 5, 6])
    _check_estimates(lists, [2, 7])
    assert DatasetQuantileState.from_bytes(combined.to_bytes()).summarize() == combined.summarize()


def test_degenerate_and_small_exact():
    assert StreamingQuantileAnalysis([]).analyze()["total_rows"] == 0
    assert _state(pa.table({"x": pa.array([], pa.int64())})).fields["x"].sample_count == 0
    table = pa.table(
        {
            "unknown": pa.nulls(3),
            "nulls": pa.nulls(3, type=pa.float64()),
            "empty": [[], [], []],
            "bad": [np.nan, np.inf, -np.inf],
            "one": [None, 1.25, np.nan],
            "decimal": [Decimal("1.5"), Decimal("3.2"), None],
        }
    )
    state = _state(table)
    assert state.fields["empty"].empty_list_count == 3
    assert state.fields["bad"].non_finite_count == 3
    for name in ("unknown", "nulls", "empty", "bad"):
        field = state.fields[name]
        assert field.mean is field.min_value is field.max_value is field.std is None
        assert field.sketch.get_quantiles(RANKS) == dict.fromkeys(RANKS)
    one = state.fields["one"]
    assert one.std is None and one.mean == 1.25
    assert one.sketch.get_quantiles(RANKS) == dict.fromkeys(RANKS, 1.25)
    _check_estimates(state.fields["decimal"], [1.5, 3.2])
    assert DatasetQuantileState.from_bytes(state.to_bytes()).summarize() == state.summarize()
    sketch = BuiltinKLLSketch(k=8)
    sketch.update_array(np.arange(8)[::-1])
    assert sketch.get_quantiles([0, 0.25, 0.5, 0.95, 1]) == {0: 0, 0.25: 1, 0.5: 3, 0.95: 7, 1: 7}


@pytest.mark.parametrize("parent", [Fields.stats, Fields.meta])
def test_parent_mask_and_field_projection(parent):
    struct_array = pa.StructArray.from_arrays(
        [pa.array([5, 0, 10]), pa.array([[1, 2], [], [3]])],
        names=["__dj__x", "__dj__y"],
        mask=pa.array([False, True, False]),
    )
    fields = _state(pa.record_batch({parent: struct_array})).fields
    scalar, lists = fields["__dj__x"], fields["__dj__y"]
    assert scalar.sample_count == lists.sample_count == 3
    assert scalar.null_count == lists.null_count == 1
    assert lists.empty_list_count == lists.null_list_count == 0
    _check_estimates(scalar, [5, 10])
    _check_estimates(lists, [1, 2, 3])


def test_requested_fields_and_nonnumeric_types():
    table = pa.table(
        {
            Fields.stats: [{"x": 5, "string": "abc", "bool": True, "dict": {"x": 2}, "binary": b"a", "tags": ["tag"]}],
            Fields.meta: [{"__dj__y": 9, "z": 10}],
            "top": [1],
        }
    )
    assert set(_state(table).fields) == {"x", "__dj__y"}
    for names in (
        ["x", "__dj__y", "z"],
        ["stats.x", "meta.__dj__y", "meta.z"],
        [f"{Fields.stats}.x", f"{Fields.meta}.__dj__y", f"{Fields.meta}.z"],
    ):
        result = StreamingQuantileAnalysis([table, *table.to_batches()], fields=names + ["top"]).analyze()
        assert result["total_rows"] == 2
        assert set(result["fields"]) == {"x", "__dj__y", "z", "top"}
        assert result["fields"]["top"]["source_section"] == "top_level"


@pytest.mark.parametrize("nested", [False, True])
def test_hf_indices_and_projection(nested):
    ds = Dataset.from_dict({"text": ["ignore"] * 5, Fields.stats: [{"length": v} for v in [100, 10, 400, 30, 8]]})
    selected = ds.select([3, 1, 3, 4])
    assert selected._indices is not None
    for logical, expected in [(ds, [100, 10, 400, 30, 8]), (selected, [30, 10, 30, 8]), (selected.take(2), [30, 10])]:
        if nested:
            logical = NestedDataset(logical)
        batches = list(iter_arrow_chunks(logical, [Fields.stats], 2))
        assert all(len(batch) <= 2 and batch.schema.names == [Fields.stats] for batch in batches)
        analysis = StreamingQuantileAnalysis(logical, chunk_size=2, backend="builtin")
        assert analysis.analyze()["total_rows"] == len(expected)
        _check_estimates(analysis.state.fields["length"], expected)
        empty = StreamingQuantileAnalysis(logical, fields=["missing"]).analyze()
        assert empty["total_rows"] == len(expected) and empty["fields"] == {}


@pytest.mark.skipif(not hasattr(pa, "json_"), reason="Arrow JSON extension unavailable")
def test_json_stats_projected_before_type_inference():
    stats = pa.array(['{"x":1,"unused":"a"}', None, '{"x":3,"unused":[4]}'], type=pa.json_())
    table = pa.table({Fields.stats: stats, Fields.meta: pa.array(["{}", "{}", "{}"], type=pa.json_())})
    result = StreamingQuantileAnalysis(table, fields=["stats.x"]).analyze()
    assert result["fields"]["x"]["null_count"] == 1
    assert result["fields"]["x"]["mean"] == 2


def test_sketch_conservation_rng_and_ownership():
    before = np.random.get_state()
    sketch = BuiltinKLLSketch(k=16, seed=9)
    sketch.update_array(np.array([]))
    sketch.merge(BuiltinKLLSketch(k=16))
    assert sketch.n == sketch.retained_items == 0
    for size in [17, 50, 1001, 99, 100000]:
        values = np.arange(size, dtype=np.float64)
        sketch.update_array(values)
        values.fill(-100)
        assert sum(level.size << h for h, level in enumerate(sketch._levels)) == sketch.n
        assert all(level.base is None for level in sketch._levels)
        assert sketch.retained_items <= 3 * sketch.k + 8 * len(sketch._levels)
    assert sketch.get_quantile(0) == 0 and sketch.get_quantile(1) == 99999
    restored = BuiltinKLLSketch.from_bytes(sketch.to_bytes())
    for obj in (restored, sketch):
        obj.update_array(np.arange(123))
    assert restored.to_bytes() == sketch.to_bytes()
    after = np.random.get_state()
    np.testing.assert_array_equal(before[1], after[1])
    assert before[2:] == after[2:]
    for invalid in ([np.inf], [np.nan], [[1, 2]]):
        with pytest.raises(ValueError):
            sketch.update_array(invalid)


def test_round_trip_and_tree_merge_orders():
    rng = np.random.default_rng(123)
    values = rng.pareto(2, 100000)
    table = pa.table({"x": values})
    batches = table.to_batches(max_chunksize=3001)
    blocks = [_state(batch) for batch in batches]
    saved = [block.to_bytes() for block in blocks]
    sequential = StreamingQuantileAnalysis(iter(batches), backend="builtin")
    sequential.analyze()
    states = [sequential.state, merge_states(iter(blocks), fan_in=4)]
    for order in (reversed(blocks), rng.permutation(blocks)):
        merged = DatasetQuantileState(backend="builtin")
        for block in order:
            merged.merge(block)
        states.append(merged)
    assert merge_states([]).total_rows == 0
    assert merge_states(blocks[:1]).to_bytes() == saved[0]
    assert saved == [block.to_bytes() for block in blocks]
    for state in states:
        field = state.fields["x"]
        assert state.total_rows == field.sample_count == len(values)
        _check_estimates(field, values)
        assert FieldQuantileState.from_bytes(field.to_bytes()).to_summary_dict(RANKS) == field.to_summary_dict(RANKS)
        assert DatasetQuantileState.from_bytes(state.to_bytes()).summarize() == state.summarize()
        assert len(state.to_bytes()) == state.summarize()["serialized_bytes"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"k": 7},
        {"k": True},
        {"k": 8.0},
        {"chunk_size": 0},
        {"chunk_size": -1},
        {"chunk_size": True},
        {"backend": "other"},
        {"seed": -1},
        {"fields": "x"},
        {"fields": [None]},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        StreamingQuantileAnalysis([], **kwargs)


@pytest.mark.parametrize("q", [np.nan, -np.inf, 1.001, -0.1, "0.95", True])
def test_invalid_percentiles_even_on_empty_dataset(q):
    with pytest.raises(ValueError):
        StreamingQuantileAnalysis([]).analyze([q])
    with pytest.raises(ValueError):
        BuiltinKLLSketch().get_quantile(q)


@pytest.mark.parametrize("fan_in", [1, 0, 2.5, False])
def test_invalid_fan_in(fan_in):
    with pytest.raises(ValueError):
        merge_states([], fan_in=fan_in)


def test_schema_and_parameter_mismatches():
    state = _state(pa.table({"x": [1]}))
    field = state.fields["x"]
    with pytest.raises(ValueError):
        field.update_arrow_array(pa.array([[2]]))
    with pytest.raises(ValueError):
        field.sketch.merge(BuiltinKLLSketch(k=16))
    for other in [FieldQuantileState("y"), FieldQuantileState("x", "meta"), FieldQuantileState("x", k=16)]:
        with pytest.raises(ValueError):
            field.merge(other)
    different_backend = _state(pa.table({"x": [2]}))
    different_backend.backend = different_backend.fields["x"].backend = "datasketches"
    with pytest.raises(ValueError):
        field.merge(different_backend.fields["x"])
    for block in (different_backend, DatasetQuantileState(k=16), _state(pa.table({"x": [[2]]}))):
        with pytest.raises(ValueError):
            state.merge(block)
    assert field.finite_count == state.total_rows == 1


def _overwrite_header(data, **kwargs):
    offset = 12 + struct.unpack(">I", data[8:12])[0]
    header = json.loads(data[12:offset])
    header.update(kwargs)
    encoded = json.dumps(header).encode()
    return data[:8] + struct.pack(">I", len(encoded)) + encoded + data[offset:]


def test_corrupt_binary_contract():
    state = _state(pa.table({"x": [1.0, 2.0]}))
    field = state.fields["x"]
    assert state.to_bytes().startswith(b"DJKLLD01")
    assert field.to_bytes().startswith(b"DJKLLF01")
    for obj in (field.sketch, field, state):
        data = obj.to_bytes()
        for corrupt in [
            b"!" + data[1:],
            data[:9],
            data[:-1],
            data + b"x",
            data[:-8] + struct.pack("<d", np.inf),
            _overwrite_header(data, version=2),
            _overwrite_header(data, k=22.5),
        ]:
            with pytest.raises(ValueError):
                obj.from_bytes(corrupt)
    for obj, headers in [
        (field.sketch, [{"n": 3}, {"sizes": [2, 0]}, {"rng": {}}, {"min_value": np.nan}]),
        (field, [{"mean": np.nan}, {"m2": -2}, {"finite_count": 0}, {"null_count": True}, {"source_section": "bad"}]),
        (state, [{"total_rows": 1}, {"sizes": []}, {"sizes": [1]}, {"backend": "auto"}]),
    ]:
        for header in headers:
            with pytest.raises(ValueError):
                obj.from_bytes(_overwrite_header(obj.to_bytes(), **header))


def test_lazy_backend_without_datasketches(monkeypatch):
    monkeypatch.setitem(sys.modules, "datasketches", None)
    assert resolve_kll_backend("builtin") == resolve_kll_backend() == "builtin"
    assert StreamingQuantileAnalysis([]).backend == "builtin"
    with pytest.raises(ImportError, match="datasketches"):
        StreamingQuantileAnalysis([], backend="datasketches")


class _NativeSketch:
    """Small exact stand-in for the optional native interface."""

    def __init__(self, k):
        self.k = k
        self.values = []

    @property
    def n(self):
        return len(self.values)

    @property
    def num_retained(self):
        return self.n

    def update(self, array):
        self.values.extend(array.tolist())

    def merge(self, other):
        self.values.extend(other.values)

    def get_quantile(self, rank, inclusive):
        assert inclusive
        return sorted(self.values)[int(np.ceil(rank * self.n)) - 1]

    def __iter__(self):
        return ((v, 1) for v in self.values)

    def serialize(self):
        return json.dumps([self.k, self.values]).encode()

    @classmethod
    def deserialize(cls, data):
        k, values = json.loads(data)
        result = cls(k)
        result.values = values
        return result


@pytest.mark.parametrize("double", [True, False])
def test_datasketches_round_trip_and_merge(monkeypatch, double):
    module = SimpleNamespace(kll_floats_sketch=_NativeSketch)
    if double:
        module.kll_doubles_sketch = _NativeSketch
        module.kll_floats_sketch = None
    monkeypatch.setitem(sys.modules, "datasketches", module)
    assert resolve_kll_backend() == "datasketches"
    sketch = DataSketchesKLLSketch()
    assert sketch.get_quantile(0.5) is None
    sketch.update_array([1, 2, 3, 4])
    assert sketch.get_quantiles([0, 0.5, 1]) == {0: 1, 0.5: 2, 1: 4}
    assert DataSketchesKLLSketch.from_bytes(sketch.to_bytes()).retained_items == 4
    blocks = []
    for col in [[1, None], [3.0, np.nan], [2, 4]]:
        analysis = StreamingQuantileAnalysis(pa.table({"x": col}))
        assert analysis.analyze()["backend"] == "datasketches"
        blocks.append(analysis.state)
    state = merge_states(blocks, fan_in=2)
    _check_estimates(state.fields["x"], [1, 2, 3, 4])
    assert DatasetQuantileState.from_bytes(state.to_bytes()).summarize() == state.summarize()


@pytest.fixture
def analysis_config(tmp_path):
    cfg = build_base_parser().get_defaults()
    cfg.work_dir = str(tmp_path)
    cfg.export_path = str(tmp_path / "result.jsonl")
    cfg.np = 1
    cfg.event_logging.enabled = False
    cfg.use_cache = False
    cfg.process = [{"text_length_filter": {"num_proc": 1}}]
    return cfg


def test_analyzer_summary_no_pandas(analysis_config, monkeypatch, tmp_path):
    cfg = analysis_config
    cfg.summary_only = True
    cfg.streaming_quantile_backend = "builtin"
    cfg.streaming_quantile_chunk_size = 2
    cfg.streaming_quantile_fields = [f"stats.{StatsKeys.text_len}"]
    cfg.streaming_quantile_seed = 12
    ds = NestedDataset.from_dict({"text": ["abc", "a", "12345", "1234567"]})
    analyzer = Analyzer(cfg)

    def fail(*args, **kwargs):
        raise AssertionError("Full analysis or pandas DataFrame reached in summary-only mode")

    for name in ("OverallAnalysis", "ColumnWiseAnalysis", "CorrelationAnalysis"):
        monkeypatch.setattr(f"data_juicer.core.analyzer.{name}", fail)
    # Hugging Face also uses DataFrame as an isinstance target when writing Arrow arrays.
    monkeypatch.setattr(pd.DataFrame, "__init__", fail)
    result = analyzer.run(ds)
    assert len(result) == 4
    summary = analyzer.streaming_quantile_result
    assert summary is analyzer.overall_result
    assert summary["percentiles"] == list(DEFAULT_STREAMING_PERCENTILES)
    assert summary["chunk_size"] == 2 and summary["seed"] == 12
    metric = summary["fields"][StatsKeys.text_len]
    assert metric["mean"] == 4
    assert metric["quantiles"]["0.5"] == 3
    path = tmp_path / "analysis"
    assert not (path / "overall.csv").exists()
    assert json.loads((path / "streaming_quantiles_summary.json").read_text()) == summary
    with (path / "streaming_quantiles_summary.csv").open() as f:
        row = next(csv.DictReader(f))
    assert row["field_name"] == StatsKeys.text_len and float(row["p95"]) == 7
    analyzer.analysis_path = str(tmp_path / "skipped")
    cfg.percentiles = [0.75, 0.75]
    assert analyzer.run(ds, skip_return=True, skip_export=True) is None
    assert analyzer.overall_result["percentiles"] == [0.75]
    assert list(analyzer.overall_result["fields"][StatsKeys.text_len]["quantiles"]) == ["0.75"]
    assert not (tmp_path / "skipped").exists()
    for attr in (
        "streaming_quantile_k",
        "streaming_quantile_backend",
        "streaming_quantile_chunk_size",
        "streaming_quantile_fields",
        "streaming_quantile_seed",
    ):
        delattr(cfg, attr)
    assert analyzer.run(ds, skip_return=True, skip_export=True) is None
    assert analyzer.overall_result["k"] == 800
    assert analyzer.overall_result["chunk_size"] == 65536


def test_analyzer_default_exact_parity(analysis_config, tmp_path, monkeypatch):
    assert analysis_config.summary_only is False
    # Exercise the exact report writer without requiring optional plotting packages.
    columnwise, correlation = Mock(), Mock()
    monkeypatch.setattr("data_juicer.core.analyzer.ColumnWiseAnalysis", columnwise)
    monkeypatch.setattr("data_juicer.core.analyzer.CorrelationAnalysis", correlation)
    analyzer = Analyzer(analysis_config)
    ds = NestedDataset.from_dict({"text": ["a", "abc", "abcd", "abcde"], Fields.meta: [{}] * 4})
    processed = analyzer.run(ds)
    expected = OverallAnalysis(processed, tmp_path / "expected").analyze(num_proc=1)
    pd.testing.assert_frame_equal(analyzer.overall_result, expected)
    columnwise.return_value.analyze.assert_called_once_with(skip_export=False)
    correlation.return_value.analyze.assert_called_once_with(skip_export=False)
    assert analyzer.streaming_quantile_result is None
    for filename in ("overall.csv", "overall.md"):
        assert (tmp_path / "analysis" / filename).read_bytes() == (tmp_path / "expected" / filename).read_bytes()


def test_config_defaults_and_cli():
    parser = build_base_parser()
    defaults = parser.get_defaults()
    assert (defaults.streaming_quantile_k, defaults.streaming_quantile_chunk_size) == (800, 65536)
    assert defaults.streaming_quantile_backend == "auto"
    assert defaults.streaming_quantile_fields is None and defaults.streaming_quantile_seed == 42
    cfg = parser.parse_args(
        [
            "--auto",
            "--summary_only",
            "true",
            "--streaming_quantile_k",
            "16",
            "--streaming_quantile_fields",
            "[stats.x,meta.y]",
            "--streaming_quantile_seed",
            "null",
            "--streaming_quantile_backend",
            "builtin",
            "--streaming_quantile_chunk_size",
            "10",
        ]
    )
    assert cfg.summary_only and cfg.streaming_quantile_fields == ["stats.x", "meta.y"]
    assert cfg.streaming_quantile_seed is None and cfg.streaming_quantile_backend == "builtin"
    assert cfg.streaming_quantile_k == 16 and cfg.streaming_quantile_chunk_size == 10


@pytest.mark.parametrize("column,kind", [([1.5, None], "scalar"), ([[1.5], None], "list")])
@pytest.mark.parametrize("reverse", [True, False])
def test_unknown_and_missing_fields(column, kind, reverse):
    blocks = [pa.table({"x": pa.nulls(3), "left": [1, 2, 3]}), pa.table({"x": column, "right": [1, 2]})]
    if reverse:
        blocks.reverse()
    merged = merge_states(map(_state, blocks))
    stream = StreamingQuantileAnalysis(blocks, backend="builtin")
    stream.analyze()
    for state in [merged, stream.state]:
        assert all(f.sample_count == state.total_rows == 5 for f in state.fields.values())
        assert state.fields["left"].null_count == 2 and state.fields["right"].null_count == 3
        assert state.fields["x"].null_count == 4
        assert state.fields["x"].value_kind == kind
        assert state.fields["x"].mean == 1.5
        assert DatasetQuantileState.from_bytes(state.to_bytes()).summarize() == state.summarize()
