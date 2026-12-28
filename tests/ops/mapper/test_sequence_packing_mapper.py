import random
from copy import deepcopy
from itertools import accumulate

import numpy as np
import pytest
from datasets import Features, List, Value

from data_juicer.config import init_configs
from data_juicer.core.data import NestedDataset
from data_juicer.ops import load_ops
from data_juicer.ops.mapper import SequencePackingMapper
from data_juicer.ops.mapper.sequence_packing_mapper import (
    _AVLBinIndex,
    _MaxSegTreeBinIndex,
    pack_token_sequences,
    unpack_packed_sequence,
)
from data_juicer.utils.constant import Fields


def _features(source_type="int64", labels=False):
    features = Features(
        {
            "input_ids": List(Value("int64")),
            "position_ids": List(Value("int64")),
            "cu_seqlens": List(Value("int64")),
            "segment_lengths": List(Value("int64")),
            "num_segments": Value("int64"),
            "source_ids": List(Value(source_type)),
        }
    )
    if labels:
        features["labels"] = List(Value("int64"))
    return features


def _packs(columns):
    return [dict(zip(columns, row)) for row in zip(*columns.values())]


def _naive_pack(rows, capacity, strategy):
    # Deliberately scan all existing bins, independently of the production indexes.
    bins, remaining = [], []
    for i in sorted(range(len(rows)), key=lambda i: (-len(rows[i]), i)):
        fits = [j for j, rem in enumerate(remaining) if rem >= len(rows[i])]
        if not fits:
            j = len(bins)
            bins.append([])
            remaining.append(capacity)
        elif strategy == "bfd":
            j = min(fits, key=lambda j: (remaining[j], j))
        else:
            j = fits[0]
        bins[j].append(i)
        remaining[j] -= len(rows[i])

    expected = {key: [] for key in _features(labels=True)}
    for indices in bins:
        lengths = [len(rows[i]) for i in indices]
        expected["input_ids"].append([t for i in indices for t in rows[i]])
        expected["position_ids"].append([p for length in lengths for p in range(length)])
        expected["cu_seqlens"].append(list(accumulate(lengths, initial=0)))
        expected["segment_lengths"].append(lengths)
        expected["num_segments"].append(len(indices))
        expected["source_ids"].append(indices)
        expected["labels"].append([t for i in indices for t in [-100, *rows[i][1:]]])
    return expected


@pytest.mark.parametrize("strategy", ["bfd", "ffd"])
@pytest.mark.parametrize("seed", [0, 13, 42, 417])
def test_decreasing_strategies_match_quadratic_oracle(seed, strategy):
    rng = random.Random(seed)
    for capacity in [1, 2, 7, 16, 37, 128]:
        lengths = [capacity, 1, capacity, 1] + [rng.randint(1, capacity) for _ in range(253)]
        rows = [[i] * length for i, length in enumerate(lengths)]
        actual = pack_token_sequences(rows, labels_list=rows, max_seq_len=capacity, pack_strategy=strategy)
        assert actual == _naive_pack(rows, capacity, strategy)


def test_indexes_handle_arbitrary_insertions_deletions_and_ties():
    rng = random.Random(23)
    tree = _AVLBinIndex()
    first_fit = _MaxSegTreeBinIndex(101)
    available = {}

    def check_balance(node):
        if node is None:
            return 0
        left, right = check_balance(node.left), check_balance(node.right)
        assert abs(left - right) <= 1
        assert node.height == max(left, right) + 1
        return node.height

    for step in range(1000):
        i = step if step < 101 else rng.randrange(101)
        if i in available:
            tree.remove(available.pop(i), i)
        remaining = rng.randint(1, 25)
        tree.insert(remaining, i)
        first_fit.set_capacity(i, remaining)
        available[i] = remaining
        length = rng.randint(1, 30)
        fits = [(rem, j) for j, rem in available.items() if rem >= length]
        best = min(fits, default=None)
        assert first_fit.find_first_fit(length) == min((j for _, j in fits), default=None)
        assert tree.pop_best_fit(length) == best
        if best:
            del available[best[1]]
            first_fit.set_capacity(best[1], 0)
        check_balance(tree.root)


@pytest.mark.parametrize("strategy", ["bfd", "ffd"])
def test_ties_use_original_ordinal_then_earliest_bin(strategy):
    rows = [[0] * 4, [1] * 6, [2] * 6, [3] * 4]
    result = pack_token_sequences(rows, source_ids_list=["z", "b", "a", "c"], max_seq_len=10, pack_strategy=strategy)
    assert result["source_ids"] == [["b", "z"], ["a", "c"]]


@pytest.mark.parametrize("capacity", [2048, 4096, 8192])
@pytest.mark.parametrize("strategy", ["bfd", "ffd", "next_fit"])
@pytest.mark.parametrize("source_type", [None, "string", "int32"])
def test_dataset_round_trip_across_windows(capacity, strategy, source_type):
    rng = random.Random(123)
    lengths = [capacity, 1] + [rng.randint(1, capacity) for _ in range(15)]
    rows = [list(range(i, i + length)) for i, length in enumerate(lengths)]
    data = {
        "tokens": rows,
        "text": ["unused"] * len(rows),
        "meta": [{"a": 0}] * len(rows),
        Fields.stats: [1] * len(rows),
    }
    sources = list(range(len(rows)))
    if source_type:
        sources = [f"doc-{i}" if source_type == "string" else 100 + i for i in sources]
        data["id"] = sources
    dataset = NestedDataset.from_dict(data)
    if source_type:
        dataset = dataset.cast_column("id", Value(source_type))
    op = SequencePackingMapper(
        input_ids_key="tokens",
        source_id_key="id" if source_type else None,
        labels_key="tokens",
        max_seq_len=capacity,
        window_size=5,
        pack_strategy=strategy,
        num_proc=1,
    )
    result = op.run(dataset)
    assert isinstance(result, NestedDataset)
    assert result.features == _features(source_type or "int64", labels=True)
    recovered = {}
    for pack in result:
        assert len(pack["input_ids"]) <= capacity
        assert len({sources.index(sid) // 5 for sid in pack["source_ids"]}) == 1
        for doc in unpack_packed_sequence(pack):
            sid = doc["source_id"]
            assert sid not in recovered
            recovered[sid] = doc["input_ids"]
            assert doc["position_ids"] == list(range(len(recovered[sid])))
            assert doc["labels"] == [-100] + recovered[sid][1:]
    assert sum(map(len, recovered.values())) == sum(lengths)
    assert recovered == dict(zip(sources, rows))
    if strategy == "next_fit":
        assert list(recovered) == sources


def test_global_indices_across_processes_and_windows():
    rows = [[i] * (1 + i % 5) for i in range(23)]
    dataset = NestedDataset.from_dict({"input_ids": rows})
    op = SequencePackingMapper(window_size=4, num_proc=2, auto_op_parallelism=False, max_seq_len=7)
    result = op.run(dataset)
    segments = [doc for pack in result for doc in unpack_packed_sequence(pack)]
    assert sorted((doc["source_id"], doc["input_ids"]) for doc in segments) == list(enumerate(rows))


@pytest.mark.parametrize("options", [{"window_size": 2, "batch_size": 8}, {"batch_size": 2}])
def test_direct_call_respects_window_and_indices(options):
    op = SequencePackingMapper(**options)
    samples = {"input_ids": [[i] for i in range(5)], "text": ["unused"] * 5}
    assert op.process_batched(samples)["source_ids"] == [[0, 1], [2, 3], [4]]
    result = op.process_batched(samples, indices=[20, 21, 22, 23, 24])
    assert result["source_ids"] == [[20, 21], [22, 23], [24]]
    assert set(result) == set(_features())


def test_pretraining_mode_does_not_mutate_inputs():
    rows = [[np.int32(1), 2], [3, 4]]
    original = deepcopy(rows)
    op = SequencePackingMapper(labels_key="input_ids", ignore_index=-1)
    packed = op.process_batched({"input_ids": rows})
    assert packed["input_ids"] == [[1, 2, 3, 4]]
    assert packed["labels"] == [[-1, 2, -1, 4]]
    assert all(type(t) is int for key in ("input_ids", "labels") for t in packed[key][0])
    assert rows == original


def test_numpy_integer_rows_and_dense_batches_produce_python_lists():
    rows = [np.array([1, 2], dtype=np.uint16), np.array([3], dtype=np.int32)]
    assert pack_token_sequences(rows) == pack_token_sequences([[1, 2], [3]])
    batch = np.array([[1, 2], [3, 4]], dtype=np.int32)
    sources = np.array([5, 6], dtype=np.int64)
    packed = pack_token_sequences(batch, batch, sources)
    assert packed == pack_token_sequences([[1, 2], [3, 4]], [[1, 2], [3, 4]], [5, 6])
    for key in ("input_ids", "labels", "source_ids"):
        assert type(packed[key][0]) is list
        assert all(type(token) is int for token in packed[key][0])
    assert batch.tolist() == [[1, 2], [3, 4]]


@pytest.mark.parametrize("rows", [[[1, 2], [3]], [[1, 2], [3, 4]]])
def test_numpy_formatted_dataset_round_trip(rows):
    dataset = NestedDataset.from_dict({"input_ids": rows, "doc": [5, 6]})
    dataset.set_format("numpy")
    op = SequencePackingMapper(labels_key="input_ids", source_id_key="doc", num_proc=1)
    packed = op.run(dataset)
    assert len(packed) == 1
    assert unpack_packed_sequence(packed[0]) == [
        {"source_id": sid, "input_ids": row, "position_ids": list(range(len(row))), "labels": [-100, *row[1:]]}
        for sid, row in zip([5, 6], rows)
    ]


def test_numpy_scalar_is_not_an_outer_batch():
    with pytest.raises(ValueError, match="input_ids_list"):
        pack_token_sequences(np.array(1))
    with pytest.raises(ValueError, match="labels_list"):
        pack_token_sequences([[1]], labels_list=np.array(1))
    with pytest.raises(ValueError, match="source_ids_list"):
        pack_token_sequences([[1]], source_ids_list=np.array(1))


@pytest.mark.parametrize(
    "row", [np.array(1), np.array([[1]]), np.array([True]), np.array([1.0]), np.array([1], dtype=object)]
)
def test_numpy_rows_require_one_dimensional_integer_dtype(row):
    with pytest.raises(ValueError, match="input_ids"):
        pack_token_sequences([row])
    with pytest.raises(ValueError, match="labels"):
        pack_token_sequences([[1]], [row])


@pytest.mark.parametrize("ignore", [-100, -1])
@pytest.mark.parametrize("mask", [True, False])
def test_preserve_prompt_mask_and_optional_first_label(ignore, mask):
    rows = [[7, 8, 9], [1, 2]]
    labels = [[7, ignore, 9], [1, 2]]
    original = deepcopy(labels)
    packed = pack_token_sequences(rows, labels, ignore_index=ignore, mask_segment_first_label=mask)
    assert labels == original
    assert packed["labels"] == [[ignore if mask else 7, ignore, 9, ignore if mask else 1, 2]]
    assert packed["input_ids"] == [[7, 8, 9, 1, 2]]


@pytest.fixture
def tiny_lm():
    torch = pytest.importorskip("torch")

    class TinyCausalLM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.token = torch.nn.Embedding(32, 8)
            self.position = torch.nn.Embedding(16, 8)
            self.qkv = torch.nn.Linear(8, 24)
            self.head = torch.nn.Linear(8, 32)

        def forward(self, ids, positions, offsets=None):
            embeddings = self.token(torch.tensor(ids))
            x = embeddings + self.position(torch.tensor(positions))
            q, k, v = self.qkv(x).chunk(3, dim=-1)
            scores = q @ k.T / (q.shape[-1] ** 0.5)
            allowed = torch.ones_like(scores, dtype=torch.bool).tril()
            if offsets is not None:
                # Each interior cumulative offset is the first token of the next document.
                segments = torch.bucketize(torch.arange(len(ids)), torch.tensor(offsets[1:-1]), right=True)
                allowed &= segments[:, None] == segments[None, :]
            attention = scores.masked_fill(~allowed, -torch.inf).softmax(dim=-1)
            return self.head(attention @ v), embeddings

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        return TinyCausalLM().double().eval()


def _shifted_loss(logits, labels):
    import torch

    return torch.nn.functional.cross_entropy(logits[:-1], torch.tensor(labels[1:]), reduction="none", ignore_index=-100)


def test_packed_logits_and_token_weighted_loss_equal_independent_forwards(tiny_lm):
    import torch

    rows = [[3, 2, 1, 9], [4, 5, 6], [12, 13]]
    labels = [[3, -100, 1, 9], [4, 5, 6], [12, 13]]
    (pack,) = _packs(pack_token_sequences(rows, labels))
    logits, _ = tiny_lm(pack["input_ids"], pack["position_ids"], pack["cu_seqlens"])
    losses = _shifted_loss(logits, pack["labels"])
    expected_sum = 0
    expected_count = 0
    for i, (ids, targets) in enumerate(zip(rows, labels)):
        single, _ = tiny_lm(ids, list(range(len(ids))))
        start, end = pack["cu_seqlens"][i : i + 2]
        torch.testing.assert_close(logits[start:end], single, atol=1e-6, rtol=0)
        individual = _shifted_loss(single, targets)
        torch.testing.assert_close(losses[start : end - 1], individual, atol=1e-6, rtol=0)
        expected_sum += individual.sum()
        expected_count += sum(t != -100 for t in targets[1:])
    count = sum(t != -100 for t in pack["labels"][1:])
    assert count == expected_count
    torch.testing.assert_close(losses.sum(), expected_sum, atol=1e-6, rtol=0)
    torch.testing.assert_close(losses.sum() / count, expected_sum / expected_count, atol=1e-6, rtol=0)


def test_position_reset_alone_and_unmasked_shift_both_leak(tiny_lm):
    import torch

    rows = [[3, 2, 1, 9], [4, 5, 6]]
    (pack,) = _packs(pack_token_sequences(rows, rows, mask_segment_first_label=False))
    ids, positions, offsets = pack["input_ids"], pack["position_ids"], pack["cu_seqlens"]
    start = offsets[1]
    altered = ids.copy()
    altered[start - 1] += 1
    assert positions[start] == 0
    plain, _ = tiny_lm(ids, positions)
    changed, _ = tiny_lm(altered, positions)
    assert not torch.equal(plain[start:], changed[start:])

    blocked, _ = tiny_lm(ids, positions, offsets)
    changed, _ = tiny_lm(altered, positions, offsets)
    assert torch.equal(blocked[start:], changed[start:])
    # Blocked attention still lets the last logit of document 1 predict the first label of document 2.
    assert _shifted_loss(blocked, pack["labels"])[start - 1] != _shifted_loss(changed, pack["labels"])[start - 1]


def test_every_perturbation_and_gradient_is_isolated(tiny_lm):
    import torch

    rows = [[3, 2, 1, 9], [4, 5, 6]]
    (pack,) = _packs(pack_token_sequences(rows, rows))
    ids, positions, offsets = pack["input_ids"], pack["position_ids"], pack["cu_seqlens"]
    start = offsets[1]
    shift_labels = pack["labels"][1:]
    assert shift_labels[start - 1] == -100
    logits, embeddings = tiny_lm(ids, positions, offsets)
    losses = _shifted_loss(logits, pack["labels"])[start - 1 :]
    assert losses[0].item() == 0.0
    (gradient,) = torch.autograd.grad(losses.sum(), embeddings)
    assert gradient[:start].abs().max().item() == 0.0
    assert gradient[start:].abs().max().item() > 0.0
    for i in range(start):
        altered = ids.copy()
        altered[i] += 1
        changed, _ = tiny_lm(altered, positions, offsets)
        changed_losses = _shifted_loss(changed, pack["labels"])[start - 1 :]
        assert (logits[start:] - changed[start:]).abs().max().item() == 0.0
        assert (losses - changed_losses).abs().max().item() == 0.0


@pytest.mark.parametrize("strategy", ["bfd", "ffd", "next_fit"])
def test_empty_kernel_and_all_dropped_rows(strategy):
    empty = {name: [] for name in _features()}
    assert pack_token_sequences([], pack_strategy=strategy) == empty
    assert pack_token_sequences([[1, 2]], max_seq_len=1, pack_strategy=strategy, oversize_policy="drop") == empty


@pytest.mark.parametrize("labels_key", [None, "input_ids"])
@pytest.mark.parametrize("rows", [[], [[1, 2, 3], [4, 5, 6]]])
def test_empty_and_all_dropped_have_terminal_schema(rows, labels_key):
    op = SequencePackingMapper(max_seq_len=2, labels_key=labels_key, oversize_policy="drop", num_proc=1)
    samples = {"input_ids": rows, "text": ["x"] * len(rows)}
    features = _features(labels=labels_key is not None)
    assert op.process_batched(samples) == {key: [] for key in features}
    result = op.run(NestedDataset.from_dict(samples))
    assert isinstance(result, NestedDataset)
    assert len(result) == 0
    assert result.features == features


@pytest.mark.parametrize("row", [[42], [1, 2, 3, 4]])
def test_single_row_and_full_pack(row):
    (pack,) = _packs(pack_token_sequences([row], [row], max_seq_len=4))
    assert pack["cu_seqlens"] == [0, len(row)]
    assert unpack_packed_sequence(pack) == [
        {"source_id": 0, "input_ids": row, "position_ids": list(range(len(row))), "labels": [-100, *row[1:]]}
    ]


def test_oversize_policies_apply_to_ids_and_labels():
    rows, labels = [[1, 2, 3], [6]], [[7, 8, 9], [10]]
    with pytest.raises(ValueError, match="source_id='big'.*length 3.*max_seq_len=2"):
        pack_token_sequences(rows, labels, ["big", "small"], max_seq_len=2)
    dropped = pack_token_sequences(rows, labels, max_seq_len=2, oversize_policy="drop")
    assert dropped["source_ids"] == [[1]]
    assert dropped["input_ids"] == [[6]]
    truncated = pack_token_sequences(rows, labels, max_seq_len=2, oversize_policy="truncate")
    assert truncated["input_ids"] == [[1, 2], [6]]
    assert truncated["labels"] == [[-100, 8], [-100]]
    assert truncated["cu_seqlens"] == [[0, 2], [0, 1]]
    with pytest.raises(ValueError, match="labels"):
        pack_token_sequences(rows, [[7], [10]], max_seq_len=2, oversize_policy="drop")


@pytest.mark.parametrize(
    "bad", [None, [], 1, "1", b"1", bytearray(b"1"), [True], [1.0], [None], ["1"], [{}], {1}, {0: 1}]
)
def test_invalid_token_and_label_sequences(bad):
    with pytest.raises(ValueError, match="input_ids"):
        pack_token_sequences([bad])
    with pytest.raises(ValueError, match="labels"):
        pack_token_sequences([[1]], [bad])


@pytest.mark.parametrize(
    "kwargs",
    [
        {"labels_list": [[1, 2]]},
        {"labels_list": []},
        {"source_ids_list": []},
        {"source_ids_list": [None]},
    ],
)
def test_invalid_alignment_or_missing_source(kwargs):
    with pytest.raises(ValueError):
        pack_token_sequences([[1]], **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"input_ids_key": None},
        {"input_ids_key": ""},
        {"input_ids_key": 1},
        {"labels_key": ""},
        {"labels_key": 2},
        {"source_id_key": ""},
        {"source_id_key": True},
        {"max_seq_len": 0},
        {"max_seq_len": -1},
        {"max_seq_len": True},
        {"max_seq_len": 3.0},
        {"window_size": 0},
        {"window_size": False},
        {"window_size": 1.5},
        {"batch_size": 0},
        {"batch_size": True},
        {"pack_strategy": "first_fit"},
        {"ignore_index": False},
        {"ignore_index": -1.5},
        {"mask_segment_first_label": 1},
        {"oversize_policy": "skip"},
    ],
)
def test_invalid_constructor_arguments(kwargs):
    with pytest.raises(ValueError):
        SequencePackingMapper(**kwargs)


@pytest.mark.parametrize(
    "changes",
    [
        {"cu_seqlens": [1, 2, 3]},
        {"cu_seqlens": [0, 0, 3], "segment_lengths": [0, 3], "position_ids": [0, 1, 2]},
        {"cu_seqlens": [0, 4, 3], "segment_lengths": [4, -1]},
        {"cu_seqlens": [0, 2, 4]},
        {"cu_seqlens": [0, 3]},
        {"cu_seqlens": [0, 2.0, 3]},
        {"segment_lengths": [2]},
        {"segment_lengths": [1, 2]},
        {"num_segments": 1},
        {"source_ids": ["a"]},
        {"labels": [1, 2]},
        {"position_ids": [0]},
        {"position_ids": [0, 1, 2]},
        {"position_ids": [0, 0, 0]},
    ],
)
def test_unpack_rejects_corrupted_packs(changes):
    (pack,) = _packs(pack_token_sequences([[1, 2], [3]]))
    with pytest.raises(ValueError):
        unpack_packed_sequence({**pack, **changes})


def test_unpack_numpy_columns_and_integral_count():
    rows = [[1, 2], [3]]
    (pack,) = _packs(pack_token_sequences(rows, rows))
    arrays = {key: np.asarray(value) for key, value in pack.items()}
    arrays["num_segments"] = np.int64(2)
    docs = unpack_packed_sequence(arrays)
    assert docs == unpack_packed_sequence(pack)
    for doc in docs:
        assert type(doc["source_id"]) is int
        for key in ("input_ids", "position_ids", "labels"):
            assert type(doc[key]) is list
            assert all(type(token) is int for token in doc[key])


@pytest.mark.parametrize("key", ["tokens", "targets", "id"])
def test_missing_columns_fail_before_mapping(key):
    op = SequencePackingMapper(input_ids_key="tokens", labels_key="targets", source_id_key="id")
    samples = {"tokens": [[1]], "targets": [[1]], "id": ["s"]}
    del samples[key]
    with pytest.raises(ValueError, match=key):
        op.process_batched(samples)
    with pytest.raises(ValueError, match=key):
        op.run(NestedDataset.from_dict(samples))


@pytest.mark.parametrize("dtype", ["uint32", "int64", "string", "large_string"])
def test_source_id_value_types_are_preserved(dtype):
    op = SequencePackingMapper(source_id_key="id")
    assert op._get_output_features({"id": Value(dtype)}) == _features(dtype)


@pytest.mark.parametrize("source", [[[1]], [{"id": 1}], [1.0], [True]])
def test_unsupported_source_features(source):
    op = SequencePackingMapper(source_id_key="id")
    with pytest.raises(ValueError, match="scalar"):
        op.run(NestedDataset.from_dict({"input_ids": [[1]], "id": source}))


def test_skip_op_error_drops_only_the_invalid_window():
    dataset = NestedDataset.from_dict({"tokens": [[1], [], [2, 3], [4]], "text": ["t"] * 4})
    op = SequencePackingMapper(input_ids_key="tokens", num_proc=1, skip_op_error=True, window_size=2)
    result = op.run(dataset)
    assert result.features == _features()
    assert result["input_ids"] == [[2, 3, 4]]
    assert result["source_ids"] == [[2, 3]]


def test_separate_labels_follow_sorted_documents_and_preserve_prompts():
    dataset = NestedDataset.from_dict(
        {
            "input_ids": [[1, 2], [3, 4, 5]],
            "targets": [[6, 7], [8, -100, 10]],
            "doc": ["short", "long"],
            "text": ["unused", "unused"],
        }
    )
    op = SequencePackingMapper(labels_key="targets", source_id_key="doc", num_proc=1)
    result = op.run(dataset)
    assert result.features == _features("string", labels=True)
    assert result["source_ids"] == [["long", "short"]]
    assert result["input_ids"] == [[3, 4, 5, 1, 2]]
    assert result["labels"] == [[-100, -100, 10, -100, 7]]
    assert dataset["targets"] == [[6, 7], [8, -100, 10]]


def test_direct_call_rejects_misaligned_columns_even_beyond_first_window():
    op = SequencePackingMapper(window_size=1, labels_key="targets")
    with pytest.raises(ValueError, match="targets"):
        op.process_batched({"input_ids": [[1]], "targets": [[1], [2]]})
    with pytest.raises(ValueError, match="indices"):
        op.process_batched({"input_ids": [[1]], "targets": [[1]]}, indices=[0, 1])


def test_ray_rejected_before_scheduling():
    pytest.importorskip("ray")
    from data_juicer.core.data.ray_dataset import RayDataset

    op = SequencePackingMapper()
    assert op._supported_exec_modes == ("default",)
    with pytest.raises(NotImplementedError, match="Ray mode"):
        RayDataset(None)._run_single_op(op, cached_columns={"input_ids"})


def test_yaml_recipe_processes_dataset(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "tokens.jsonl").write_text('{"tokens":[2,3]}\n{"tokens":[1]}\n')
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(
        "dataset_path: ./tokens.jsonl\n"
        "np: 1\n"
        "process:\n"
        "  - sequence_packing_mapper:\n"
        "      input_ids_key: tokens\n"
        "      labels_key: tokens\n"
        "      max_seq_len: 4\n"
        "      window_size: 2\n"
        "      pack_strategy: next_fit\n"
    )
    cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
    ops = load_ops(cfg.process)
    assert isinstance(ops[0], SequencePackingMapper)
    dataset = NestedDataset.from_dict({"tokens": [[2, 3], [1]]})
    result = dataset.process(ops, open_monitor=False)
    assert result.features == _features(labels=True)
    assert result["input_ids"] == [[2, 3, 1]]
    assert result["labels"] == [[-100, 3, -100]]
    assert result["source_ids"] == [[0, 1]]
