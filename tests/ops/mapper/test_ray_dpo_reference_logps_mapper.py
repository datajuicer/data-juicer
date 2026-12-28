"""Offline tests for length packing and the Ray DPO reference scorer."""

import json
import math
import os
import random
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock

import pyarrow as pa
import pytest
import torch
import yaml
from torch import nn

from data_juicer.config import init_configs
from data_juicer.core.preflight import process_issues
from data_juicer.ops import describe, load_ops
from data_juicer.ops.mapper import DpoReferenceLogpsMapper, RayDpoReferenceLogpsMapper
from data_juicer.ops.mapper._dpo_reference_logps_utils import (
    replay_dpo_loss_on_batch,
    verify_dpo_reference_provenance,
)
from data_juicer.ops.mapper.ray_dpo_reference_logps_mapper import (
    OP_NAME,
    plan_length_bucketed_microbatches,
)

VOCAB = 37
EXPECTED = dict(expected_model_name_or_path="tiny", expected_model_revision="seed-7")
OUTPUT_TYPES = [pa.float64(), pa.float64(), pa.int64(), pa.int64(), pa.float64(), pa.string()]


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(7)
            self.token = nn.Embedding(VOCAB, 16)
            self.position = nn.Embedding(256, 16)
            self.head = nn.Linear(16, VOCAB)

    def forward(self, input_ids, attention_mask, position_ids, use_cache=False):
        assert not use_cache
        return self.head(self.token(input_ids) + self.position(position_ids))


class TinyRayMapper(RayDpoReferenceLogpsMapper):
    def _get_frozen_model(self, rank=None):
        first = not hasattr(self, "model")
        if first:
            self.model = TinyLM().eval().requires_grad_(False)
        if self.work_dir:
            with (Path(self.work_dir) / f"{os.getpid()}.log").open("a") as log:
                print("load" if first else "reuse", file=log)
        return self.model, 0, VOCAB, "seed-7", "float32", "cpu"


def preference_table():
    rng = random.Random(91)
    rows = []
    for i in range(128):
        row = {"pair_id": i}
        lengths = [16 + i % 23, 192 + i % 65]
        if i % 2:
            lengths.reverse()
        for side, length in zip(("chosen", "rejected"), lengths):
            row[side + "_input_ids"] = [2, 3] + rng.choices(range(1, VOCAB), k=length - 2)
            row[side + "_completion_mask"] = [int(i % 7 == 0), 0] + [int(j % 3 == 0) for j in range(length - 2)]
        rows.append(row)
    rng.shuffle(rows)
    return pa.Table.from_pylist(rows)


def test_group_ascending_then_run_peak_first():
    plan = plan_length_bucketed_microbatches([600] * 4 + [3000], max_padded_tokens=6000, max_microbatch_size=8)
    assert plan.microbatches == ((4,), (0, 1, 2, 3))
    assert plan.padding_waste_tokens == 0
    assert plan.real_tokens == plan.bucketed_padded_tokens == 5400

    # For equal widths, execute full groups first and keep equal-sized groups stable.
    tied = plan_length_bucketed_microbatches([5, 6, 5, 6, 6, 6, 6], max_padded_tokens=12, max_microbatch_size=2)
    assert tied.microbatches == ((1, 3), (4, 5), (6,), (0, 2))


@pytest.mark.parametrize("bucket", [True, False])
@pytest.mark.parametrize("budget", [None, 512, 4096])
def test_pack_asymmetric_sequences(bucket, budget):
    rows = preference_table().to_pylist()
    lengths = [len(row[side + "_input_ids"]) for row in rows for side in ("chosen", "rejected")]
    plan = plan_length_bucketed_microbatches(
        lengths, max_padded_tokens=budget, max_microbatch_size=16, bucket_by_length=bucket
    )
    indices = [i for mb in plan.microbatches for i in mb]
    assert sorted(indices) == list(range(plan.total_sequences)) == list(range(256))
    padded = [len(mb) * max(lengths[i] for i in mb) for mb in plan.microbatches]
    assert all(1 <= len(mb) <= 16 for mb in plan.microbatches)
    assert budget is None or max(padded) <= budget
    assert sum(padded) == plan.bucketed_padded_tokens
    assert sum(lengths) == plan.real_tokens
    assert plan.unbucketed_padding_waste_tokens == plan.unbucketed_padded_tokens - sum(lengths)
    if not bucket:
        assert indices == list(range(256))
        assert plan.padded_token_reduction_ratio == 0
    elif budget != 512:
        assert plan.bucketed_padded_tokens < plan.unbucketed_padded_tokens
        assert plan.padded_token_reduction_ratio > 0.25
        assert plan.valid_token_ratio > plan.unbucketed_valid_token_ratio


def test_oversize_and_stats():
    op = TinyRayMapper(max_padded_tokens=40, micro_batch_size=2)
    table = preference_table().slice(0, 2)
    for _ in range(2):
        op(table)
    plan = op._last_bucket_plan
    assert plan.oversized_singletons == 2
    assert all(len(mb) == 1 for mb in plan.microbatches[:2])
    assert op._cumulative_padding_stats == dict(
        batches=2,
        sequences=8,
        real_tokens=2 * plan.real_tokens,
        bucketed_padded_tokens=2 * plan.bucketed_padded_tokens,
        unbucketed_padded_tokens=2 * plan.unbucketed_padded_tokens,
        oversized_singletons=4,
    )
    assert op.max_microbatch_size is None and op.effective_max_microbatch_size == 4
    seq = plan_length_bucketed_microbatches(
        [3, 9, 2, 4], max_padded_tokens=8, max_microbatch_size=3, bucket_by_length=False
    )
    assert seq.microbatches == ((0,), (1,), (2, 3))
    assert seq.bucketed_padded_tokens == 20


@pytest.mark.parametrize("value", [0, True, -1, 1.0, None])
def test_invalid_lengths_and_caps(value):
    with pytest.raises(ValueError):
        plan_length_bucketed_microbatches([value], max_padded_tokens=20, max_microbatch_size=1)
    with pytest.raises(ValueError):
        plan_length_bucketed_microbatches([], max_padded_tokens=None, max_microbatch_size=value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": True},
        {"batch_size": 0},
        {"bucket_by_length": 1},
        {"strict_token_budget": 0},
        {"max_padded_tokens": True},
        {"max_padded_tokens": 1},
        {"max_microbatch_size": False},
        {"max_microbatch_size": 0},
        {"strict_token_budget": True, "max_padded_tokens": None},
    ],
)
def test_invalid_controls(kwargs):
    with pytest.raises(ValueError):
        RayDpoReferenceLogpsMapper(**kwargs)


def test_defaults_and_empty():
    op = TinyRayMapper(accelerator="cpu")
    assert op.batch_size == TinyRayMapper(batch_size=None).batch_size == 256
    assert op.use_ray_actor() and TinyRayMapper(ray_execution_mode="actor").use_ray_actor()
    assert not TinyRayMapper(ray_execution_mode="task").use_ray_actor()
    assert TinyRayMapper(max_microbatch_size=3).effective_max_microbatch_size == 3
    assert op.process_batched({}) == {key: [] for key in op.output_keys}
    empty = preference_table().slice(0, 0)
    op.process_batched(empty.to_pydict())
    plan = op._last_bucket_plan
    assert plan.microbatches == () and plan.total_sequences == plan.real_tokens == 0
    assert plan.valid_token_ratio == plan.unbucketed_valid_token_ratio == 1
    assert plan.padded_token_reduction_ratio == 0
    result = op(empty)
    assert result.num_rows == 0 and result.select(op.output_keys).schema.types == OUTPUT_TYPES
    assert not hasattr(op, "model")


def test_validation_precedes_all_forwards():
    op = TinyRayMapper(max_padded_tokens=256, strict_token_budget=True, max_microbatch_size=1)
    model = op._get_frozen_model()[0]
    model.forward = Mock(side_effect=AssertionError("unexpected forward"))
    batch = preference_table().slice(0, 3).to_pydict()
    with pytest.raises(ValueError, match="chosen_input_ids"):
        op.process_batched({k: v for k, v in batch.items() if k != "chosen_input_ids"})
    with pytest.raises(ValueError, match="same number"):
        op.process_batched({**batch, "chosen_input_ids": []})
    batch["chosen_completion_mask"][-1][0] = batch["rejected_completion_mask"][-1][0] = 0
    ids = batch["chosen_input_ids"][-1]
    ids[0] = 4
    with pytest.raises(ValueError, match="Shared prompt"):
        op.process_batched(batch)
    ids[0] = VOCAB
    with pytest.raises(ValueError, match="vocabulary"):
        op.process_batched(batch)
    ids[0] = 2
    batch["chosen_completion_mask"][-1] = [1] + [0] * (len(ids) - 1)
    with pytest.raises(ValueError, match="after index 0"):
        op.process_batched(batch)
    op.max_padded_tokens = 128
    with pytest.raises(ValueError, match="exceeding max_padded_tokens=128"):
        op.process_batched(preference_table().slice(0, 3).to_pydict())
    model.forward.assert_not_called()
    assert op._last_bucket_plan is None


def test_custom_columns_and_sequential_parity():
    table = (
        preference_table()
        .slice(0, 9)
        .rename_columns(["pair_id", "preferred", "chosen_completion_mask", "other", "rejected_completion_mask"])
    )
    kwargs = dict(
        chosen_input_ids_key="preferred",
        rejected_input_ids_key="other",
        ref_chosen_logps_key="preferred_score",
        ref_logps_provenance_key="digest",
        tokenization_settings={"add_eos": True},
    )
    sequential = TinyRayMapper(**kwargs, bucket_by_length=False, max_padded_tokens=None)
    reference = DpoReferenceLogpsMapper(**kwargs)
    reference._get_frozen_model = sequential._get_frozen_model
    assert sequential(table).equals(reference(table))
    assert sequential._last_bucket_plan.microbatches == (tuple(range(16)), (16, 17))


@pytest.fixture(scope="module")
def local_ray():
    ray = pytest.importorskip("ray")
    from ray.data import DataContext

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    owned = not ray.is_initialized()
    if owned:
        ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False)
    context = DataContext.get_current()
    options = context.execution_options
    original_wait = context.wait_for_min_actors_s
    original = options.preserve_order
    try:
        # Prevent the first actor from consuming all tiny blocks as the others start up.
        context.wait_for_min_actors_s = 120
        options.preserve_order = True
        yield ray
    finally:
        context.wait_for_min_actors_s = original_wait
        options.preserve_order = original
        if owned:
            ray.shutdown()
        torch.set_num_threads(threads)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("actors, ordered", [(1, True), (2, True), (4, True), (2, False)])
def test_ray_actor_parity_and_replay(local_ray, side, actors, ordered, tmp_path, monkeypatch):
    from ray.data import DataContext

    from data_juicer.core.data.ray_dataset import RayDataset

    monkeypatch.setattr(DataContext.get_current().execution_options, "preserve_order", ordered)
    table = preference_table()
    kwargs = dict(hf_model="tiny", accelerator="cpu", padding_side=side)
    op = TinyRayMapper(**kwargs, work_dir=str(tmp_path), num_proc=actors, batch_size=8, max_padded_tokens=1024)
    reference = DpoReferenceLogpsMapper(**kwargs)
    reference._get_frozen_model = TinyRayMapper(**kwargs)._get_frozen_model
    expected = reference(table)
    blocks = [table.slice(i, 8) for i in range(0, len(table), 8)]
    dataset = RayDataset(local_ray.data.from_arrow(blocks)).process([op])
    result = pa.concat_tables(list(dataset.data.iter_batches(batch_format="pyarrow")))
    assert result.select(op.output_keys).schema.types == OUTPUT_TYPES
    if not ordered:
        result = result.sort_by("pair_id")
        expected = expected.sort_by("pair_id")
    assert result["pair_id"].equals(expected["pair_id"])
    assert result.select(op.output_keys[2:]).equals(expected.select(op.output_keys[2:]))
    for key in op.output_keys[:2]:
        assert max(abs(a - b) for a, b in zip(result[key].to_pylist(), expected[key].to_pylist())) <= 1e-4
    calls = [path.read_text().splitlines() for path in tmp_path.glob("*.log")]
    assert len(calls) == actors
    assert sum(map(len, calls)) == 16
    assert all(events == ["load"] + ["reuse"] * (len(events) - 1) for events in calls)
    assert any("reuse" in events for events in calls)
    rows = result.slice(0, 4).to_pylist()
    loss, _ = replay_dpo_loss_on_batch(TinyLM(), rows, **EXPECTED, padding_side=side)
    assert loss.item() == pytest.approx(math.log(2), abs=1e-5)
    rows[-1]["chosen_input_ids"][-1] += 1
    with pytest.raises(ValueError, match="Stale"):
        verify_dpo_reference_provenance(rows[-1], **EXPECTED, expected_padding_side=side)


@pytest.mark.parametrize("executor", ["ray", "ray_partitioned"])
def test_recipe_and_discovery(executor, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pairs.jsonl").write_text(json.dumps(preference_table().to_pylist()[0]) + "\n")
    recipe = tmp_path / "recipe.yaml"
    params = dict(hf_model="tiny", max_microbatch_size=5, num_gpus=1)
    if executor == "ray":
        params["batch_size"] = 42
    steps = [{OP_NAME: params}]
    recipe.write_text(yaml.safe_dump(dict(dataset_path="./pairs.jsonl", executor_type=executor, np=1, process=steps)))
    cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
    (op,) = load_ops(cfg.process)
    assert isinstance(op, RayDpoReferenceLogpsMapper)
    assert op.batch_size == params.get("batch_size", 256)
    assert op.effective_max_microbatch_size == 5
    assert op._supported_exec_modes == ("ray", "ray_partitioned")
    assert describe(OP_NAME)["capabilities"]["executors"] == list(op._supported_exec_modes)
    assert any(issue.code == "unsupported_executor" for issue in process_issues(steps, executor_type="default"))
    assert not any(issue.code == "unsupported_executor" for issue in process_issues(steps, executor_type=executor))


def test_lazy_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import data_juicer.ops.mapper.ray_dpo_reference_logps_mapper; "
            "assert not {'torch', 'transformers', 'ray'}.intersection(sys.modules)",
        ],
        check=True,
    )
