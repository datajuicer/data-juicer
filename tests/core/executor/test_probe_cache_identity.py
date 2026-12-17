import json

import pytest

from data_juicer.core.executor.gpu_memory_probe import GPUMemoryProbe
from data_juicer.core.executor.probe_fingerprint import input_fingerprint
from tests.core.executor.test_gpu_memory_probe import FakeDataset, FakeOp, metrics


@pytest.fixture
def local_ray():
    import ray

    if ray.is_initialized():
        pytest.skip("requires its own Ray cluster")
    ray.init(num_cpus=2, include_dashboard=False)
    try:
        yield ray
    finally:
        ray.shutdown()


def recipe(upstream="a", work_dir="work-a", model=None):
    cpu, gpu = FakeOp("cpu"), FakeOp("gpu", accelerator="cuda", batch_size=2)
    cpu._op_cfg["cpu"]["mode"] = upstream
    for op in (cpu, gpu):
        op._op_cfg[op._name]["work_dir"] = work_dir
        op._init_kwargs["work_dir"] = work_dir
    if model is not None:
        gpu._op_cfg["gpu"]["model_path"] = str(model)
    return [cpu, gpu]


def run(directory, rows, ops, strict=True):
    calls = []

    def runner(op, sample, measure):
        calls.append((op._name, measure))
        return {"rows": sample, "metrics": metrics()}

    probe = GPUMemoryProbe(
        str(directory),
        strict_cache=strict,
        stage_runner=runner,
        hardware_reader=lambda: {"gpu_name": "Fake GPU", "total_mb": 1000},
    )
    probe.resolve(FakeDataset(rows), ops)
    return calls


@pytest.mark.parametrize("change", ["input_tail", "upstream", "model", "sample_asset"])
def test_changed_dependencies_invalidate_plan(tmp_path, change):
    model = tmp_path / "weights.bin"
    model.write_bytes(b"weights-one")
    image = tmp_path / "image.bin"
    image.write_bytes(b"image-one")
    rows = [{"id": i, "image": str(image)} for i in range(4)]
    cache = tmp_path / "cache"
    assert run(cache, rows, recipe(model=model))
    upstream = "a"
    if change == "input_tail":
        rows[-1]["id"] = 999  # Outside the two-row probe sample.
    elif change == "upstream":
        upstream = "b"
    elif change == "model":
        model.write_bytes(b"weights-two")
    else:
        image.write_bytes(b"image-two")
    assert run(cache, rows, recipe(upstream=upstream, model=model))


def test_work_directory_is_not_a_semantic_dependency(tmp_path):
    rows = [{"id": 1}, {"id": 2}]
    assert run(tmp_path, rows, recipe(work_dir="work-a"))
    assert run(tmp_path, rows, recipe(work_dir="work-b")) == []


@pytest.mark.parametrize("damage", ["nan_memory", "broken_profile", "old_version", "garbage_entry"])
def test_bad_cache_is_reprobed_instead_of_applied(tmp_path, damage):
    rows = [{"id": 1}, {"id": 2}]
    run(tmp_path, rows, recipe())
    path = tmp_path / "gpu_probe_results.json"
    report = json.loads(path.read_text())
    if damage == "nan_memory":
        report["operators"][0]["memory"] = float("nan")
    elif damage == "broken_profile":
        report["operators"][0]["profile"] = "broken"
    elif damage == "garbage_entry":
        report["operators"] = [None, "broken"]
    else:
        report["version"] = 7
    path.write_text(json.dumps(report))
    assert run(tmp_path, rows, recipe())


def test_full_array_contents_are_not_truncated_by_repr():
    import numpy as np

    array = np.zeros(2000)
    before = input_fingerprint(FakeDataset([{"array": array}]))
    array[1000] = 1
    assert input_fingerprint(FakeDataset([{"array": array}])) != before


def test_unknown_input_representation_disables_reuse(tmp_path):
    rows = [{"unknown": object()}]
    assert run(tmp_path, rows, recipe())
    assert run(tmp_path, rows, recipe())


def test_unpinned_model_disables_reuse_without_blocking_execution(tmp_path):
    rows = [{"id": 1}, {"id": 2}]
    assert run(tmp_path, rows, recipe(model="registry/model-without-revision"))
    assert run(tmp_path, rows, recipe(model="registry/model-without-revision"))


def test_ray_input_identity_is_independent_of_block_layout(local_ray):
    from types import SimpleNamespace

    rows = [{"id": i} for i in range(32)]
    context = local_ray.data.DataContext.get_current()
    old = context.execution_options.preserve_order
    context.execution_options.preserve_order = True
    try:
        a = SimpleNamespace(data=local_ray.data.from_items(rows, override_num_blocks=1))
        b = SimpleNamespace(data=local_ray.data.from_items(rows, override_num_blocks=3))
        assert input_fingerprint(a) == input_fingerprint(b)
        rows[-1]["id"] = 999
        c = SimpleNamespace(data=local_ray.data.from_items(rows, override_num_blocks=3))
        assert input_fingerprint(a) != input_fingerprint(c)
    finally:
        context.execution_options.preserve_order = old


def test_light_and_strict_reports_are_not_interchangeable(tmp_path):
    rows = [{"id": 1}, {"id": 2}]
    for strict in (False, True, False):
        assert run(tmp_path, rows, recipe(), strict)
        assert not run(tmp_path, rows, recipe(), strict)


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"strict_cache": True, "reuse_report": False},
        {"strict_cache": True, "sample_shuffle": True, "sample_seed": None},
    ],
)
def test_light_or_nonreusable_probe_never_scans_the_dataset(tmp_path, monkeypatch, options):
    from unittest.mock import Mock

    from data_juicer.core.executor import probe_fingerprint

    fingerprint = Mock(side_effect=AssertionError("unexpected full scan"))
    monkeypatch.setattr(probe_fingerprint, "cache_contexts", fingerprint)
    for attempt in range(2):
        dataset = FakeDataset([{"id": i} for i in range(10000)])
        dataset.data = Mock(spec=["materialize"])
        probe = GPUMemoryProbe(
            str(tmp_path),
            **options,
            hardware_reader=metrics,
            stage_runner=lambda op, rows, measure: {"rows": rows, "metrics": metrics()},
        )
        probe.resolve(dataset, recipe())
        assert dataset.requested == ([] if attempt and not options else [2])
        dataset.data.materialize.assert_not_called()
    fingerprint.assert_not_called()
