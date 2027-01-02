import hashlib
import pickle
from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest
import yaml

from data_juicer.core.data import NestedDataset
from data_juicer.ops.deduplicator import (
    AudioOverlapDeduplicator,
    RayAudioOverlapDeduplicator,
)
from data_juicer.ops.deduplicator import ray_audio_overlap_deduplicator as module
from data_juicer.ops.deduplicator._audio_overlap_fingerprint import AudioFingerprint
from data_juicer.ops.deduplicator.audio_overlap_deduplicator import _audit_column
from data_juicer.ops.load import load_ops
from data_juicer.utils.constant import HashKeys

from .test_audio_overlap_deduplicator import AUDIT, SR, _speech, _write

ray = pytest.importorskip("ray")


@pytest.fixture(scope="module", autouse=True)
def local_ray():
    started = not ray.is_initialized()
    if started:
        ray.init(address="local", num_cpus=4, include_dashboard=False)
    yield
    if started:
        ray.shutdown()


@pytest.fixture(scope="module")
def recordings(tmp_path_factory):
    root = tmp_path_factory.mktemp("audio")
    source = _speech(17, 24)
    clip = source[5 * SR : 18 * SR]
    other = _speech(28, 16)
    return [
        _write(root / "source.wav", source),
        _write(root / "clip.wav", clip),
        _write(root / "partial.wav", np.concatenate([clip, other[: 8 * SR]])),
        _write(root / "other.wav", other),
    ]


def _dataset(table, blocks=2):
    return ray.data.from_arrow([table.take(ids) for ids in np.array_split(np.arange(len(table)), blocks)])


def _rows(dataset):
    return [row for block in ray.get(dataset.to_arrow_refs()) for row in block.to_pylist()]


def _hashes(files):
    return [hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in files]


@pytest.mark.parametrize("action", ["audit", "remove"])
@pytest.mark.parametrize(
    "workers,blocks,strings,source_key,field",
    [
        (1, 4, False, None, AUDIT),
        (4, 8, True, "id", AUDIT),
        (4, 4, False, "original", "spans"),
        (1, 8, True, "original", AUDIT),
        (4, 8, False, "id", None),
    ],
)
def test_standalone_parity(recordings, action, workers, blocks, strings, source_key, field):
    source, clip, partial, other = recordings
    audios = [[source], [clip], [clip], [partial], [other], [clip, other], [], None]
    ids = [f"k-{i}" if strings else i * 10 - 5 for i in range(len(audios))]
    table = pa.table({"id": ids, "audios": audios, "original": [None, 11, 12, 13, 14, 15, 16, 17]})
    options = dict(action=action, source_id_key=source_key, audit_field=field)
    before = _hashes(recordings)
    expected = AudioOverlapDeduplicator(num_proc=1, **options).process(NestedDataset.from_dict(table.to_pydict()))[0]
    shuffled = table.take([5, 3, 6, 2, 7, 4, 1, 0])
    op = RayAudioOverlapDeduplicator(order_key="id", num_workers=workers, num_partitions=4, **options)
    actual = _rows(op.run(_dataset(shuffled, blocks)))
    kept = [i for i in range(len(ids)) if action == "audit" or i not in (1, 2)]
    retained_ids = {ids[i] for i in kept}
    assert [r["id"] for r in actual] == [key for key in shuffled["id"].to_pylist() if key in retained_ids]
    ordered = sorted(actual, key=lambda r: r["id"])
    assert ordered == expected.to_list()
    assert _hashes(recordings) == before
    assert op.last_run_stats["removed_rows"] == len(ids) - len(kept)
    assert op.last_run_stats["num_workers"] == workers
    if field is None:
        assert all(AUDIT not in row for row in actual)
        return
    audit = {i: row[field] for i, row in zip(kept, ordered)}
    assert 0 < audit[3]["matches"][0]["target_coverage"] < 0.95
    assert not audit[3]["removed_eligible"]
    assert {m["target_audio_idx"] for m in audit[5]["matches"] if m["target_coverage"] >= 0.95} == {0, 1}
    assert not audit[5]["removed_eligible"]
    assert audit[6]["audio_count"] == audit[7]["audio_count"] == 0
    if action == "audit":
        assert audit[1]["removed_eligible"] and audit[2]["removed_eligible"]
        assert [m["source_doc_idx"] for m in audit[2]["matches"]] == [0, 1]


def test_removed_source_cannot_authorize_removal(tmp_path):
    # B is covered by A. C shares only 9.76 s with A, but 10.24 s with B.
    x = _speech(41, 16)
    windows = [(0, 453), (125, 468), (148, 468)]
    paths = [[_write(tmp_path / f"{i}.wav", x[a * 512 : b * 512])] for i, (a, b) in enumerate(windows)]
    table = pa.table({"id": [0, 1, 2], "audios": paths, AUDIT: ["old"] * 3})
    op = RayAudioOverlapDeduplicator(order_key="id", action="remove", source_id_key="id", num_partitions=2)
    result = op.run(_dataset(table, 3))
    blocks = ray.get(result.to_arrow_refs())
    assert [len(b) for b in blocks] == [1, 0, 1]
    schema = table.drop([AUDIT]).schema.append(pa.field(AUDIT, _audit_column([], pa.int64()).type))
    assert all(block.schema == schema for block in blocks)
    assert result.count() == 2
    last = blocks[2][AUDIT][0].as_py()
    assert [m["source_doc_id"] for m in last["matches"]] == [1]
    assert last["matches"][0]["target_coverage"] >= 0.95
    assert not last["removed_eligible"]


def test_driver_gets_only_metadata(recordings, monkeypatch):
    source = recordings[0]
    samples = _speech(17, 24)
    entries = [[{"path": source}], [{"array": samples, "sampling_rate": SR}]]
    ds = _dataset(pa.table({"id": [0, 1], "audios": entries}))
    op = RayAudioOverlapDeduplicator(order_key="id", num_partitions=2)
    original_get = ray.get
    sizes = []

    def check(value):
        assert not isinstance(value, (np.ndarray, AudioFingerprint, pa.Table, pa.Array, pa.ChunkedArray))
        if isinstance(value, bytes):
            assert b"AOF1" not in value
        if isinstance(value, (list, tuple, dict)):
            for part in value.values() if isinstance(value, dict) else value:
                check(part)

    def get(*args, **kwargs):
        value = original_get(*args, **kwargs)
        check(value)
        sizes.append(len(pickle.dumps(value)))
        return value

    with monkeypatch.context() as spy:
        spy.setattr(ray, "get", get)
        result = op.run(ds)
    assert 0 < sum(sizes) < 0.1 * min(samples.nbytes, Path(source).stat().st_size)
    assert _rows(result)[1][AUDIT]["matches"][0]["source_doc_idx"] == 0


@pytest.mark.parametrize("overlap", [False, True])
def test_fetch_only_requested_tracks(recordings, tmp_path, overlap):
    source, clip, _, other = recordings
    paths = [source, other, _write(tmp_path / "unique.wav", _speech(43, 14))]
    if overlap:
        paths.append(clip)
    table = pa.table({"id": list(range(len(paths))), "audios": [[p] for p in paths]})
    op = RayAudioOverlapDeduplicator(order_key="id", num_partitions=4)
    op.run(_dataset(table))
    stats = op.last_run_stats
    assert stats["candidate_tracks_fetched"] == (2 if overlap else 0)
    assert stats["candidate_tracks_fetched"] < stats["num_tracks"]
    assert stats["candidate_fp_fetch_bytes"] > 0 if overlap else stats["candidate_fp_fetch_bytes"] == 0
    assert stats["candidate_fp_fetch_bytes"] < stats["fp_store_bytes"]
    assert stats["total_shuffle_bytes"] == sum(
        stats[k] for k in ("posting_shuffle_bytes", "vote_shuffle_bytes", "candidate_fp_fetch_bytes")
    )


@pytest.mark.parametrize("limit,truncated", [(2, 3), (32, 0)])
def test_candidate_limit(recordings, limit, truncated):
    # Five earlier tracks in one document only vote against the single target.
    table = pa.table({"id": [0, 1], "audios": [[recordings[0]] * 5, [recordings[1]]]})
    op = RayAudioOverlapDeduplicator(order_key="id", num_partitions=2, max_candidates_per_target=limit)
    target = _rows(op.run(_dataset(table)))[1][AUDIT]
    assert op.last_run_stats["candidate_truncations"] == truncated
    assert op.last_run_stats["truncated"] is bool(truncated)
    assert target["suppressed_counts"]["candidate_truncations"] == truncated
    assert [m["source_audio_idx"] for m in target["matches"]] == list(range(5 - truncated))


def test_cross_block_fanout(tmp_path):
    # Only the final concatenation overlaps the five independent source rows.
    sources = [_speech(seed, 12) for seed in range(5)]
    files = [[_write(tmp_path / f"{i}.wav", x)] for i, x in enumerate([*sources, np.concatenate(sources)])]
    ds = _dataset(pa.table({"id": list(range(6)), "audios": files}), 6)
    op = RayAudioOverlapDeduplicator(order_key="id", num_partitions=4, max_candidates_per_target=2)
    target = _rows(op.run(ds))[-1][AUDIT]
    assert len(target["matches"]) == 2
    assert target["suppressed_counts"]["candidate_truncations"] == op.last_run_stats["candidate_truncations"] == 3
    assert op.last_run_stats["candidate_tracks_fetched"] == 3


def test_nullable_source_type_across_blocks(recordings):
    blocks = [
        pa.table({"id": [1], "source": [None], "tracks": [[recordings[1]]]}),
        pa.table({"id": [0], "source": pa.array([9], pa.int32()), "tracks": [[recordings[0]]]}),
    ]
    op = RayAudioOverlapDeduplicator(order_key="id", source_id_key="source", audio_key="tracks", num_partitions=1)
    out = ray.get(op.run(ray.data.from_arrow(blocks)).to_arrow_refs())
    assert all(block[AUDIT].type == _audit_column([], pa.int32()).type for block in out)
    assert out[0][AUDIT][0].as_py()["matches"][0]["source_doc_id"] == 9


@pytest.mark.parametrize(
    "keys", [None, [None, 1], [None, None], [1, 1], [False, True], [1.0, 2.0], [[1], [2]], [{"k": 1}, {"k": 2}]]
)
def test_invalid_order_key(keys):
    table = pa.table({"other" if keys is None else "id": [0, 1] if keys is None else keys})
    with pytest.raises(ValueError, match="order_key"):
        RayAudioOverlapDeduplicator(order_key="id").run(ray.data.from_arrow(table))


@pytest.mark.parametrize("keys", [[4, 4], [4, "4"]])
def test_invalid_across_blocks(keys):
    ds = ray.data.from_arrow([pa.table({"id": [k]}) for k in keys])
    with pytest.raises(ValueError):
        RayAudioOverlapDeduplicator(order_key="id").run(ds)


def test_invalid_columns_and_executor():
    op = RayAudioOverlapDeduplicator(order_key="id", source_id_key="original")
    with pytest.raises(ValueError, match="source_id_key"):
        op.run(ray.data.from_arrow(pa.table({"id": [1]})))
    with pytest.raises(ValueError, match="audios"):
        op.run(ray.data.from_arrow(pa.table({"id": [1], "audios": ["not a list"]})))
    with pytest.raises(NotImplementedError, match="requires a Ray dataset"):
        op.run(NestedDataset.from_dict({"id": [1]}))
    assert op.last_run_stats == {}


def test_invalid_parameters():
    invalid = {
        "action": [None, "drop"],
        "order_key": ["", " ", None, True, "audios"],
        "audit_field": ["", " ", False, "audios", HashKeys.uid],
        "source_id_key": ["", " ", True, AUDIT],
        "num_partitions": [0, -1, True, 2.0, 4097],
        "num_workers": [0, False, 2.0, -1],
        "min_full_coverage_ratio": [0, 1.1],
        "max_candidates_per_target": [0, True],
    }
    for name, values in invalid.items():
        for value in values:
            with pytest.raises(ValueError):
                RayAudioOverlapDeduplicator(**{name: value})


def test_partition_convergence(tmp_path, recordings):
    intro = _speech(53, 4)
    paths = [_write(tmp_path / f"{i}.wav", np.concatenate([intro, _speech(i, 12)])) for i in range(4)]
    paths += [_write(tmp_path / "silent.wav", np.zeros(SR * 11)), *recordings[:2]]
    ds = _dataset(pa.table({"id": list(reversed(range(len(paths)))), "audios": [[p] for p in paths]}), 4)
    runs = []
    for partitions in (1, 2, 4):
        op = RayAudioOverlapDeduplicator(order_key="id", num_partitions=partitions, max_landmark_df=2)
        rows = sorted(_rows(op.run(ds)), key=lambda r: r["id"])
        stats = op.last_run_stats
        counts = [
            stats["suppressed_" + key] for key in ("silence_frames", "ubiquitous_landmarks", "ubiquitous_postings")
        ]
        assert min(counts) > 0
        assert stats["verified_overlaps"] > 0
        assert len(stats["partition_posting_counts"]) == partitions
        assert sum(stats["partition_posting_counts"]) * module.POSTING_DTYPE.itemsize == stats["index_bytes"]
        runs.append((rows, counts))
    assert runs[0] == runs[1] == runs[2]


@pytest.mark.parametrize("field", [AUDIT, None])
def test_empty_schema_and_worker_fallback(field):
    schema = pa.schema([("id", pa.int32()), ("audios", pa.large_list(pa.string()))])
    op = RayAudioOverlapDeduplicator(order_key="id", source_id_key="id", audit_field=field, num_proc=2)
    result = op.run(ray.data.from_arrow(schema.empty_table()))
    (block,) = ray.get(result.to_arrow_refs())
    expected = schema.append(pa.field(AUDIT, _audit_column([], pa.int32()).type)) if field else schema
    assert block.schema == expected and len(block) == 0
    stats = op.last_run_stats
    assert stats["num_docs"] == stats["num_tracks"] == stats["total_shuffle_bytes"] == 0
    assert stats["partition_skew_ratio"] == 1.0 and not stats["truncated"]
    assert stats["num_workers"] == 2


def test_no_block_refs(monkeypatch):
    schema = pa.schema([("id", pa.string()), ("ref", pa.int64())])
    ds = ray.data.from_arrow(schema.empty_table())
    monkeypatch.setattr(ds, "to_arrow_refs", lambda: [])
    monkeypatch.setattr(ds, "schema", lambda: schema)
    op = RayAudioOverlapDeduplicator(order_key="id", source_id_key="ref")
    (out,) = ray.get(op.run(ds).to_arrow_refs())
    assert out.schema == schema.append(pa.field(AUDIT, _audit_column([], pa.int64()).type))
    with pytest.raises(ValueError, match="order_key"):
        RayAudioOverlapDeduplicator(order_key="absent").run(ds)
    with pytest.raises(ValueError, match="source_id_key"):
        RayAudioOverlapDeduplicator(order_key="id", source_id_key="absent").run(ds)


@pytest.mark.parametrize("audio", [None, pa.nulls(2), pa.array([None, []], pa.large_list(pa.string()))])
def test_no_audio(audio):
    data = {HashKeys.uid: pa.array(["z", "a"], pa.large_string())}
    if audio is not None:
        data["audios"] = audio
    op = RayAudioOverlapDeduplicator(action="remove", num_partitions=1)
    rows = _rows(op.run(ray.data.from_arrow(pa.table(data))))
    assert [r[AUDIT]["audio_count"] for r in rows] == [0, 0]
    assert op.last_run_stats["num_workers"] == int(ray.cluster_resources()["CPU"])


def test_yaml_and_ray_dataset(recordings):
    from data_juicer.core.data.ray_dataset import RayDataset

    config = Path(module.__file__).resolve().parents[2] / "config" / "config_all.yaml"
    process = yaml.safe_load(config.read_text(encoding="utf-8"))["process"]
    entry = next(item for item in process if module.OP_NAME in item)
    (default,) = load_ops([entry])
    assert default.order_key == HashKeys.uid and default._supported_exec_modes == ("ray",)
    (op,) = load_ops([{module.OP_NAME: {"order_key": "id", "action": "audit", "num_workers": 2}}])
    assert isinstance(op, RayAudioOverlapDeduplicator)
    ds = _dataset(pa.table({"id": [2, 1], "audios": [[recordings[1]], [recordings[0]]]}))
    result = RayDataset(ds, auto_op_parallelism=False).process([op])
    assert _rows(result.data)[0][AUDIT]["matches"][0]["source_doc_idx"] == 0
