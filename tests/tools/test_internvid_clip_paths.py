import json
import sys
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import av
import numpy as np
import pytest


@pytest.fixture
def converters(monkeypatch):
    if find_spec("fire") is None:  # Only needed by the CLI entry points.
        monkeypatch.setitem(sys.modules, "fire", ModuleType("fire"))
    from tools.fmt_conversion.multimodal.data_juicer_format_to_target_format import (
        dj_to_internvid,
    )
    from tools.fmt_conversion.multimodal.source_format_to_data_juicer_format import (
        internvid_to_dj,
    )

    return internvid_to_dj.main, dj_to_internvid.main


def _write_video(path, channel):
    path.parent.mkdir()
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pixels[:, :, channel] = 220
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=8)
        stream.thread_count = 1
        stream.width = stream.height = 32
        stream.pix_fmt = "yuv420p"
        for _ in range(4):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")))
        container.mux(stream.encode())


def _clip_channels(path):
    with av.open(path) as container:
        container.streams.video[0].thread_count = 1
        return {frame.to_ndarray(format="rgb24").mean(axis=(0, 1)).argmax() for frame in container.decode(video=0)}


@pytest.mark.parametrize(
    "store, stem, linked",
    [
        (None, "sample", False),
        ("clips", "sample", False),
        ("clips", "x" * 210, False),
        ("", "sample", False),
        ("clips", "sample", True),
        (None, "sample", True),
    ],
    ids=["local", "shared", "long", "empty-directory", "shared-symlink", "local-symlink"],
)
def test_same_named_sources_keep_their_own_clips(tmp_path, monkeypatch, converters, store, stem, linked):
    monkeypatch.chdir(tmp_path)
    to_dj, to_internvid = converters
    source = tmp_path / "input.jsonl"
    intermediate = tmp_path / "dj.jsonl"
    restored = tmp_path / "result.jsonl"
    if store:
        Path(store).mkdir()
    rows = []
    for name, channel in [("red", 0), ("blue", 2)]:
        video = Path(name) / f"{stem}.mp4"
        _write_video(tmp_path / video, channel)
        rows.append(
            {
                "YoutubeID": str(video),
                "Caption": name,
                "Start_timestamp": "00:00:00.000",
                "End_timestamp": "00:00:00.250",
            }
        )

    if linked:
        (tmp_path / "blue" / "sub").mkdir()
        (tmp_path / "red" / "link").symlink_to("../blue/sub", target_is_directory=True)
        rows[1]["YoutubeID"] = "red/link/../sample.mp4"

    def convert(samples):
        source.write_text("".join(json.dumps(row) + "\n" for row in samples))
        to_dj(str(source), str(intermediate), cut_video_store_path=store)
        to_internvid(str(intermediate), str(restored))
        results = [json.loads(line) for line in restored.read_text().splitlines()]
        assert [row["Caption"] for row in results] == [row["Caption"] for row in samples]
        assert all(row["is_cut"] for row in results)
        return {row["Caption"]: row["YoutubeID"] for row in results}

    paths = convert(rows)
    assert [_clip_channels(paths[name]) for name in ("red", "blue")] == [{0}, {2}]
    assert paths["red"] != paths["blue"]
    for name, path in paths.items():
        if store is not None:
            assert Path(path).parent == Path(store)
        else:
            assert Path(path) == tmp_path / name / "sample_00:00:00.000_00:00:00.250.mp4"
    assert convert(rows[::-1]) == paths


def test_pre_cut_path_is_unchanged(tmp_path, converters):
    to_dj, _ = converters
    source = tmp_path / "input.jsonl"
    target = tmp_path / "dj.jsonl"
    sample = {"YoutubeID": "clips/short.mp4", "Caption": "A short clip."}
    source.write_text(json.dumps(sample) + "\n")
    to_dj(str(source), str(target), cut_videos=False, cut_video_store_path=str(tmp_path / "unused"))
    row = json.loads(target.read_text())
    assert row["videos"] == [sample["YoutubeID"]]
    assert row["is_cut"] is False
    assert not (tmp_path / "unused").exists()


@pytest.mark.parametrize("has_video", [False, True])
def test_no_clips_do_not_require_an_output_directory(tmp_path, converters, has_video):
    to_dj, _ = converters
    manifest = tmp_path / "input.jsonl"
    destination = tmp_path / "data.jsonl"
    store = tmp_path / "uncreated"
    manifest.write_text("")
    if has_video:
        _write_video(tmp_path / "dir" / "sample.mp4", 0)
        row = {
            "YoutubeID": "dir/sample.mp4",
            "Caption": "outside the clip",
            "Start_timestamp": "00:00:01.000",
            "End_timestamp": "00:00:02.000",
        }
        manifest.write_text(json.dumps(row) + "\n")
    to_dj(str(manifest), str(destination), cut_video_store_path=str(store))
    assert destination.read_bytes() == b""
    assert not store.exists()
