from pathlib import Path
from shutil import which
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from data_juicer.core.data import NestedDataset
from data_juicer.ops.filter.video_aspect_ratio_filter import VideoAspectRatioFilter
from data_juicer.ops.filter.video_duration_filter import VideoDurationFilter
from data_juicer.ops.filter.video_resolution_filter import VideoResolutionFilter
from data_juicer.ops.op_fusion import FusedFilter, fuse_operators
from data_juicer.utils.constant import Fields, StatsKeys


@pytest.mark.parametrize("backend", ["av", "ffmpeg"])
@pytest.mark.parametrize("reverse", [False, True])
def test_duration_and_resolution_match_without_fusion(backend, reverse):
    if backend == "ffmpeg" and which("ffprobe") is None:
        pytest.skip("ffprobe is required for the FFmpeg backend")
    fixtures = Path(__file__).resolve().parents[1] / "data"
    paths = [str(fixtures / name) for name in ("video1.mp4", "video2.mp4")]
    dataset = NestedDataset.from_dict({"videos": [[path] for path in paths]})
    options = {"num_proc": 1, "auto_op_parallelism": False, "skip_op_error": False}

    def operators():
        ops = [
            VideoDurationFilter(max_duration=15, video_backend=backend, **options),
            VideoResolutionFilter(min_width=160, **options),
        ]
        for op in ops:
            op._op_cfg = {op._name: {}}
        return list(reversed(ops)) if reverse else ops

    expected = dataset.process(operators(), open_monitor=False).to_list()
    actual = dataset.process(fuse_operators(operators()), open_monitor=False).to_list()
    assert [row["videos"] for row in expected] == [[paths[0]]]
    assert actual == expected


def test_duration_closes_private_reader_and_reuses_duplicate_path(monkeypatch):
    reader = Mock(metadata=SimpleNamespace(duration=12.0))
    factory = Mock(return_value=reader)
    monkeypatch.setattr("data_juicer.ops.filter.video_duration_filter.create_video_reader", factory)
    cached = object()
    sample = {"videos": ["clip.mp4", "clip.mp4"], Fields.stats: {}, Fields.context: {"clip.mp4": cached}}

    result = VideoDurationFilter(video_backend="ffmpeg").compute_stats_single(sample, context=True)

    factory.assert_called_once_with("clip.mp4", backend="ffmpeg")
    reader.close.assert_called_once_with()
    assert result[Fields.context] == {"clip.mp4": cached}
    assert result[Fields.stats][StatsKeys.video_duration] == [12.0, 12.0]


def test_duration_closes_reader_when_metadata_lookup_fails(monkeypatch):
    class FailingReader:
        close = Mock()

        @property
        def metadata(self):
            raise RuntimeError("metadata lookup failed")

    reader = FailingReader()
    monkeypatch.setattr("data_juicer.ops.filter.video_duration_filter.create_video_reader", lambda *a, **k: reader)
    with pytest.raises(RuntimeError, match="metadata lookup failed"):
        VideoDurationFilter().compute_stats_single({"videos": ["clip.mp4"], Fields.stats: {}})
    reader.close.assert_called_once_with()


def test_compatible_video_filters_still_fuse():
    fixtures = Path(__file__).resolve().parents[1] / "data"
    paths = [str(fixtures / name) for name in ("video1.mp4", "video2.mp4")]
    dataset = NestedDataset.from_dict({"videos": [[path] for path in paths]})
    options = {"num_proc": 1, "auto_op_parallelism": False, "skip_op_error": False}
    ops = [
        VideoDurationFilter(video_backend="av", **options),
        VideoResolutionFilter(**options),
        VideoAspectRatioFilter(min_ratio="1", **options),
    ]
    for op in ops:
        op._op_cfg = {op._name: {}}
    configured = fuse_operators(ops)
    groups = [op for op in configured if isinstance(op, FusedFilter)]
    assert len(groups) == 1
    assert groups[0].fused_filters == tuple(ops[1:])
    result = dataset.process(configured, open_monitor=False)
    assert list(result["videos"]) == [[paths[0]]]
