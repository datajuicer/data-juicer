import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import av
import numpy as np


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


def _pop_converter_modules():
    return {
        name: sys.modules.pop(name)
        for name in tuple(sys.modules)
        if name in {"tools", "fire"} or name.startswith("tools.")
    }


class TestInternVidClipPaths(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        # tests/run.py binds "tools" to tests/tools. Keep unrelated imports such as Arrow extensions cached.
        root = Path(__file__).resolve().parents[2]
        saved = _pop_converter_modules()
        try:
            sys.modules["fire"] = ModuleType("fire")
            with patch.object(sys, "path", [str(root), *sys.path]):
                from tools.fmt_conversion.multimodal.data_juicer_format_to_target_format import (
                    dj_to_internvid,
                )
                from tools.fmt_conversion.multimodal.source_format_to_data_juicer_format import (
                    internvid_to_dj,
                )

            self.to_dj = internvid_to_dj.main
            self.to_internvid = dj_to_internvid.main
        finally:
            _pop_converter_modules()
            sys.modules.update(saved)

    def _check_clip_paths(self, store, stem, linked):
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(self.root)
        source = self.root / "input.jsonl"
        intermediate = self.root / "dj.jsonl"
        restored = self.root / "result.jsonl"
        if store:
            Path(store).mkdir()
        rows = []
        for name, channel in [("red", 0), ("blue", 2)]:
            video = Path(name) / f"{stem}.mp4"
            _write_video(self.root / video, channel)
            rows.append(
                {
                    "YoutubeID": str(video),
                    "Caption": name,
                    "Start_timestamp": "00:00:00.000",
                    "End_timestamp": "00:00:00.250",
                }
            )

        if linked:
            (self.root / "blue" / "sub").mkdir()
            (self.root / "red" / "link").symlink_to("../blue/sub", target_is_directory=True)
            rows[1]["YoutubeID"] = "red/link/../sample.mp4"

        def convert(samples):
            source.write_text("".join(json.dumps(row) + "\n" for row in samples))
            self.to_dj(str(source), str(intermediate), cut_video_store_path=store)
            self.to_internvid(str(intermediate), str(restored))
            results = [json.loads(line) for line in restored.read_text().splitlines()]
            self.assertEqual([row["Caption"] for row in results], [row["Caption"] for row in samples])
            self.assertTrue(all(row["is_cut"] for row in results))
            return {row["Caption"]: row["YoutubeID"] for row in results}

        paths = convert(rows)
        self.assertEqual([_clip_channels(paths[name]) for name in ("red", "blue")], [{0}, {2}])
        self.assertNotEqual(paths["red"], paths["blue"])
        for name, path in paths.items():
            if store is not None:
                self.assertEqual(Path(path).parent, Path(store))
            else:
                self.assertEqual(Path(path), self.root / name / "sample_00:00:00.000_00:00:00.250.mp4")
        self.assertEqual(convert(rows[::-1]), paths)

    def test_local_clips(self):
        self._check_clip_paths(None, "sample", False)

    def test_shared_directory(self):
        self._check_clip_paths("clips", "sample", False)

    def test_long_name(self):
        self._check_clip_paths("clips", "x" * 210, False)

    def test_empty_directory_name(self):
        self._check_clip_paths("", "sample", False)

    def test_shared_directory_symlink(self):
        self._check_clip_paths("clips", "sample", True)

    def test_local_symlink(self):
        self._check_clip_paths(None, "sample", True)

    def test_pre_cut_path_is_unchanged(self):
        source = self.root / "input.jsonl"
        target = self.root / "dj.jsonl"
        sample = {"YoutubeID": "clips/short.mp4", "Caption": "A short clip."}
        source.write_text(json.dumps(sample) + "\n")
        self.to_dj(str(source), str(target), cut_videos=False, cut_video_store_path=str(self.root / "unused"))
        row = json.loads(target.read_text())
        self.assertEqual(row["videos"], [sample["YoutubeID"]])
        self.assertIs(row["is_cut"], False)
        self.assertFalse((self.root / "unused").exists())

    def _check_no_clips(self, has_video):
        manifest = self.root / "input.jsonl"
        destination = self.root / "data.jsonl"
        store = self.root / "uncreated"
        manifest.write_text("")
        if has_video:
            _write_video(self.root / "dir" / "sample.mp4", 0)
            row = {
                "YoutubeID": "dir/sample.mp4",
                "Caption": "outside the clip",
                "Start_timestamp": "00:00:01.000",
                "End_timestamp": "00:00:02.000",
            }
            manifest.write_text(json.dumps(row) + "\n")
        self.to_dj(str(manifest), str(destination), cut_video_store_path=str(store))
        self.assertEqual(destination.read_bytes(), b"")
        self.assertFalse(store.exists())

    def test_empty_manifest(self):
        self._check_no_clips(False)

    def test_outside_video_duration(self):
        self._check_no_clips(True)


if __name__ == "__main__":
    unittest.main()
