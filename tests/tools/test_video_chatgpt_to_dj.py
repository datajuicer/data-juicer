import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_juicer.format.json_formatter import JsonFormatter

ROOT = Path(__file__).resolve().parents[2]
CONVERTER = "tools.fmt_conversion.multimodal.source_format_to_data_juicer_format.video_chatgpt_to_dj"


class VideoChatGPTToDJTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=ROOT)
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.data.mkdir()
        self.target = Path(tmp.name) / "out/data.jsonl"

    def convert(self, ids, relative=False):
        source = self.data / "questions.json"
        rows = [{"video_id": f"v_{key}", "q": "What color?", "a": "Red."} for key in ids]
        source.write_text(json.dumps(rows))
        target = self.target
        if relative:
            source = source.relative_to(ROOT)
            target = target.relative_to(ROOT)
        # Run the CLI outside unittest discovery, where tests/tools shadows tools.
        subprocess.run([sys.executable, "-m", CONVERTER, source, target], cwd=ROOT, check=True)

    def test_absolute_input(self):
        (self.data / "v_mp4.mp4").touch()
        (self.data / "v_both.mp4").touch()
        (self.data / "both").touch()
        (self.data / "legacy").touch()
        (self.data / "v_directory.mp4").mkdir()
        (self.data / "directory").touch()
        ids = ["mp4", "both", "legacy", "directory", "missing"]
        self.convert(ids)

        samples = [json.loads(line) for line in self.target.read_text().splitlines()]
        self.assertEqual([row["youtube_id"] for row in samples], ids)
        names = ["v_mp4.mp4", "v_both.mp4", "legacy", "directory", "missing"]
        self.assertEqual([row["videos"] for row in samples], [[str(self.data / name)] for name in names])
        for row in samples:
            self.assertEqual(row["text"], "<__dj__video> [[q]]:What color? \n[[a]]:Red. <|__dj__eoc|>")

    def test_relative_input_with_separate_output(self):
        (self.data / "v_only.mp4").write_bytes(b"only")
        (self.data / "v_both.mp4").write_bytes(b"correct")
        (self.data / "both").write_bytes(b"legacy")
        (self.data / "legacy").write_bytes(b"old layout")
        stale = self.target.parent / self.data.relative_to(ROOT)
        stale.mkdir(parents=True)
        (stale / "v_both.mp4").write_bytes(b"wrong clip")
        self.convert(["only", "both", "legacy"], relative=True)

        path = str(self.target)
        dataset = JsonFormatter(path, text_keys=["text"]).load_dataset(num_proc=1, global_cfg={"dataset_path": path})
        self.assertEqual(len(dataset), 3)
        for row, expected in zip(dataset, [b"only", b"correct", b"old layout"]):
            with self.subTest(video=row["youtube_id"]):
                self.assertEqual(Path(row["videos"][0]).read_bytes(), expected)

    def test_missing_relative_file_keeps_legacy_path(self):
        self.convert(["missing"], relative=True)
        sample = json.loads(self.target.read_text())
        self.assertEqual(sample["videos"], [str(self.data.relative_to(ROOT) / "missing")])
