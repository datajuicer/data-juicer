import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

TOOLS_DIR = Path(__file__).resolve().parents[2] / "tools"
SERIALIZE = TOOLS_DIR / "preprocess/serialize_meta.py"
DESERIALIZE = TOOLS_DIR / "postprocess/deserialize_meta.py"


def write_lines(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


class SerializeMetaTest(DataJuicerTestCaseBase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)

    def run_tool(self, script, *args):
        # A worker error used to hang the pool, so bound each run.
        return subprocess.run(
            [sys.executable, str(script), *args], capture_output=True, text=True, timeout=60
        )

    def test_round_trip_keeps_every_record(self):
        records = [
            {"text": "first", "meta": {"source": "web", "lang": "en"}, "id": 1},
            {"text": "第二", "meta": "plain", "id": "b-2"},
            {"id": 2**64 + 1, "meta": {"source": "book"}},
            {"text": "fourth", "answer": "yes", "meta": None, "id": 4},
        ]
        lines = [json.dumps(r, ensure_ascii=False) for r in records]
        write_lines(self.tmp / "raw/part.jsonl", lines[:2] + [""] + lines[2:])

        result = self.run_tool(
            SERIALIZE, "--src_dir", self.tmp / "raw", "--target_dir", self.tmp / "ser", "--text_key", "[text,answer]"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        serialized = read_jsonl(self.tmp / "ser/part.jsonl")
        self.assertEqual(len(serialized), len(records))
        self.assertEqual(serialized[2], {"source_info": json.dumps(records[2], ensure_ascii=False)})
        self.assertTrue(all(isinstance(r["source_info"], str) for r in serialized))

        result = self.run_tool(DESERIALIZE, "--src_dir", self.tmp / "ser", "--target_dir", self.tmp / "deser")
        self.assertEqual(result.returncode, 0, result.stderr)
        restored = [
            {**{k: v for k, v in r.items() if k != "source_info"}, **r["source_info"]}
            for r in read_jsonl(self.tmp / "deser/part.jsonl")
        ]
        self.assertEqual(restored, records)

    def test_deserialize_keeps_rows_without_serialized_text(self):
        rows = [
            {"text": "a", "source_info": json.dumps({"id": 1})},
            {"text": "b"},
            {"text": "c", "source_info": None},
            {"text": "d", "source_info": {"id": 4}},
            {"text": "e", "source_info": json.dumps({"id": 5})},
        ]
        write_lines(self.tmp / "ser/part.jsonl", [json.dumps(r) for r in rows])

        result = self.run_tool(DESERIALIZE, "--src_dir", self.tmp / "ser", "--target_dir", self.tmp / "deser")

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            read_jsonl(self.tmp / "deser/part.jsonl"),
            [
                {"text": "a", "source_info": {"id": 1}},
                {"text": "b"},
                {"text": "c", "source_info": None},
                {"text": "d", "source_info": {"id": 4}},
                {"text": "e", "source_info": {"id": 5}},
            ],
        )

    def test_failed_files_keep_previous_output_and_same_dir_is_rejected(self):
        for script, bad in [(SERIALIZE, "{"), (DESERIALIZE, '{"source_info":"{"}')]:
            with self.subTest(script=script):
                source = self.tmp / "input/part.jsonl"
                target = self.tmp / "out/part.jsonl"
                write_lines(source, ['{"text":"first"}', "", bad])
                write_lines(target, ['{"text":"old"}'])
                result = self.run_tool(script, source.parent, target.parent, "--num_proc", "2")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("line 3", result.stderr)
                self.assertEqual(read_jsonl(target), [{"text": "old"}])
                self.assertEqual(list(target.parent.iterdir()), [target])

                data = source.read_bytes()
                result = self.run_tool(script, source.parent, source.parent)
                self.assertNotEqual(result.returncode, 0)
                self.assertEqual(source.read_bytes(), data)

    def test_invalid_lines_fail_with_the_file_name(self):
        write_lines(self.tmp / "bad/part.jsonl", ['{"text": "a", "id": 1}', '{"text": "b", "id": '])
        result = self.run_tool(SERIALIZE, "--src_dir", self.tmp / "bad", "--target_dir", self.tmp / "ser")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("part.jsonl", result.stderr)

        write_lines(self.tmp / "bad_meta/part.jsonl", ['{"text": "a", "source_info": "{\\"id\\": "}'])
        result = self.run_tool(DESERIALIZE, "--src_dir", self.tmp / "bad_meta", "--target_dir", self.tmp / "deser")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("part.jsonl", result.stderr)


if __name__ == "__main__":
    unittest.main()
