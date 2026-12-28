import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data_juicer.utils.job import readers


class TestJobReaders(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.events = self.root / "events_1.jsonl"

    def test_filtered_cursor_advances_past_unmatched_events(self):
        self.events.write_text(
            '{"event_type":"op_complete","duration":2,"op_args":{"key":"private"},'
            '"metadata":{"output_rows":0,"operation_args":{"key":"private"}}}\n'
            '{"event_type":"operator_note"}\n'
            '{"event_type":"export_start"}\n'
        )
        page = readers.events(self.root, kind="op", limit=1)
        self.assertEqual(page["events"], [{"event_type": "op_complete", "duration_seconds": 2, "output_rows": 0}])
        self.assertEqual(readers.events(self.root, after=page["cursor"])["events"], [])

    def test_cursor_rejected_after_truncation_of_same_file(self):
        self.events.write_text('{"event_type":"processing_start"}\n')
        cursor = readers.events(self.root)["cursor"]
        self.events.write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "cursor"):
            readers.events(self.root, after=cursor)

    def test_new_monitor_does_not_fall_back_to_previous_report(self):
        self.events.write_text('{"event_type":"processing_start","metadata":{"open_monitor":true}}\n')
        monitor = self.root / "monitor"
        monitor.mkdir()
        (monitor / "monitor.json").write_text('[{"resource":[{"CPU count":8}]}]')
        metrics = readers.metrics(self.root)
        self.assertTrue(metrics["enabled"])
        self.assertEqual(metrics["samples"], [])
        self.assertNotIn("metrics", [item["kind"] for item in readers.status(self.root)["artifacts"]])

    def test_metrics_only_include_local_steps_since_restart(self):
        def step(name, index, duration):
            return {
                "event_type": "op_complete",
                "operation_name": name,
                "operation_idx": index,
                "metadata": {"total_operators": 3, "input_rows": 8, "output_rows": 0, "duration_seconds": duration},
            }

        records = [
            step("old", 0, 1),
            {"event_type": "job_restart"},
            {"event_type": "op_complete", "operation_name": "partition", "operation_idx": 0, "partition_id": 2},
            step("clean", 1, 2),
            step("filter", 2, 0),
        ]
        self.events.write_text("".join(json.dumps(record) + "\n" for record in records))
        operators = readers.metrics(self.root)["operators"]
        rates = [(op["operator"], op["rows_per_second"]) for op in operators]
        self.assertEqual(rates, [("clean", 4), ("filter", None)])
        self.assertEqual(operators[-1]["output_rows"], 0)

    def test_malformed_resource_reports(self):
        monitor = self.root / "monitor"
        monitor.mkdir()
        for name, contents, message in [
            ("monitor.json", "{}", "list of operators"),
            ("monitor.json", '[{"resource":[]},{"resource":{}}]', "operator 1"),
            ("metrics.jsonl", '{"resource":null}\n', "resource sample"),
        ]:
            with self.subTest(contents=contents):
                (monitor / name).write_text(contents)
                with self.assertRaisesRegex(ValueError, message):
                    readers.metrics(self.root)

    def test_legacy_filtered_trace_preserves_hyphenated_operator(self):
        trace = self.root / "trace"
        trace.mkdir()
        (trace / "sample_trace-short-text.jsonl").write_text('{"text":"a"}\n')
        (trace / "unknown-short-text.jsonl").write_text('{"text":"ignored"}\n')
        self.assertEqual(
            readers.traces(self.root)["traces"],
            [{"operator": "short-text", "kind": "filter", "sample": {"text": "a"}}],
        )

    def test_logs_and_status_choose_same_regular_file_on_mtime_tie(self):
        logs = self.root / "logs"
        logs.mkdir()
        for index in (2, 1):
            path = logs / f"export_job_time_{index}.txt"
            path.write_bytes(f"run {index}".encode() + b"\xff\n")
            os.utime(path, (100, 100))
        (logs / "export_job_time_3.txt").symlink_to(path)
        expected = logs / "export_job_time_2.txt"
        self.assertEqual(readers.logs(self.root), {"file": expected.name, "lines": ["run 2\N{REPLACEMENT CHARACTER}"]})
        self.assertEqual(readers.status(self.root)["artifacts"], [{"kind": "log", "path": str(expected)}])
