import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from data_juicer.utils.data_mixture import (
    build_token_counter,
    quality_weighted_indices,
    shard_manifest_path,
    token_budget_shards,
    write_streamed_jsonl_shards,
)
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class DataMixtureUtilsTest(DataJuicerTestCaseBase):
    def test_invalid_scores_have_zero_weight_bonus(self):
        scores = [None, "bad", -1, float("nan"), float("inf"), "3.5"]
        expected = quality_weighted_indices([0, 0, 0, 0, 0, 3.5], alpha=2, seed=17)
        self.assertEqual(quality_weighted_indices(iter(scores), alpha=2, seed=17), expected)
        self.assertEqual(sorted(expected), list(range(len(scores))))

    def test_zero_alpha_ignores_scores(self):
        scores = [0, 1, 10, 100, 1e300]
        self.assertEqual(
            quality_weighted_indices(scores, alpha=0, seed=42),
            quality_weighted_indices(reversed(scores), alpha=0, seed=42),
        )

    def test_whitespace_count_matches_split_across_blocks(self):
        count = build_token_counter("whitespace")
        size = 64 * 1024
        for text in (
            "token " * size,
            b"token " * size,
            "a" * (size * 3 + 1),
            "a" * (size - 1) + "\r\nb",
            "a" * size + "\u3000b",
            " " * size + "b",
            "三\u00a0四\t五\n" * size,
        ):
            with self.subTest(length=len(text)):
                self.assertEqual(count(text), len(text.split()))

    def test_invalid_token_counts(self):
        for counts, budget, message in [([], 1, "same length"), ([-1], 1, "non-negative"), ([1], 0, "positive")]:
            with self.subTest(counts=counts, budget=budget), self.assertRaisesRegex(ValueError, message):
                token_budget_shards([{"text": "a"}], counts, budget)

    def test_streamed_manifest_matches_token_boundaries(self):
        rows = [{"body": "a\tb"}, {"body": None}, {"body": "三 四 五"}, {}, {"body": 42}]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "mix.jsonl"
            paths, count, tokens = write_streamed_jsonl_shards(
                iter(rows),
                str(output),
                budget=2,
                text_field="body",
                token_counter=build_token_counter(),
                publish_manifest=True,
            )
            self.assertEqual((count, tokens), (5, 6))
            manifest = json.loads(shard_manifest_path(output).read_text(encoding="utf-8"))
            entries = manifest["shards"]
            self.assertEqual([entry["tokens"] for entry in entries], [2, 3, 1])
            self.assertEqual([entry["rows"] for entry in entries], [2, 1, 2])
            self.assertEqual([str(output.parent / entry["path"]) for entry in entries], paths)
            restored = []
            for entry, path in zip(entries, paths):
                payload = Path(path).read_bytes()
                self.assertEqual(entry["bytes"], len(payload))
                self.assertEqual(entry["sha256"], hashlib.sha256(payload).hexdigest())
                restored.extend(json.loads(line) for line in payload.splitlines())
            self.assertEqual(restored, rows)


if __name__ == "__main__":
    unittest.main()
