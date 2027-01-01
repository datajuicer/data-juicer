import json
import sys
import tempfile
import unittest
from contextlib import contextmanager
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from unittest.mock import patch

from loguru import logger
from transformers import BertTokenizer

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class CountTokenTest(DataJuicerTestCaseBase):
    def test_spawned_workers_load_the_tokenizer(self):
        script_dir = Path(__file__).resolve().parents[2] / "tools/postprocess"
        # Spawned workers import count_token by name, so they need this path.
        with patch.object(sys, "path", [str(script_dir), *sys.path]):
            import count_token

            with tempfile.TemporaryDirectory() as tmp:
                vocab = Path(tmp) / "vocab.txt"
                vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\ne\n")
                BertTokenizer(str(vocab)).save_pretrained(tmp)
                data = Path(tmp) / "data.jsonl"
                data.write_text("".join(json.dumps({"text": t}) + "\n" for t in ["a b c", "d e"]))

                messages = []
                sink = logger.add(messages.append, format="{message}")
                try:
                    with patch.object(count_token, "Pool", get_context("spawn").Pool):
                        count_token.main(str(data), tokenizer_method=tmp)
                finally:
                    logger.remove(sink)

        self.assertIn("Total num of tokens: 5\n", messages)

    def test_stream_samples_to_workers(self):
        script_dir = Path(__file__).resolve().parents[2] / "tools/postprocess"
        rows = 128
        first_result = Event()

        with patch.object(sys, "path", [str(script_dir), *sys.path]):
            import count_token

            open_jsonl = count_token.jl.open

            @contextmanager
            def counting_open(path):
                def samples(reader):
                    for i, sample in enumerate(reader):
                        if i == rows // 2 and not first_result.wait(timeout=30):
                            raise AssertionError("input exhausted before consuming any results")
                        yield sample

                with open_jsonl(path) as reader:
                    yield samples(reader)

            def tracked(iterable, *args, **kwargs):
                for item in iterable:
                    first_result.set()
                    yield item

            with tempfile.TemporaryDirectory() as tmp:
                vocab = Path(tmp) / "vocab.txt"
                vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\na\nb\nc\nd\ne\n")
                BertTokenizer(str(vocab)).save_pretrained(tmp)
                data = Path(tmp) / "data.jsonl"
                data.write_text((json.dumps({"text": "a b c d e " * 100}) + "\n") * rows)

                messages = []
                sink = logger.add(messages.append, format="{message}")
                try:
                    with patch.object(count_token, "Pool", get_context("spawn").Pool), patch.object(
                        count_token.jl, "open", counting_open
                    ), patch.object(count_token, "tqdm", tracked):
                        count_token.main(str(data), tokenizer_method=tmp, num_proc=2)
                finally:
                    logger.remove(sink)

        self.assertIn(f"Total num of tokens: {rows * 500}\n", messages)
        self.assertTrue(first_result.is_set())


if __name__ == "__main__":
    unittest.main()
