import json
import sys
import tempfile
import unittest
from multiprocessing import get_context
from pathlib import Path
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


if __name__ == "__main__":
    unittest.main()
