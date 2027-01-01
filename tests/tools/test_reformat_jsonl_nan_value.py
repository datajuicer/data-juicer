import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from datasets import Dataset

from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


class ReformatJsonlNanValueTest(DataJuicerTestCaseBase):

    def setUp(self):
        super().setUp()
        # tests/run.py exposes tests/tools as "tools" during discovery.
        script = Path(__file__).resolve().parents[2] / 'tools/preprocess/reformat_jsonl_nan_value.py'
        spec = importlib.util.spec_from_file_location('reformat_jsonl_nan_value', script)
        self.tool = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.tool)

    def test_list_fields(self):
        check = self.tool.check_dict_non_nan
        self.assertTrue(check({'images': ['1.jpg', '2.jpg']}))
        self.assertTrue(check({'images': []}))
        self.assertTrue(check({'messages': [{'role': 'user'}, {'role': 'assistant'}]}))
        self.assertFalse(check({'scores': [1.0, float('nan')]}))
        self.assertFalse(check({'images': [None]}))

    def test_features_from_record_with_list_field(self):
        record = {'text': 'a', 'images': ['1.jpg', '2.jpg'], 'score': 1.0}
        with tempfile.TemporaryDirectory() as src_dir:
            Path(src_dir, 'data.jsonl').write_text(json.dumps(record) + '\n', encoding='utf-8')
            features = self.tool.get_non_nan_features(src_dir)
        self.assertIn('images', features)

    def test_features_prefer_record_without_empty_list(self):
        records = [{'text': 'a', 'images': []}, {'text': 'b', 'images': ['3.jpg']}]
        with tempfile.TemporaryDirectory() as src_dir:
            path = Path(src_dir, 'data.jsonl')
            path.write_text(''.join(json.dumps(r) + '\n' for r in records), encoding='utf-8')
            features = self.tool.get_non_nan_features(src_dir)
            self.assertEqual(features, Dataset.from_list(records[1:]).features)
            path.write_text(json.dumps(records[0]) + '\n', encoding='utf-8')
            self.assertIn('images', self.tool.get_non_nan_features(src_dir))


if __name__ == '__main__':
    unittest.main()
