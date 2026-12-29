import os
import shutil
import tempfile
import unittest
from datasets import load_dataset
from data_juicer.core import DefaultExecutor, NestedDataset
from data_juicer.config import init_configs
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase

root_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..')
test_yaml_path = os.path.join(root_path,
                              'config',
                              'demo_4_test.yaml')

class DefaultExecutorTest(DataJuicerTestCaseBase):
    test_file = 'text_only_2.3k.jsonl'

    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # test dataset
        download_link = f'http://dail-wlcb.oss-cn-wulanchabu.aliyuncs.com/data_juicer/unittest_data/{cls.test_file}'
        os.system(f'wget {download_link}')

        print(f"CURRENT DIR: {os.getcwd()}")

    @classmethod
    def tearDownClass(cls, hf_model_name=None) -> None:
        # remove test dataset
        os.system(f'rm -f {cls.test_file}')

        super().tearDownClass(hf_model_name)

    def setUp(self) -> None:
        super().setUp()
        # tmp dir
        self.tmp_dir = 'tmp/test_default_executor/'
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        super().tearDown()
        if os.path.exists(self.tmp_dir):
            os.system(f'rm -rf {self.tmp_dir}')

    def test_end2end_execution(self):
        cfg = init_configs(['--config', test_yaml_path])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution')
        executor = DefaultExecutor(cfg)
        executor.run()

        # check result files
        self.assertTrue(os.path.exists(cfg.export_path))

    def test_end2end_execution_skip_export(self):
        cfg = init_configs(['--config', test_yaml_path])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution_skip_export', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution_skip_export')
        executor = DefaultExecutor(cfg)
        executor.run(skip_export=True)

        # check result files
        self.assertFalse(os.path.exists(cfg.export_path))

    def test_end2end_execution_with_existing_dataset(self):
        cfg = init_configs(['--config', test_yaml_path])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution_with_existing_dataset', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution')
        ds = NestedDataset(load_dataset('json', data_files=self.test_file, split='train'))
        # open optional modules
        cfg.open_tracer = False
        cfg.use_checkpoint = True
        cfg.op_fusion = True
        cfg.adaptive_batch_size = True
        cfg.cache_compress = 'gzip'
        executor = DefaultExecutor(cfg)
        executor.run(ds)

        # check result files
        self.assertTrue(os.path.exists(cfg.export_path))
        # check tracer outputs
        self.assertFalse(os.path.exists(os.path.join(cfg.work_dir, 'trace')))
        # check checkpoints
        self.assertTrue(os.path.exists(os.path.join(cfg.work_dir, 'ckpt')))

    def test_sample_data(self):
        ds_length = 6
        cfg = init_configs(['--config', test_yaml_path])
        executor = DefaultExecutor(cfg)
        res_ds = executor.sample_data(sample_ratio=0.5)
        self.assertEqual(len(res_ds) * 2, ds_length)

    def test_sample_data_with_existing_dataset(self):
        cfg = init_configs(['--config', test_yaml_path])
        ds = NestedDataset(load_dataset('json', data_files=self.test_file, split='train'))
        executor = DefaultExecutor(cfg)
        res_ds = executor.sample_data(ds, sample_algo='frequency_specified_field_selector', field_key='id', top_ratio=0.5)
        self.assertEqual(len(res_ds) * 2, len(ds))

    def test_sample_data_with_existing_dataset_topk(self):
        cfg = init_configs(['--config', test_yaml_path])
        ds = NestedDataset(load_dataset('json', data_files=self.test_file, split='train'))
        executor = DefaultExecutor(cfg)
        res_ds = executor.sample_data(ds, sample_algo='topk_specified_field_selector', field_key='id', topk=100)
        self.assertEqual(len(res_ds), 100)

    def test_sample_data_unknow_algo(self):
        cfg = init_configs(['--config', test_yaml_path])
        executor = DefaultExecutor(cfg)
        with self.assertRaises(ValueError):
            executor.sample_data(sample_algo='unknown_algo')


class DefaultExecutorEncryptTest(DataJuicerTestCaseBase):
    """Tests that DefaultExecutor correctly passes encryption params to Exporter."""

    def setUp(self):
        super().setUp()
        self.tmp_dir = tempfile.mkdtemp()
        from cryptography.fernet import Fernet
        self._key = Fernet.generate_key()
        self._key_file = os.path.join(self.tmp_dir, 'enc.key')
        with open(self._key_file, 'wb') as f:
            f.write(self._key)

    def tearDown(self):
        super().tearDown()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)
        os.environ.pop('DJ_ENCRYPTION_KEY', None)

    def _make_cfg(self, extra: dict = None):
        cfg = init_configs(['--config', test_yaml_path])
        cfg.export_path = os.path.join(self.tmp_dir, 'res.jsonl')
        cfg.work_dir = self.tmp_dir
        if extra:
            for k, v in extra.items():
                setattr(cfg, k, v)
        return cfg

    def test_default_executor_no_encrypt_by_default(self):
        """Exporter.encrypt_before_export defaults to False when not set."""
        cfg = self._make_cfg()
        executor = DefaultExecutor(cfg)
        self.assertFalse(executor.exporter.encrypt_before_export)
        self.assertIsNone(executor.exporter._fernet)

    def test_default_executor_passes_encrypt_flag(self):
        """encrypt_before_export=True is forwarded to Exporter._fernet."""
        cfg = self._make_cfg({
            'encrypt_before_export': True,
            'encryption_key_path': self._key_file,
        })
        executor = DefaultExecutor(cfg)
        self.assertTrue(executor.exporter.encrypt_before_export)
        self.assertIsNotNone(executor.exporter._fernet)

    def test_default_executor_encrypt_key_via_env(self):
        """Fernet key from DJ_ENCRYPTION_KEY env var is picked up."""
        os.environ['DJ_ENCRYPTION_KEY'] = self._key.decode()
        cfg = self._make_cfg({'encrypt_before_export': True})
        executor = DefaultExecutor(cfg)
        self.assertIsNotNone(executor.exporter._fernet)


def test_supplied_dataset_runs_checkpointed_filter(tmp_path, monkeypatch):
    import data_juicer as dj
    from data_juicer.ops.filter.text_length_filter import TextLengthFilter

    source = tmp_path / "input.jsonl"
    source.write_text('{"text":"b"}\n{"text":"next"}\n')
    recipe = {
        "job_id": "same-job",
        "work_dir": str(tmp_path / "jobs"),
        "export_path": str(tmp_path / "out.jsonl"),
        "dataset_path": str(source),
        "np": 1,
        "use_checkpoint": True,
        "process": [{"text_length_filter": {"min_len": 3}}],
    }
    assert list(dj.recipe.run(recipe)["text"]) == ["next"]

    calls = []
    run = TextLengthFilter.run

    def track_run(self, **kwargs):
        calls.append(self.min_len)
        return run(self, **kwargs)

    monkeypatch.setattr(TextLengthFilter, "run", track_run)
    assert list(dj.recipe.run(recipe)["text"]) == ["next"]
    assert calls == []

    fresh = NestedDataset.from_dict({"text": ["b", "next"]})
    assert list(dj.recipe.run(recipe, dataset=fresh)["text"]) == ["next"]
    assert calls == [3]

    assert list(dj.recipe.run(recipe)["text"]) == ["next"]
    assert calls == [3]


if __name__ == '__main__':
    unittest.main()
