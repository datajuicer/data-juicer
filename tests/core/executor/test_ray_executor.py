import json
import os
import shutil
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch, MagicMock
from jsonargparse import Namespace
from data_juicer.core.executor.event_logging_mixin import EventLogger
from data_juicer.core.executor.ray_executor import RayExecutor
from data_juicer.config import init_configs
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase, TEST_TAG


class RayTerminalEventTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.executor = RayExecutor.__new__(RayExecutor)
        self.executor.work_dir = temp.name
        self.executor.executor_type = "ray"
        self.executor.event_logger = EventLogger(temp.name, job_id="terminal-test")
        self.executor.cfg = SimpleNamespace(export_path="out.parquet")

    def test_failure_event_preserves_exception_type_and_propagates_error(self):
        error = ValueError("processing failed")
        with patch.object(self.executor, "_run_pipeline", side_effect=error), self.assertRaises(ValueError) as raised:
            self.executor.run()
        self.assertIs(raised.exception, error)
        with self.executor.event_logger.jsonl_file.open() as events:
            [event] = [json.loads(line) for line in events]
        self.assertEqual(event["event_type"], "job_failed")
        self.assertEqual(event["error_message"], "processing failed")
        self.assertEqual(event["metadata"]["error_type"], "ValueError")
        self.assertGreaterEqual(event["duration"], 0)

    def test_logging_failure_does_not_replace_the_pipeline_exception(self):
        error = ValueError("processing failed")
        with (
            patch.object(self.executor, "_run_pipeline", side_effect=error),
            patch.object(self.executor.event_logger, "log_event", side_effect=OSError("cannot write events")),
            self.assertRaises(ValueError) as raised,
        ):
            self.executor.run()
        self.assertIs(raised.exception, error)

    def test_api_skip_export_does_not_claim_an_output(self):
        dataset = object()
        with patch.object(self.executor, "_run_pipeline", return_value=dataset):
            self.assertIs(self.executor.run(skip_export=True), dataset)
        with self.executor.event_logger.jsonl_file.open() as events:
            [event] = [json.loads(line) for line in events]
        self.assertEqual(event["event_type"], "job_complete")
        self.assertNotIn("output_path", event["metadata"])

    def test_tracer_failure_is_the_only_terminal_event(self):
        executor = self.executor
        executor.cfg.process = []
        executor.cfg.strict_preflight = False
        executor.cfg.op_fusion = False
        executor.pipeline_dag = None
        executor.datasetbuilder = MagicMock()
        executor.exporter = MagicMock()
        executor.tracer = MagicMock()
        executor.op_env_manager = None
        executor.tmp_dir = os.path.join(executor.work_dir, "temp")
        with (
            patch.object(executor, "_initialize_dag_execution"),
            patch("data_juicer.core.executor.ray_executor.ray") as ray,
            self.assertRaisesRegex(RuntimeError, "tracer failed"),
        ):
            ray.get.side_effect = RuntimeError("tracer failed")
            executor.run()
        executor.exporter.export.assert_called_once()
        with executor.event_logger.jsonl_file.open() as events:
            event_types = [json.loads(line)["event_type"] for line in events]
        self.assertEqual(event_types, ["job_start", "job_failed"])


class RayExecutorTest(DataJuicerTestCaseBase):
    root_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..')

    def setUp(self) -> None:
        super().setUp()
        # tmp dir
        self.tmp_dir = os.path.join(self.root_path, 'tmp/test_ray_executor/')
        os.makedirs(self.tmp_dir, exist_ok=True)

    def tearDown(self) -> None:
        super().tearDown()
        if os.path.exists(self.tmp_dir):
            os.system(f'rm -rf {self.tmp_dir}')

    @TEST_TAG('ray')
    def test_end2end_execution(self):
        cfg = init_configs(['--config', os.path.join(self.root_path, 'demos/process_on_ray/configs/demo-new-config.yaml')])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution')
        executor = RayExecutor(cfg)
        executor.run()

        # check result files
        self.assertTrue(os.path.exists(cfg.export_path))

    @TEST_TAG('ray')
    def test_end2end_execution_skip_export(self):
        cfg = init_configs(
            ['--config', os.path.join(self.root_path, 'demos/process_on_ray/configs/demo-new-config.yaml')])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution_skip_export', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution_skip_export')
        executor = RayExecutor(cfg)
        executor.run(skip_export=True)

        # check result files
        self.assertFalse(os.path.exists(cfg.export_path))

    @TEST_TAG('ray')
    def test_end2end_execution_op_fusion(self):
        cfg = init_configs(['--config', os.path.join(self.root_path, 'demos/process_on_ray/configs/demo-new-config.yaml')])
        cfg.export_path = os.path.join(self.tmp_dir, 'test_end2end_execution_op_fusion', 'res.jsonl')
        cfg.work_dir = os.path.join(self.tmp_dir, 'test_end2end_execution_op_fusion')
        cfg.op_fusion = True
        executor = RayExecutor(cfg)
        executor.run()

        # check result files
        self.assertTrue(os.path.exists(cfg.export_path))


class RayExecutorEncryptTest(DataJuicerTestCaseBase):
    """Tests that RayExecutor correctly passes encryption params to RayExporter.

    RayExecutor.__init__ imports Ray and starts a cluster, so we mock
    the RayExporter constructor to inspect the forwarded arguments without
    needing a live Ray environment.
    """

    root_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', '..', '..')
    _demo_cfg = os.path.join(root_path, 'demos/process_on_ray/configs/demo-new-config.yaml')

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
        cfg = init_configs(['--config', self._demo_cfg])
        cfg.export_path = os.path.join(self.tmp_dir, 'res.jsonl')
        cfg.work_dir = self.tmp_dir
        if extra:
            for k, v in extra.items():
                setattr(cfg, k, v)
        return cfg

    def _build_executor_no_ray(self, cfg):
        """Construct RayExecutor while bypassing Ray initialisation."""
        from data_juicer.core.ray_exporter import RayExporter
        captured = {}
        original_init = RayExporter.__init__

        def _capturing_init(self_inner, *args, **kwargs):
            captured['encrypt_before_export'] = kwargs.get('encrypt_before_export', False)
            captured['encryption_key_path'] = kwargs.get('encryption_key_path', None)
            original_init(self_inner, *args, **kwargs)

        # Mock Ray so we never need a live cluster:
        #   - initialize_ray: skip cluster connection
        #   - ray.get_runtime_context().get_job_id(): used to build tmp_dir
        mock_ctx = MagicMock()
        mock_ctx.get_job_id.return_value = 'test_job'

        # patch.object on the actual class so all import aliases are covered
        with patch('data_juicer.core.executor.ray_executor.ray') as mock_ray, \
             patch('data_juicer.utils.ray_utils.initialize_ray'), \
             patch.object(RayExporter, '__init__', _capturing_init):
            mock_ray.get_runtime_context.return_value = mock_ctx
            try:
                RayExecutor.__init__(RayExecutor.__new__(RayExecutor), cfg)
            except Exception:
                pass  # Ray may fail to init; we only care about exporter args
        return captured

    @TEST_TAG('ray')
    def test_ray_executor_no_encrypt_by_default(self):
        """RayExecutor passes encrypt_before_export=False by default."""
        cfg = self._make_cfg()
        captured = self._build_executor_no_ray(cfg)
        self.assertFalse(captured.get('encrypt_before_export', False))

    @TEST_TAG('ray')
    def test_ray_executor_passes_encrypt_flag(self):
        """RayExecutor forwards encrypt_before_export=True to RayExporter."""
        cfg = self._make_cfg({
            'encrypt_before_export': True,
            'encryption_key_path': self._key_file,
        })
        captured = self._build_executor_no_ray(cfg)
        self.assertTrue(captured.get('encrypt_before_export', False))

    @TEST_TAG('ray')
    def test_ray_executor_passes_key_path(self):
        """RayExecutor forwards encryption_key_path to RayExporter."""
        cfg = self._make_cfg({
            'encrypt_before_export': True,
            'encryption_key_path': self._key_file,
        })
        captured = self._build_executor_no_ray(cfg)
        self.assertEqual(captured.get('encryption_key_path'), self._key_file)


class RayExecutorExportAwsCredentialsTest(unittest.TestCase):
    """Tests that RayExecutor extracts export_aws_credentials for both dict and Namespace configs."""

    _UNSET = object()
    _AWS_FIELDS = (
        'aws_access_key_id',
        'aws_secret_access_key',
        'aws_session_token',
        'aws_region',
        'endpoint_url',
    )
    _FULL_CREDS = {
        'aws_access_key_id': 'test-access-key',
        'aws_secret_access_key': 'test-secret-key',
        'aws_session_token': 'test-session-token',
        'aws_region': 'us-west-2',
        'endpoint_url': 'http://localhost:9000',
    }

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work_dir = temp.name

    def _make_cfg(self, **overrides):
        values = {
            'work_dir': self.work_dir,
            'export_path': 's3://my-bucket/output.jsonl',
            'export_type': None,
            'export_shard_size': 0,
            'keep_stats_in_res_ds': False,
            'keep_hashes_in_res_ds': False,
            'encrypt_before_export': False,
            'encryption_key_path': None,
            'export_extra_args': {},
            'export_aws_credentials': None,
            'event_logging': {'enabled': False},
            'open_tracer': False,
            'min_common_dep_num_to_combine': -1,
        }
        values.update(overrides)
        cfg = Namespace()
        for key, value in values.items():
            if value is not self._UNSET:
                setattr(cfg, key, value)
        return cfg

    def _build_and_capture_exporter_kwargs(self, cfg):
        mock_ctx = MagicMock()
        mock_ctx.get_job_id.return_value = 'test-job'
        with (
            patch('data_juicer.core.executor.ray_executor.ray') as mock_ray,
            patch('data_juicer.utils.ray_utils.initialize_ray'),
            patch('data_juicer.core.executor.ray_executor.DatasetBuilder'),
            patch('data_juicer.core.executor.ray_executor.RayExporter') as mock_exporter,
        ):
            mock_ray.get_runtime_context.return_value = mock_ctx
            RayExecutor(cfg)
        mock_exporter.assert_called_once()
        return mock_exporter.call_args.kwargs

    def test_s3_export_credentials_from_dict(self):
        creds = dict(self._FULL_CREDS, unrelated_key='ignored')
        cfg = self._make_cfg(export_aws_credentials=creds)
        kwargs = self._build_and_capture_exporter_kwargs(cfg)
        for field, value in self._FULL_CREDS.items():
            self.assertEqual(kwargs[field], value)
        self.assertNotIn('unrelated_key', kwargs)

    def test_s3_export_credentials_from_namespace(self):
        creds = Namespace(**self._FULL_CREDS, unrelated_key='ignored')
        cfg = self._make_cfg(export_path='S3://my-bucket/output.jsonl', export_aws_credentials=creds)
        kwargs = self._build_and_capture_exporter_kwargs(cfg)
        for field, value in self._FULL_CREDS.items():
            self.assertEqual(kwargs[field], value)
        self.assertNotIn('unrelated_key', kwargs)

    def test_s3_export_credentials_partial_ignores_none(self):
        for creds in (
            {
                'aws_access_key_id': 'test-access-key',
                'aws_secret_access_key': None,
                'endpoint_url': None,
            },
            Namespace(
                aws_access_key_id='test-access-key',
                aws_secret_access_key=None,
                endpoint_url=None,
            ),
        ):
            with self.subTest(creds_type=type(creds).__name__):
                cfg = self._make_cfg(
                    export_extra_args={'endpoint_url': 'http://existing:9000', 'aws_region': 'eu-west-1'},
                    export_aws_credentials=creds,
                )
                kwargs = self._build_and_capture_exporter_kwargs(cfg)
                self.assertEqual(kwargs['aws_access_key_id'], 'test-access-key')
                self.assertEqual(kwargs['endpoint_url'], 'http://existing:9000')
                self.assertEqual(kwargs['aws_region'], 'eu-west-1')
                self.assertNotIn('aws_secret_access_key', kwargs)
                self.assertNotIn('aws_session_token', kwargs)

    def test_s3_export_credentials_none_and_unset(self):
        for creds in (None, self._UNSET):
            with self.subTest(creds=creds):
                cfg = self._make_cfg(export_aws_credentials=creds)
                kwargs = self._build_and_capture_exporter_kwargs(cfg)
                for field in self._AWS_FIELDS:
                    self.assertNotIn(field, kwargs)

    def test_export_extra_args_none_namespace_and_no_mutation(self):
        extra_dict = {'custom_arg': 'from-dict'}
        cfg_dict = self._make_cfg(export_extra_args=extra_dict, export_aws_credentials=self._FULL_CREDS)
        kwargs_dict = self._build_and_capture_exporter_kwargs(cfg_dict)
        self.assertEqual(kwargs_dict['custom_arg'], 'from-dict')
        self.assertEqual(kwargs_dict['aws_access_key_id'], 'test-access-key')
        self.assertEqual(extra_dict, {'custom_arg': 'from-dict'})

        cfg_none = self._make_cfg(export_extra_args=None, export_aws_credentials=self._FULL_CREDS)
        kwargs_none = self._build_and_capture_exporter_kwargs(cfg_none)
        self.assertEqual(kwargs_none['aws_access_key_id'], 'test-access-key')

        extra_ns = Namespace(custom_arg='from-ns')
        cfg_ns = self._make_cfg(export_extra_args=extra_ns, export_aws_credentials=Namespace(**self._FULL_CREDS))
        kwargs_ns = self._build_and_capture_exporter_kwargs(cfg_ns)
        self.assertEqual(kwargs_ns['custom_arg'], 'from-ns')
        self.assertEqual(kwargs_ns['aws_access_key_id'], 'test-access-key')
        self.assertEqual(extra_ns.as_dict(), {'custom_arg': 'from-ns'})

    def test_non_s3_export_path_does_not_copy_credentials(self):
        local_path = os.path.join(self.work_dir, 'res.jsonl')
        for export_path in (local_path, 'hdfs://namenode/out.jsonl'):
            for creds in (self._FULL_CREDS, Namespace(**self._FULL_CREDS)):
                with self.subTest(export_path=export_path, creds_type=type(creds).__name__):
                    cfg = self._make_cfg(export_path=export_path, export_aws_credentials=creds)
                    kwargs = self._build_and_capture_exporter_kwargs(cfg)
                    for field in self._AWS_FIELDS:
                        self.assertNotIn(field, kwargs)


if __name__ == '__main__':
    unittest.main()
