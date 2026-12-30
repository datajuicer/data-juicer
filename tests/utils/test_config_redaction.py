"""Credential redaction at configuration and event logging boundaries."""

import io
import json
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from jsonargparse import Namespace
from loguru import logger

from data_juicer.config.config import (
    display_config,
    merge_config,
    validate_config_for_resumption,
)
from data_juicer.core.data.dataset_builder import DatasetBuilder
from data_juicer.core.executor.event_logging_mixin import Event, EventLogger, EventType
from data_juicer.utils.config_utils import redact_sensitive_config


class ConfigRedactionTest(unittest.TestCase):
    def test_nested_configs_preserve_execution_values(self):
        config = {
            "dataset": {
                "configs": [
                    {"path": "s3://bucket/data.lance", "storage_options": {"aws_secret_access_key": "example-a"}},
                    {"catalog_kwargs": {"name": "prod", "credential": "example-b", "s3.access-key-id": "example-c"}},
                ]
            },
            "export_extra_args": {"storage_options": {"accountKey": "example-d", "region": "us-east-1"}},
            "model_params": {"apiKey": "example-e", "max_tokens": 128, "token_budget": 256},
            "tuple": ({"Authorization": "example-f"}, {"hf_token": "example-g"}),
        }
        before = deepcopy(config)
        result = redact_sensitive_config(config)
        self.assertEqual(config, before)
        self.assertEqual(result["dataset"]["configs"][0]["storage_options"]["aws_secret_access_key"], "***")
        self.assertEqual(
            result["dataset"]["configs"][1]["catalog_kwargs"],
            {"name": "prod", "credential": "***", "s3.access-key-id": "***"},
        )
        self.assertEqual(result["export_extra_args"]["storage_options"], {"accountKey": "***", "region": "us-east-1"})
        self.assertEqual(result["model_params"], {"apiKey": "***", "max_tokens": 128, "token_budget": 256})
        self.assertEqual(result["tuple"], ({"Authorization": "***"}, {"hf_token": "***"}))
        self.assertEqual(redact_sensitive_config(result), result)
        self.assertEqual(
            redact_sensitive_config(
                {
                    "connection_string": "example-connection",
                    "clientsecret": "example-client",
                    "sas_key": "example-sas-key",
                    "enable_cache": True,
                }
            ),
            {"connection_string": "***", "clientsecret": "***", "sas_key": "***", "enable_cache": True},
        )

    def test_cloud_storage_credentials(self):
        keys = (
            "OSSAccessKeyId",
            "SASKey",
            "AWSAccountKey",
            "GCSPrivateKey",
            "azure_storage_master_key",
            "azure_storage_sas",
            "azure_sas",
            "aws_server_side_encryption_customer_key",
            "sse_customer_key",
            "aws_sse_c_key",
        )
        public = {"aws_region": "us-east-1", "aws_web_identity_token_file": "/tmp/token", "allow_http": False}
        options = {**dict.fromkeys(keys, "example"), **public}
        config = {"dataset": {"configs": [{"storage_options": options}]}}
        result = redact_sensitive_config(config)
        self.assertEqual(result["dataset"]["configs"][0]["storage_options"], {**dict.fromkeys(keys, "***"), **public})
        self.assertEqual(options, {**dict.fromkeys(keys, "example"), **public})

    def test_oss_signed_query(self):
        self.assertEqual(
            redact_sensitive_config("https://host/blob?OSSAccessKeyId=example&Expires=123&Signature=example"),
            "https://host/blob?OSSAccessKeyId=***&Expires=123&Signature=***",
        )

    def test_uri_userinfo_and_signed_query(self):
        url = (
            "https://user:example-pass@host/bucket/file?version=3&X-Amz-Credential=example-id"
            "&X-Amz-Signature=example-signature&X-Amz-Security-Token=example-session&empty=#anchor"
        )
        expected = (
            "https://***@host/bucket/file?version=3&X-Amz-Credential=***"
            "&X-Amz-Signature=***&X-Amz-Security-Token=***&empty=#anchor"
        )
        self.assertEqual(redact_sensitive_config(url), expected)
        self.assertEqual(
            redact_sensitive_config("https://host/blob?sig=example-sas&sp=r"), "https://host/blob?sig=***&sp=r"
        )
        self.assertEqual(
            redact_sensitive_config("https://host/blob?access%5Ftoken=example-oauth"),
            "https://host/blob?access%5Ftoken=***",
        )
        self.assertEqual(redact_sensitive_config("file:///tmp/a&sig=filename"), "file:///tmp/a&sig=filename")
        self.assertEqual(redact_sensitive_config("mailto:user@example.org"), "mailto:user@example.org")

    def test_display_config_redacts_namespace(self):
        cfg = Namespace(
            dataset={"configs": [{"storage_options": {"access_key": "example-display"}}]},
            export_extra_args={"catalog_kwargs": {"uri": "https://user:example-uri@host/table"}},
            process=[],
        )
        before = deepcopy(cfg.as_dict())
        output = io.StringIO()
        with redirect_stdout(output):
            display_config(cfg)
        self.assertNotIn("example-display", output.getvalue())
        self.assertNotIn("example-uri", output.getvalue())
        self.assertIn("access_key", output.getvalue())
        self.assertIn("***", output.getvalue())
        self.assertEqual(cfg.as_dict(), before)

    def test_dataset_builder_passes_original_credentials_to_loader(self):
        source = {
            "type": "remote",
            "source": "s3",
            "path": "s3://bucket/data.jsonl",
            "aws_secret_access_key": "example-dataset-secret",
        }
        cfg = Namespace(dataset={"configs": [source]})
        before = deepcopy(cfg.as_dict())
        messages = []
        sink = logger.add(lambda message: messages.append(str(message)))
        self.addCleanup(logger.remove, sink)
        builder = DatasetBuilder(cfg)
        self.assertNotIn("example-dataset-secret", "".join(messages))
        self.assertEqual(builder.load_strategies[0].ds_config, source)
        self.assertEqual(cfg.as_dict(), before)

    def test_unsupported_dataset_uri_is_redacted_in_error(self):
        uri = "https://user:example-pass@host/data.jsonl?sig=example-url-signature"
        cfg = Namespace(dataset_path=uri)
        with self.assertRaisesRegex(ValueError, "Unable to load the dataset") as failure:
            DatasetBuilder(cfg)
        message = str(failure.exception)
        self.assertIn("https://***@host/data.jsonl?sig=***", message)
        self.assertNotIn("example-pass", message)
        self.assertNotIn("example-url-signature", message)
        self.assertEqual(cfg.dataset_path, uri)

    @patch("data_juicer.config.config.config_backup")
    @patch("data_juicer.config.config.init_setup_from_cfg", side_effect=lambda cfg: cfg)
    def test_merge_logs_hide_old_and_new_credentials(self, *_):
        cfg = Namespace(
            export_extra_args={"storage_options": {"aws_secret_access_key": "example-old"}},
            process=[{"llm_condition_filter": {"api_key": "example-old-op"}}],
        )
        new = {
            "export_extra_args": {"storage_options": {"aws_secret_access_key": "example-new"}},
            "llm_condition_filter.api_key": "example-new-op",
        }
        messages = []
        sink = logger.add(lambda message: messages.append(str(message)))
        self.addCleanup(logger.remove, sink)
        merged = merge_config(cfg, new)
        for value in ("example-old", "example-new", "example-old-op", "example-new-op"):
            self.assertNotIn(value, "".join(messages))
        self.assertEqual(merged.export_extra_args["storage_options"]["aws_secret_access_key"], "example-new")
        self.assertEqual(merged.process[0]["llm_condition_filter"]["api_key"], "example-new-op")

    def test_resume_comparison_uses_real_values_but_logs_redacted_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "recipe.yaml").write_text("project_name: test\n")
            (root / "cli.yaml").write_text("arguments: ['--config', 'recipe.yaml']\n")
            cfg = Namespace(config=[str(root / "recipe.yaml")])
            messages = []
            sink = logger.add(lambda message: messages.append(str(message)))
            self.addCleanup(logger.remove, sink)
            saved = {"export_extra_args": {"storage_options": {"token": "example-resume-old"}}}
            current = {"export_extra_args": {"storage_options": {"token": "example-resume-new"}}}
            with patch("data_juicer.config.config._parse_cli_to_config", side_effect=[saved, current]):
                self.assertFalse(validate_config_for_resumption(cfg, tmp, original_args=[]))
            self.assertFalse(cfg._same_yaml_config)
            self.assertNotIn("example-resume-old", "".join(messages))
            self.assertNotIn("example-resume-new", "".join(messages))
            self.assertIn("export_extra_args", "".join(messages))

    def test_event_logging_preserves_original_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = EventLogger(tmp, job_id="test")
            config = {"dataset": {"storage_options": {"secret": "example-event"}}}
            event = Event(
                EventType.JOB_START,
                time.time(),
                "Input https://host/file?sig=example-url",
                config=config,
                metadata={"config_summary": config},
                op_args={"api_key": "example-op", "max_tokens": 16},
            )
            events.log_event(event)
            record = json.loads(events.jsonl_file.read_text())
            for value in ("example-event", "example-url", "example-op"):
                self.assertNotIn(value, str(record))
                self.assertNotIn(value, str(events.events[0]))
            self.assertEqual(record["job_id"], "test")
            self.assertEqual(record["op_args"]["max_tokens"], 16)
            self.assertEqual(record["config"]["dataset"]["storage_options"]["secret"], "***")
            self.assertEqual(record["metadata"]["config_summary"]["dataset"]["storage_options"]["secret"], "***")
            self.assertEqual(config["dataset"]["storage_options"]["secret"], "example-event")
            self.assertEqual(event.op_args["api_key"], "example-op")


if __name__ == "__main__":
    unittest.main()
