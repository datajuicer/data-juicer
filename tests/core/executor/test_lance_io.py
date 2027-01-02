import importlib.util
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import yaml

from data_juicer.config import init_configs
from data_juicer.core import DefaultExecutor
from data_juicer.utils.unittest_utils import DataJuicerTestCaseBase


@unittest.skipUnless(importlib.util.find_spec("lance"), "requires pylance")
class LanceExecutorTest(DataJuicerTestCaseBase):
    def test_lance_pipeline(self):
        import lance

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = str(root / "source.lance")
            out = str(root / "result.lance")
            table = pa.table(
                {
                    "text": ["  Alpha ", None, " β "],
                    "images": [b"\xff", b"drop", b"\x00"],
                    "embedding": pa.array([[i] * 128 for i in range(3)], type=pa.list_(pa.float32(), 128)),
                    "annotation": [{"tags": [i]} for i in range(3)],
                }
            )
            lance.write_dataset(table, source)
            expected = table.take([0, 2]).set_column(0, "text", pa.array(["Alpha", "β"]))
            for version, options in enumerate(
                (
                    {"dataset_path": source},
                    {
                        "dataset": {"configs": [{"type": "lance", "path": source, "version": 1, "batch_size": 2}]},
                        "export_type": "lance",
                        "export_extra_args": {"mode": "append"},
                    },
                ),
                1,
            ):
                recipe = root / f"run{version}.yaml"
                process = [{"whitespace_normalization_mapper": {}}]
                artifacts = [{"kind": "output", "path": out}]
                if version == 2:
                    process.append({"text_length_filter": {"min_len": 1}})
                    artifacts.append({"kind": "statistics", "path": str(root / "result_stats.jsonl")})
                config = dict(
                    options,
                    export_path=out,
                    work_dir=str(root / f"job{version}"),
                    np=1,
                    use_cache=False,
                    use_checkpoint=False,
                    open_monitor=False,
                    process=process,
                )
                recipe.write_text(yaml.safe_dump(config))
                cfg = init_configs(["--config", str(recipe)], load_configs_only=True)
                executor = DefaultExecutor(cfg)
                result = executor.run()
                self.assertEqual(executor.exporter.artifacts, artifacts)
                self.assertEqual(len(result), 2)
                written = lance.dataset(out)
                self.assertEqual(written.version, version)
                self.assertTrue(written.to_table().equals(pa.concat_tables([expected] * version)))
