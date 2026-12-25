import functools
import gc
import os
import shutil
import subprocess
import unittest
from pathlib import Path
from typing import Dict, List

import numpy
from loguru import logger

from data_juicer.core.data import DJDataset, NestedDataset
from data_juicer.utils.lazy_loader import LazyLoader
from data_juicer.utils.model_utils import free_models
from data_juicer.utils.resource_utils import is_cuda_available

transformers = LazyLoader("transformers")

CLEAR_MODEL = False
FROM_FORK = False


class _SkipIfFromFork:
    def __bool__(self):
        return FROM_FORK


_SKIP_IF_FROM_FORK = _SkipIfFromFork()


def TEST_TAG(*tags):
    """Tags for test case.
    Currently, `standalone`, `ray` are supported.
    """

    def decorator(func):
        setattr(func, "__test_tags__", tags)
        return func

    return decorator


def set_clear_model_flag(flag):
    global CLEAR_MODEL
    CLEAR_MODEL = flag
    if CLEAR_MODEL:
        logger.info("CLEAR DOWNLOADED MODELS AFTER UNITTESTS.")
    else:
        logger.info("KEEP DOWNLOADED MODELS AFTER UNITTESTS.")


def set_from_fork_flag(flag):
    global FROM_FORK
    FROM_FORK = flag
    if FROM_FORK:
        logger.info("This unit test is activated from a forked repo.")
    else:
        logger.info("This unit test is activated from a dev branch.")


def skip_if_from_fork(reason):
    """Decorator that skips test if running from a fork, evaluated at runtime."""

    def decorator(func):
        if isinstance(func, type) and issubclass(func, unittest.TestCase):
            func.__unittest_skip__ = _SKIP_IF_FROM_FORK
            func.__unittest_skip_why__ = reason
            return func

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if FROM_FORK:
                raise unittest.SkipTest(reason)
            return func(*args, **kwargs)

        # 保留 __test_tags__ 属性
        if hasattr(func, "__test_tags__"):
            wrapper.__test_tags__ = func.__test_tags__
        return wrapper

    return decorator


class DataJuicerTestCaseBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Set maxDiff for all test cases based on an environment variable
        max_diff = os.getenv("TEST_MAX_DIFF", "None")
        cls.maxDiff = None if max_diff == "None" else int(max_diff)

        import multiprocess

        cls.original_mp_method = multiprocess.get_start_method()
        if is_cuda_available():
            multiprocess.set_start_method("spawn", force=True)

        # clear models in memory
        free_models()

    @classmethod
    def tearDownClass(cls, hf_model_name=None) -> None:
        import multiprocess

        multiprocess.set_start_method(cls.original_mp_method, force=True)

        # clean the huggingface model cache files
        if not CLEAR_MODEL:
            pass
        elif hf_model_name:
            # given the hf model name, remove this model only
            model_dir = os.path.join(transformers.TRANSFORMERS_CACHE, f'models--{hf_model_name.replace("/", "--")}')
            if os.path.exists(model_dir):
                logger.info(f"CLEAN model cache files for {hf_model_name}")
                shutil.rmtree(model_dir)
        else:
            # not given the hf model name, remove the whole TRANSFORMERS_CACHE
            if os.path.exists(transformers.TRANSFORMERS_CACHE):
                logger.info("CLEAN all TRANSFORMERS_CACHE")
                shutil.rmtree(transformers.TRANSFORMERS_CACHE)

    @classmethod
    def _cleanup_ray_data_state(cls):
        """clean up the global states of Ray Data"""
        try:
            # clean up the global contexts of Ray Data
            ray = LazyLoader("ray")

            # reset execution context
            if hasattr(ray.data._internal.execution.streaming_executor, "_execution_context"):
                ray.data._internal.execution.streaming_executor._execution_context = None

            # trigger gc.collect() on all workers in the cluster
            ray._private.internal_api.global_gc()

            # clean up stats manager
            from ray.data._internal.stats import StatsManager

            if hasattr(StatsManager, "_instance"):
                StatsManager._instance = None

        except Exception:
            pass

    def setUp(self):
        logger.info(f">>>>>>>>>> [Start Test]: {self.id()} in {getattr(self, 'current_tag', 'standalone')} mode")

        # start ray
        current_tag = getattr(self, "current_tag", "standalone")
        if current_tag.startswith("ray"):
            ray = LazyLoader("ray")
            if not ray.is_initialized():
                logger.info(f">>>>>>>>>>>>>>>>>>>> [Init Ray]: dj_dist_unittest_{self.id()}")
                ray.init(
                    "auto",
                    ignore_reinit_error=True,
                    namespace=f"dj_dist_unittest_{self.id()}",
                )

            # erase existing resources
            self._cleanup_ray_data_state()
            gc.collect()

    def tearDown(self) -> None:
        # clear models in memory
        free_models()

        current_tag = getattr(self, "current_tag", "standalone")
        if current_tag.startswith("ray"):
            self._cleanup_ray_data_state()
            gc.collect()

    def generate_dataset(self, data) -> DJDataset:
        """Generate dataset for a specific executor.

        Args:
            type (str, optional): "standalone" or "ray".
            Defaults to "standalone".
        """
        current_tag = getattr(self, "current_tag", "standalone")
        if current_tag.startswith("standalone"):
            return NestedDataset.from_list(data)
        elif current_tag.startswith("ray"):
            # Only import Ray when needed
            ray = LazyLoader("ray")
            from data_juicer.core.data.ray_dataset import RayDataset

            dataset = ray.data.from_items(data)
            return RayDataset(dataset)
        else:
            raise ValueError("Unsupported type")

    def run_single_op(self, dataset: DJDataset, op, column_names):
        """Run operator in the specific executor."""
        current_tag = getattr(self, "current_tag", "standalone")
        dataset = dataset.process(op)
        if current_tag.startswith("standalone"):
            dataset = dataset.select_columns(column_names=column_names)
            return dataset.to_list()
        elif current_tag.startswith("ray"):
            dataset = dataset.data.to_pandas().get(column_names)
            if dataset is None:
                return []
            return dataset.to_dict(orient="records")
        else:
            raise ValueError("Unsupported type")

    def assertDatasetEqual(self, first, second):
        def convert_record(rec):
            for key in rec.keys():
                # Convert incomparable `list` to comparable `tuple`
                if isinstance(rec[key], numpy.ndarray) or isinstance(rec[key], list):
                    rec[key] = tuple(rec[key])
            return rec

        first = [convert_record(d) for d in first]
        second = [convert_record(d) for d in second]
        first = sorted(first, key=lambda x: tuple(sorted(x.items())))
        second = sorted(second, key=lambda x: tuple(sorted(x.items())))
        return self.assertEqual(first, second)

    def assertListOfDictEqual(self, first: List[Dict], second: List[Dict], ignore_order=True):
        """Assert two list of dicts are equal"""
        if not ignore_order:
            return self.assertEqual(first, second)
        if len(first) != len(second):
            return False

        def process_list_of_dict(lst):
            return sorted(tuple(d.items()) for d in lst)

        return self.assertEqual(process_list_of_dict(first), process_list_of_dict(second))


_EJ_TEST_DIR = "tests/core/elasticjuicer/"
_EJ_DEPENDENCY_PREFIXES = (
    _EJ_TEST_DIR,
    "data_juicer/core/elasticjuicer/",
    "data_juicer/core/executor/",
    "data_juicer/core/data/",
    ".github/workflows/docker/",
)
_EJ_DEPENDENCY_FILES = {
    ".coveragerc",
    ".github/workflows/unit-test-partial.yml",
    ".github/workflows/unit-test.yml",
    "pyproject.toml",
    "uv.lock",
    "tests/run.py",
    "data_juicer/__init__.py",
    "data_juicer/config/__init__.py",
    "data_juicer/config/config.py",
    "data_juicer/config/config_min.yaml",
    "data_juicer/core/__init__.py",
    "data_juicer/core/ray_exporter.py",
    "data_juicer/ops/__init__.py",
    "data_juicer/ops/base_op.py",
    "data_juicer/ops/load.py",
    "data_juicer/ops/op_fusion.py",
    "data_juicer/utils/ckpt_utils.py",
    "data_juicer/utils/config_utils.py",
    "data_juicer/utils/constant.py",
    "data_juicer/utils/file_utils.py",
    "data_juicer/utils/lazy_loader.py",
    "data_juicer/utils/resource_utils.py",
    "data_juicer/utils/unittest_utils.py",
}


def get_diff_files():
    changed_files = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", "origin/main...HEAD"])
    return [os.fsdecode(path) for path in changed_files.split(b"\0") if path]


def find_corresponding_test_file(file_path):
    test_file = file_path.replace("data_juicer", "tests")
    basename = os.path.basename(test_file)
    dir = os.path.dirname(test_file)
    if not basename.startswith("test_") and basename != "run.py":
        basename = "test_" + basename
    test_file = os.path.join(dir, basename)
    if os.path.exists(test_file):
        return test_file
    else:
        return None


def get_partial_test_cases():
    test_files = {"tests/config/test_config.py"}
    diff_files = get_diff_files()
    if any(path.startswith(_EJ_DEPENDENCY_PREFIXES) or path in _EJ_DEPENDENCY_FILES for path in diff_files):
        # EJ tests share helpers and cover execution paths across multiple modules.
        test_files.update(path.as_posix() for path in Path(_EJ_TEST_DIR).rglob("test_*.py") if path.is_file())

    unmapped = []
    for path in diff_files:
        if path.startswith((_EJ_TEST_DIR, "data_juicer/core/elasticjuicer/")):
            continue
        if not path.startswith(("data_juicer/", "tests/")) or not path.endswith(".py"):
            continue
        if Path(path).name == "__init__.py" or not Path(path).is_file():
            continue
        test_file = find_corresponding_test_file(path)
        if test_file is None:
            unmapped.append(path)
        else:
            test_files.add(test_file)
    if unmapped:
        logger.warning(
            f"Can't find corresponding test files for {len(unmapped)} files: {unmapped}. Will run all test cases."
        )
        return None
    return sorted(test_files)
