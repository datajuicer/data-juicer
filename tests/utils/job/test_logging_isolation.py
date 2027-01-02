from unittest.mock import Mock

from data_juicer.utils.job.common import logger

from . import test_common, test_monitor, test_stopper


def test_job_modules_restore_logging_between_runs():
    original = (logger.add, logger.remove)
    for module in (test_common, test_monitor, test_stopper):
        module.setUpModule()
        try:
            assert isinstance(logger.add, Mock)
            assert isinstance(logger.remove, Mock)
        finally:
            module.tearDownModule()
        assert (logger.add, logger.remove) == original
