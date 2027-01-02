"""Fixtures shared by the job utility tests."""

from unittest.mock import DEFAULT, patch


def job_logging_hooks():
    """Both unittest and pytest invoke module teardown, even after a test fails."""
    logging_patch = patch.multiple("data_juicer.utils.job.common.logger", add=DEFAULT, remove=DEFAULT)

    def setup():
        logging_patch.start()

    return setup, logging_patch.stop
