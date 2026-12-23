"""configure_logging() — the infrastructure logging setup."""
import logging
import threading

import pytest

from keepclue.infrastructure.logging_config import configure_logging


@pytest.fixture
def logger():
    """The "keepclue" logger without handlers; what configure_logging changes for the whole
    process is put back, since caplog in other tests relies on propagation."""
    logger = logging.getLogger("keepclue")
    saved = (list(logger.handlers), logger.level, logger.propagate, threading.excepthook)
    logger.handlers[:] = []
    try:
        yield logger
    finally:
        logger.handlers[:], logger.propagate, threading.excepthook = saved[0], saved[2], saved[3]
        logger.setLevel(saved[1])


@pytest.mark.parametrize("set_to, level", [(None, logging.INFO), ("DEBUG", logging.DEBUG)])
def test_each_record_is_written_once_at_the_chosen_level(logger, monkeypatch, set_to, level):
    monkeypatch.delenv("KEEPCLUE_LOG_LEVEL", raising=False)
    if set_to:
        monkeypatch.setenv("KEEPCLUE_LOG_LEVEL", set_to)

    configure_logging()
    configure_logging()  # a second call must not add a second handler

    assert len(logger.handlers) == 1 and logger.propagate is False
    assert logger.level == level


def test_a_thread_that_dies_is_logged_with_its_name_and_traceback(logger):
    configure_logging()
    records: list[logging.LogRecord] = []
    handler = logging.Handler()
    handler.emit = records.append
    logger.addHandler(handler)

    def boom():
        raise RuntimeError("boom")

    thread = threading.Thread(target=boom, name="keepclue-embed-test", daemon=True)
    thread.start()
    thread.join(2.0)

    [record] = records
    assert record.levelno == logging.CRITICAL
    assert "keepclue-embed-test" in record.getMessage()
    assert record.exc_info and record.exc_info[0] is RuntimeError
