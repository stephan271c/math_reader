from __future__ import annotations

from contextlib import contextmanager
import logging


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    original_handlers = list(app_logger.handlers)
    original_propagate = app_logger.propagate
    try:
        app_logger.addHandler(caplog.handler)
        app_logger.propagate = False
        with caplog.at_level(level, logger=logger_name):
            yield
    finally:
        app_logger.handlers[:] = original_handlers
        app_logger.propagate = original_propagate
