from __future__ import annotations

from contextlib import contextmanager
import logging


@contextmanager
def capture_app_logger(caplog, level: int, logger_name: str):
    app_logger = logging.getLogger("app")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(level, logger=logger_name)
    try:
        yield
    finally:
        app_logger.removeHandler(caplog.handler)
