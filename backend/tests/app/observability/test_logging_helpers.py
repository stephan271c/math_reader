from __future__ import annotations

import logging

import pytest

from tests.app.observability.logging_helpers import capture_app_logger


def test_capture_app_logger_restores_logger_state_after_normal_exit(caplog) -> None:
    app_logger = logging.getLogger("app")
    target_logger = logging.getLogger("app.tests.logging_helpers.normal")
    sentinel_handler = logging.NullHandler()
    original_handlers = list(app_logger.handlers)
    original_propagate = app_logger.propagate
    original_target_level = target_logger.level
    original_capture_level = caplog.handler.level

    try:
        app_logger.handlers[:] = [sentinel_handler]
        app_logger.propagate = True
        target_logger.setLevel(logging.ERROR)

        with capture_app_logger(caplog, logging.INFO, target_logger.name):
            assert app_logger.handlers == [sentinel_handler, caplog.handler]
            assert app_logger.propagate is False
            assert target_logger.level == logging.INFO
            target_logger.info("captured once")

        assert [
            record.message
            for record in caplog.records
            if record.message == "captured once"
        ] == ["captured once"]
        assert app_logger.handlers == [sentinel_handler]
        assert app_logger.propagate is True
        assert target_logger.level == logging.ERROR
        assert caplog.handler.level == original_capture_level
    finally:
        app_logger.handlers[:] = original_handlers
        app_logger.propagate = original_propagate
        target_logger.setLevel(original_target_level)


def test_capture_app_logger_restores_logger_state_after_exception(caplog) -> None:
    app_logger = logging.getLogger("app")
    target_logger = logging.getLogger("app.tests.logging_helpers.exception")
    sentinel_handler = logging.NullHandler()
    original_handlers = list(app_logger.handlers)
    original_propagate = app_logger.propagate
    original_target_level = target_logger.level
    original_capture_level = caplog.handler.level

    try:
        app_logger.handlers[:] = [sentinel_handler]
        app_logger.propagate = True
        target_logger.setLevel(logging.CRITICAL)

        with pytest.raises(RuntimeError, match="capture failed"):
            with capture_app_logger(caplog, logging.WARNING, target_logger.name):
                assert app_logger.handlers == [sentinel_handler, caplog.handler]
                assert app_logger.propagate is False
                assert target_logger.level == logging.WARNING
                raise RuntimeError("capture failed")

        assert app_logger.handlers == [sentinel_handler]
        assert app_logger.propagate is True
        assert target_logger.level == logging.CRITICAL
        assert caplog.handler.level == original_capture_level
    finally:
        app_logger.handlers[:] = original_handlers
        app_logger.propagate = original_propagate
        target_logger.setLevel(original_target_level)
