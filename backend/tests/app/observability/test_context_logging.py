from __future__ import annotations

import logging
from io import StringIO
from uuid import uuid4

from app.core.config import Settings
from app.observability.context import (
    bind_correlation_context,
    get_correlation_context,
)
from app.observability.logging import _HANDLER_MARKER, configure_logging


def test_correlation_context_binds_and_resets() -> None:
    document_id = uuid4()

    with bind_correlation_context(
        request_id="req_context",
        document_id=document_id,
        pipeline_phase="ocr",
    ):
        assert get_correlation_context() == {
            "request_id": "req_context",
            "document_id": document_id,
            "pipeline_phase": "ocr",
        }

    assert get_correlation_context() == {}


def test_correlation_fields_are_attached_to_log_records(caplog) -> None:
    configure_logging(Settings(_env_file=None))
    app_logger = logging.getLogger("app")
    logger = logging.getLogger("app.observability.context")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=logger.name)

    try:
        with bind_correlation_context(request_id="req_log", thread_id=uuid4()):
            logger.info("context-aware log")
    finally:
        app_logger.removeHandler(caplog.handler)

    record = next(
        record for record in caplog.records if record.message == "context-aware log"
    )
    assert record.request_id == "req_log"
    assert record.thread_id is not None
    assert record.correlation_context["request_id"] == "req_log"


def test_configure_logging_allows_external_request_id_extra(caplog) -> None:
    configure_logging(Settings(_env_file=None))
    logger = logging.getLogger("external")
    caplog.set_level(logging.WARNING, logger=logger.name)

    logger.warning("external warning", extra={"request_id": "req_external"})

    record = next(
        record for record in caplog.records if record.message == "external warning"
    )
    assert record.request_id == "req_external"


def test_configure_logging_formats_app_logs_with_existing_root_handler() -> None:
    root_logger = logging.getLogger()
    app_logger = logging.getLogger("app")
    original_root_level = root_logger.level
    original_app_level = app_logger.level
    original_app_propagate = app_logger.propagate
    original_root_handlers = list(root_logger.handlers)
    original_app_handlers = list(app_logger.handlers)
    original_handler_state = {
        handler: (
            handler.level,
            handler.formatter,
            list(handler.filters),
            handler.stream if isinstance(handler, logging.StreamHandler) else None,
        )
        for handler in [*original_root_handlers, *original_app_handlers]
    }
    root_output = StringIO()
    preexisting_handler = logging.StreamHandler(root_output)
    preexisting_handler.setLevel(logging.DEBUG)
    root_logger.addHandler(preexisting_handler)
    root_logger.setLevel(logging.WARNING)

    try:
        configure_logging(Settings(_env_file=None, log_level="DEBUG"))
        owned_handlers = [
            handler
            for handler in app_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        assert len(owned_handlers) == 1
        assert not any(
            getattr(handler, _HANDLER_MARKER, False) for handler in root_logger.handlers
        )
        owned_handler = owned_handlers[0]
        assert owned_handler.level == logging.DEBUG
        assert app_logger.level == logging.DEBUG
        assert app_logger.propagate is False

        output = StringIO()
        assert isinstance(owned_handler, logging.StreamHandler)
        owned_handler.setStream(output)
        logger = logging.getLogger("app.observability.logging_test")

        with bind_correlation_context(
            request_id="req_preexisting",
            pipeline_phase="logging",
        ):
            logger.debug("debug with context")

        rendered = output.getvalue()
        assert "DEBUG [app.observability.logging_test] debug with context" in rendered
        assert "request_id=req_preexisting" in rendered
        assert "pipeline_phase=logging" in rendered
        assert root_output.getvalue() == ""
    finally:
        for handler in list(root_logger.handlers):
            if handler not in original_root_handlers:
                root_logger.removeHandler(handler)
                handler.close()
        for handler in list(app_logger.handlers):
            if handler not in original_app_handlers:
                app_logger.removeHandler(handler)
                handler.close()
        for handler in original_root_handlers:
            if handler not in root_logger.handlers:
                root_logger.addHandler(handler)
        for handler in original_app_handlers:
            if handler not in app_logger.handlers:
                app_logger.addHandler(handler)
        for handler in [*original_root_handlers, *original_app_handlers]:
            level, formatter, filters, stream = original_handler_state[handler]
            handler.setLevel(level)
            handler.setFormatter(formatter)
            handler.filters[:] = filters
            if stream is not None and isinstance(handler, logging.StreamHandler):
                handler.setStream(stream)
        root_logger.handlers[:] = original_root_handlers
        app_logger.handlers[:] = original_app_handlers
        root_logger.setLevel(original_root_level)
        app_logger.setLevel(original_app_level)
        app_logger.propagate = original_app_propagate
