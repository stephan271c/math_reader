from __future__ import annotations

from io import StringIO
import logging
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.observability.logging import (
    DEV_LOG_COMPONENT_ENV,
    DEV_RUN_ID_ENV,
    _HANDLER_MARKER,
    configure_logging,
)


def test_first_party_logs_render_correlation_once() -> None:
    configure_logging(Settings(_env_file=None, log_level="INFO"))
    app_logger = logging.getLogger("app")
    handler = next(
        handler
        for handler in app_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    )
    assert isinstance(handler, logging.StreamHandler)
    original_stream = handler.stream
    output = StringIO()
    handler.setStream(output)
    document_id = uuid4()

    try:
        logging.getLogger("app.pipeline").info(
            "pipeline diagnostic",
            extra={
                "request_id": "req_log",
                "document_id": document_id,
                "pipeline_phase": "ocr",
            },
        )
        logging.getLogger("doc_processing.extraction").info(
            "extraction diagnostic",
            extra={"request_id": "req_log"},
        )
    finally:
        handler.setStream(original_stream)

    rendered = output.getvalue()
    assert rendered.count("pipeline diagnostic") == 1
    assert rendered.count("extraction diagnostic") == 1
    assert "request_id=req_log" in rendered
    assert f"document_id={document_id}" in rendered
    assert "pipeline_phase=ocr" in rendered


def test_configure_logging_is_idempotent() -> None:
    configure_logging(Settings(_env_file=None))
    configure_logging(Settings(_env_file=None))

    app_handlers = [
        handler
        for handler in logging.getLogger("app").handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    processing_handlers = [
        handler
        for handler in logging.getLogger("doc_processing").handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    assert len(app_handlers) == 1
    assert processing_handlers == app_handlers


def test_first_party_logs_render_validated_process_run_context() -> None:
    run_id = "20260826T120000.000000Z-0123456789abcdef0123456789abcdef"
    configure_logging(
        Settings(_env_file=None),
        environ={
            DEV_RUN_ID_ENV: run_id,
            DEV_LOG_COMPONENT_ENV: "backend",
        },
    )
    app_logger = logging.getLogger("app")
    handler = next(
        handler
        for handler in app_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    )
    assert isinstance(handler, logging.StreamHandler)
    original_stream = handler.stream
    output = StringIO()
    handler.setStream(output)

    try:
        logging.getLogger("app.backend").info("backend diagnostic")
        configure_logging(
            Settings(_env_file=None),
            environ={
                DEV_RUN_ID_ENV: run_id,
                DEV_LOG_COMPONENT_ENV: "celery-worker",
            },
        )
        logging.getLogger("app.worker").info("worker diagnostic")
    finally:
        handler.setStream(original_stream)

    rendered = output.getvalue()
    assert rendered.count(f"run_id={run_id}") == 2
    assert "component=backend" in rendered
    assert "component=celery-worker" in rendered


@pytest.mark.parametrize(
    ("run_id", "component"),
    [
        ("../../unsafe", "backend"),
        (
            "20260826T120000.000000Z-0123456789abcdef0123456789abcdef",
            "arbitrary-component",
        ),
    ],
)
def test_invalid_process_log_context_is_not_rendered(
    run_id: str,
    component: str,
) -> None:
    configure_logging(
        Settings(_env_file=None),
        environ={DEV_RUN_ID_ENV: run_id, DEV_LOG_COMPONENT_ENV: component},
    )
    handler = next(
        handler
        for handler in logging.getLogger("app").handlers
        if getattr(handler, _HANDLER_MARKER, False)
    )
    assert isinstance(handler, logging.StreamHandler)
    original_stream = handler.stream
    output = StringIO()
    handler.setStream(output)
    try:
        logging.getLogger("app.context").info("safe diagnostic")
    finally:
        handler.setStream(original_stream)

    rendered = output.getvalue()
    assert "run_id=" not in rendered
    assert "component=" not in rendered


@pytest.mark.parametrize("log_level", ["VERBOSE", "10"])
def test_configure_logging_rejects_unknown_log_level(log_level: str) -> None:
    with pytest.raises(ValueError, match="Unsupported configured log level"):
        configure_logging(Settings(_env_file=None, log_level=log_level))
