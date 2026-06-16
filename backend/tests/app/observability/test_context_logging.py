from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
import logging
from io import StringIO
from uuid import uuid4

import pytest

from app.core.config import Settings
from app.observability.logging import _HANDLER_MARKER, configure_logging


@contextmanager
def _registered_log_level(level: int, name: str) -> Iterator[None]:
    original_name_to_level = logging._nameToLevel.copy()
    original_level_to_name = logging._levelToName.copy()
    try:
        logging.addLevelName(level, name)
        yield
    finally:
        logging._nameToLevel.clear()
        logging._nameToLevel.update(original_name_to_level)
        logging._levelToName.clear()
        logging._levelToName.update(original_level_to_name)


def test_correlation_fields_are_attached_from_explicit_log_extra(caplog) -> None:
    configure_logging(Settings(_env_file=None))
    app_logger = logging.getLogger("app")
    logger = logging.getLogger("app.observability.explicit")
    app_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=logger.name)
    thread_id = uuid4()

    try:
        logger.info(
            "context-aware log",
            extra={"request_id": "req_log", "thread_id": thread_id},
        )
    finally:
        app_logger.removeHandler(caplog.handler)

    record = next(
        record for record in caplog.records if record.message == "context-aware log"
    )
    assert record.request_id == "req_log"
    assert record.thread_id == thread_id
    assert record.correlation_context["request_id"] == "req_log"


def test_doc_processing_correlation_fields_are_attached_to_log_records(caplog) -> None:
    configure_logging(Settings(_env_file=None))
    doc_processing_logger = logging.getLogger("doc_processing")
    logger = logging.getLogger("doc_processing.llm_io.litellm_client")
    doc_processing_logger.addHandler(caplog.handler)
    caplog.set_level(logging.INFO, logger=logger.name)

    try:
        logger.info(
            "doc processing context-aware log",
            extra={
                "request_id": "req_doc_processing",
                "pipeline_phase": "statement_extraction",
            },
        )
    finally:
        doc_processing_logger.removeHandler(caplog.handler)

    record = next(
        record
        for record in caplog.records
        if record.message == "doc processing context-aware log"
    )
    assert record.request_id == "req_doc_processing"
    assert record.pipeline_phase == "statement_extraction"
    assert record.correlation_context["request_id"] == "req_doc_processing"


def test_configure_logging_allows_external_request_id_extra(caplog) -> None:
    configure_logging(Settings(_env_file=None))
    logger = logging.getLogger("external")
    caplog.set_level(logging.WARNING, logger=logger.name)

    logger.warning("external warning", extra={"request_id": "req_external"})

    record = next(
        record for record in caplog.records if record.message == "external warning"
    )
    assert record.request_id == "req_external"


@pytest.mark.parametrize("log_level", ["VERBOSE", "10"])
def test_configure_logging_rejects_unknown_log_level(log_level: str) -> None:
    with pytest.raises(
        ValueError,
        match=f"Unsupported configured log level {log_level!r}",
    ):
        configure_logging(Settings(_env_file=None, log_level=log_level))


def test_configure_logging_rejects_custom_registered_log_level() -> None:
    with _registered_log_level(15, "VERBOSE"):
        with pytest.raises(
            ValueError,
            match="Unsupported configured log level 'VERBOSE'",
        ):
            configure_logging(Settings(_env_file=None, log_level="VERBOSE"))


@pytest.mark.parametrize("log_level", ["DEBUG", "debug"])
def test_configure_logging_accepts_debug_case_insensitively(log_level: str) -> None:
    app_logger = logging.getLogger("app")
    doc_processing_logger = logging.getLogger("doc_processing")
    original_app_level = app_logger.level
    original_doc_processing_level = doc_processing_logger.level
    original_app_propagate = app_logger.propagate
    original_doc_processing_propagate = doc_processing_logger.propagate
    original_app_handlers = list(app_logger.handlers)
    original_doc_processing_handlers = list(doc_processing_logger.handlers)

    try:
        configure_logging(Settings(_env_file=None, log_level=log_level))

        app_owned_handlers = [
            handler
            for handler in app_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        doc_processing_owned_handlers = [
            handler
            for handler in doc_processing_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        assert app_logger.level == logging.DEBUG
        assert doc_processing_logger.level == logging.DEBUG
        assert len(app_owned_handlers) == 1
        assert len(doc_processing_owned_handlers) == 1
        assert app_owned_handlers[0] is doc_processing_owned_handlers[0]
        assert app_owned_handlers[0].level == logging.DEBUG
    finally:
        closed_handlers: set[logging.Handler] = set()
        for logger, original_handlers in (
            (app_logger, original_app_handlers),
            (doc_processing_logger, original_doc_processing_handlers),
        ):
            for handler in list(logger.handlers):
                if handler not in original_handlers:
                    logger.removeHandler(handler)
                    if handler not in closed_handlers:
                        handler.close()
                        closed_handlers.add(handler)
            logger.handlers[:] = original_handlers
        app_logger.setLevel(original_app_level)
        doc_processing_logger.setLevel(original_doc_processing_level)
        app_logger.propagate = original_app_propagate
        doc_processing_logger.propagate = original_doc_processing_propagate


def test_configure_logging_formats_app_logs_with_existing_root_handler() -> None:
    root_logger = logging.getLogger()
    app_logger = logging.getLogger("app")
    doc_processing_logger = logging.getLogger("doc_processing")
    original_root_level = root_logger.level
    original_app_level = app_logger.level
    original_app_propagate = app_logger.propagate
    original_doc_processing_level = doc_processing_logger.level
    original_doc_processing_propagate = doc_processing_logger.propagate
    original_root_handlers = list(root_logger.handlers)
    original_app_handlers = list(app_logger.handlers)
    original_doc_processing_handlers = list(doc_processing_logger.handlers)
    original_handler_state = {
        handler: (
            handler.level,
            handler.formatter,
            list(handler.filters),
            handler.stream if isinstance(handler, logging.StreamHandler) else None,
        )
        for handler in [
            *original_root_handlers,
            *original_app_handlers,
            *original_doc_processing_handlers,
        ]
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
            for handler in [*app_logger.handlers, *doc_processing_logger.handlers]
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        assert len(set(owned_handlers)) == 1
        assert (
            sum(
                getattr(handler, _HANDLER_MARKER, False)
                for handler in app_logger.handlers
            )
            == 1
        )
        assert (
            sum(
                getattr(handler, _HANDLER_MARKER, False)
                for handler in doc_processing_logger.handlers
            )
            == 1
        )
        assert not any(
            getattr(handler, _HANDLER_MARKER, False) for handler in root_logger.handlers
        )
        owned_handler = owned_handlers[0]
        assert owned_handler.level == logging.DEBUG
        assert app_logger.level == logging.DEBUG
        assert app_logger.propagate is False
        assert doc_processing_logger.level == logging.DEBUG
        assert doc_processing_logger.propagate is False

        output = StringIO()
        assert isinstance(owned_handler, logging.StreamHandler)
        owned_handler.setStream(output)
        logger = logging.getLogger("app.observability.logging_test")
        doc_logger = logging.getLogger("doc_processing.llm_io.litellm_client")
        external_logger = logging.getLogger("external.logging_test")

        logger.debug(
            "debug with context",
            extra={"request_id": "req_preexisting", "pipeline_phase": "logging"},
        )
        doc_logger.debug(
            "doc processing debug with context",
            extra={"request_id": "req_preexisting", "pipeline_phase": "logging"},
        )
        external_logger.warning("external warning")

        rendered = output.getvalue()
        assert "DEBUG [app.observability.logging_test] debug with context" in rendered
        assert (
            "DEBUG [doc_processing.llm_io.litellm_client] "
            "doc processing debug with context"
        ) in rendered
        assert "request_id=req_preexisting" in rendered
        assert "pipeline_phase=logging" in rendered
        assert "external warning" not in rendered
        assert "external warning" in root_output.getvalue()
    finally:
        for handler in list(root_logger.handlers):
            if handler not in original_root_handlers:
                root_logger.removeHandler(handler)
                handler.close()
        for handler in list(app_logger.handlers):
            if handler not in original_app_handlers:
                app_logger.removeHandler(handler)
                handler.close()
        for handler in list(doc_processing_logger.handlers):
            if handler not in original_doc_processing_handlers:
                doc_processing_logger.removeHandler(handler)
        for handler in original_root_handlers:
            if handler not in root_logger.handlers:
                root_logger.addHandler(handler)
        for handler in original_app_handlers:
            if handler not in app_logger.handlers:
                app_logger.addHandler(handler)
        for handler in original_doc_processing_handlers:
            if handler not in doc_processing_logger.handlers:
                doc_processing_logger.addHandler(handler)
        for handler in [
            *original_root_handlers,
            *original_app_handlers,
            *original_doc_processing_handlers,
        ]:
            level, formatter, filters, stream = original_handler_state[handler]
            handler.setLevel(level)
            handler.setFormatter(formatter)
            handler.filters[:] = filters
            if stream is not None and isinstance(handler, logging.StreamHandler):
                handler.setStream(stream)
        root_logger.handlers[:] = original_root_handlers
        app_logger.handlers[:] = original_app_handlers
        doc_processing_logger.handlers[:] = original_doc_processing_handlers
        root_logger.setLevel(original_root_level)
        app_logger.setLevel(original_app_level)
        app_logger.propagate = original_app_propagate
        doc_processing_logger.setLevel(original_doc_processing_level)
        doc_processing_logger.propagate = original_doc_processing_propagate


def test_configure_logging_removes_owned_handlers_from_descendants() -> None:
    root_logger = logging.getLogger()
    app_logger = logging.getLogger("app")
    doc_processing_logger = logging.getLogger("doc_processing")
    descendant_logger = logging.getLogger("doc_processing.llm_io.litellm_client")
    passive_descendant_logger = logging.getLogger(
        "app.observability.passive_descendant"
    )
    external_logger = logging.getLogger("external.logging_test")
    loggers = [
        root_logger,
        app_logger,
        doc_processing_logger,
        descendant_logger,
        passive_descendant_logger,
        external_logger,
    ]
    original_state = {
        logger_: (logger_.level, logger_.propagate, list(logger_.handlers))
        for logger_ in loggers
    }
    original_handlers = [
        handler for logger_ in loggers for handler in original_state[logger_][2]
    ]
    original_handler_state = {
        handler: (
            handler.level,
            handler.formatter,
            list(handler.filters),
            handler.stream if isinstance(handler, logging.StreamHandler) else None,
        )
        for handler in original_handlers
    }
    stale_descendant_handler = logging.StreamHandler(StringIO())
    setattr(stale_descendant_handler, _HANDLER_MARKER, True)
    descendant_logger.addHandler(stale_descendant_handler)
    descendant_logger.propagate = False
    descendant_logger.setLevel(logging.WARNING)
    passive_descendant_logger.propagate = False
    passive_descendant_logger.setLevel(logging.ERROR)

    try:
        configure_logging(Settings(_env_file=None, log_level="INFO"))

        assert not any(
            getattr(handler, _HANDLER_MARKER, False)
            for handler in descendant_logger.handlers
        )
        assert descendant_logger.propagate is True
        assert descendant_logger.level == logging.NOTSET
        assert passive_descendant_logger.propagate is True
        assert passive_descendant_logger.level == logging.NOTSET
        app_owned_handlers = [
            handler
            for handler in app_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        doc_processing_owned_handlers = [
            handler
            for handler in doc_processing_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        assert len(app_owned_handlers) == 1
        assert len(doc_processing_owned_handlers) == 1
        assert app_owned_handlers[0] is doc_processing_owned_handlers[0]
        assert not any(
            getattr(handler, _HANDLER_MARKER, False) for handler in root_logger.handlers
        )
        assert app_owned_handlers[0] not in descendant_logger.handlers

        output = StringIO()
        owned_handler = app_owned_handlers[0]
        assert isinstance(owned_handler, logging.StreamHandler)
        owned_handler.setStream(output)

        descendant_logger.info("descendant once")
        external_logger.warning("external warning")

        rendered = output.getvalue()
        assert rendered.count("descendant once") == 1
        assert "external warning" not in rendered
    finally:
        for logger_ in loggers:
            _, _, original_handlers_for_logger = original_state[logger_]
            for handler in list(logger_.handlers):
                if handler not in original_handlers_for_logger:
                    logger_.removeHandler(handler)
                    handler.close()
            logger_.handlers[:] = original_handlers_for_logger
        if stale_descendant_handler in descendant_logger.handlers:
            descendant_logger.removeHandler(stale_descendant_handler)
        stale_descendant_handler.close()
        for handler, (
            level,
            formatter,
            filters,
            stream,
        ) in original_handler_state.items():
            handler.setLevel(level)
            handler.setFormatter(formatter)
            handler.filters[:] = filters
            if stream is not None and isinstance(handler, logging.StreamHandler):
                handler.setStream(stream)
        for logger_, (level, propagate, handlers) in original_state.items():
            logger_.handlers[:] = handlers
            logger_.setLevel(level)
            logger_.propagate = propagate


def test_configure_logging_does_not_duplicate_first_party_handlers() -> None:
    app_logger = logging.getLogger("app")
    doc_processing_logger = logging.getLogger("doc_processing")
    original_app_handlers = list(app_logger.handlers)
    original_doc_processing_handlers = list(doc_processing_logger.handlers)

    try:
        configure_logging(Settings(_env_file=None))
        configure_logging(Settings(_env_file=None))
        configure_logging(Settings(_env_file=None))

        app_owned_handlers = [
            handler
            for handler in app_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]
        doc_processing_owned_handlers = [
            handler
            for handler in doc_processing_logger.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]

        assert len(app_owned_handlers) == 1
        assert len(doc_processing_owned_handlers) == 1
        assert app_owned_handlers[0] is doc_processing_owned_handlers[0]
    finally:
        closed_handlers: set[logging.Handler] = set()
        for logger, original_handlers in (
            (app_logger, original_app_handlers),
            (doc_processing_logger, original_doc_processing_handlers),
        ):
            for handler in list(logger.handlers):
                if handler not in original_handlers:
                    logger.removeHandler(handler)
                    if handler not in closed_handlers:
                        handler.close()
                        closed_handlers.add(handler)
            logger.handlers[:] = original_handlers
