from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings
from app.observability.context import CORRELATION_FIELDS, get_correlation_context


_ORIGINAL_RECORD_FACTORY = logging.getLogRecordFactory()
_HANDLER_MARKER = "_math_reader_observability_handler"
_FILTER_MARKER = "_math_reader_observability_filter"
_APP_LOGGER_NAME = "app"
_CORRELATION_CONTEXT_ATTR = "_math_reader_correlation_context"


class AppLoggerFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        is_app_logger = record.name == _APP_LOGGER_NAME or record.name.startswith(
            f"{_APP_LOGGER_NAME}."
        )
        if is_app_logger:
            _attach_correlation_fields(record)
        return is_app_logger


class CorrelationFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        context = _record_correlation_context(record)
        parts = [
            f"{key}={value}"
            for key, value in context.items()
            if key in CORRELATION_FIELDS and value not in (None, "")
        ]
        if not parts:
            return message
        return f"{message} [{' '.join(parts)}]"


def _record_factory(*args: Any, **kwargs: Any) -> logging.LogRecord:
    record = _ORIGINAL_RECORD_FACTORY(*args, **kwargs)
    setattr(record, _CORRELATION_CONTEXT_ATTR, get_correlation_context())
    return record


def configure_logging(settings: Settings) -> None:
    level = _coerce_log_level(settings.log_level)
    logging.setLogRecordFactory(_record_factory)

    root_logger = logging.getLogger()
    app_logger = logging.getLogger(_APP_LOGGER_NAME)
    app_logger.setLevel(level)
    app_logger.propagate = False

    formatter = CorrelationFormatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    own_handlers = [
        handler
        for handler in app_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    root_owned_handlers = [
        handler
        for handler in root_logger.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    if not own_handlers and root_owned_handlers:
        handler = root_owned_handlers[0]
        root_logger.removeHandler(handler)
        app_logger.addHandler(handler)
        own_handlers = [handler]

    for handler in root_owned_handlers:
        if handler in root_logger.handlers:
            root_logger.removeHandler(handler)
        if handler not in own_handlers:
            handler.close()

    if not own_handlers:
        handler = logging.StreamHandler()
        setattr(handler, _HANDLER_MARKER, True)
        app_logger.addHandler(handler)
        own_handlers = [handler]

    for handler in own_handlers[1:]:
        app_logger.removeHandler(handler)
        handler.close()

    handler = own_handlers[0]
    handler.setLevel(level)
    handler.setFormatter(formatter)
    _ensure_app_filter(handler)


def _ensure_app_filter(handler: logging.Handler) -> None:
    if any(getattr(filter_, _FILTER_MARKER, False) for filter_ in handler.filters):
        return
    filter_ = AppLoggerFilter()
    setattr(filter_, _FILTER_MARKER, True)
    handler.addFilter(filter_)


def _attach_correlation_fields(record: logging.LogRecord) -> None:
    context = _record_correlation_context(record)
    if not hasattr(record, "correlation_context"):
        record.correlation_context = context
    for field in CORRELATION_FIELDS:
        if field in context and not hasattr(record, field):
            setattr(record, field, context[field])


def _record_correlation_context(record: logging.LogRecord) -> dict[str, Any]:
    context = getattr(record, _CORRELATION_CONTEXT_ATTR, None)
    if not isinstance(context, dict):
        context = {}
    merged = dict(context)
    for field in CORRELATION_FIELDS:
        if hasattr(record, field):
            merged[field] = getattr(record, field)
    return merged


def _coerce_log_level(raw_level: str) -> int:
    level_name = raw_level.upper()
    level = logging.getLevelName(level_name)
    if isinstance(level, int):
        return level
    return logging.INFO
