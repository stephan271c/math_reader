from __future__ import annotations

import logging
from typing import Any

from app.core.config import Settings
from app.observability.context import CORRELATION_FIELDS, get_correlation_context


_ORIGINAL_RECORD_FACTORY = logging.getLogRecordFactory()
_HANDLER_MARKER = "_math_reader_observability_handler"
_FILTER_MARKER = "_math_reader_observability_filter"
_FIRST_PARTY_LOGGER_NAMES = ("app", "doc_processing")
_CORRELATION_CONTEXT_ATTR = "_math_reader_correlation_context"


class FirstPartyLoggerFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _is_first_party_logger(record.name):
            _attach_correlation_fields(record)
            return True
        return False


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
    first_party_loggers = _configured_first_party_loggers()
    first_party_descendant_loggers = _existing_first_party_descendant_loggers()
    cleanup_loggers = list(
        dict.fromkeys(
            [
                root_logger,
                *first_party_loggers,
                *first_party_descendant_loggers,
            ]
        )
    )
    for logger_ in first_party_loggers:
        logger_.setLevel(level)
        logger_.propagate = False
    _normalize_first_party_descendant_loggers(first_party_descendant_loggers)

    formatter = CorrelationFormatter(
        fmt="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S%z",
    )

    owned_handlers = [
        handler
        for logger_ in cleanup_loggers
        for handler in logger_.handlers
        if getattr(handler, _HANDLER_MARKER, False)
    ]
    unique_owned_handlers = list(dict.fromkeys(owned_handlers))
    handler = (
        unique_owned_handlers[0] if unique_owned_handlers else logging.StreamHandler()
    )
    if not unique_owned_handlers:
        setattr(handler, _HANDLER_MARKER, True)

    for logger_ in cleanup_loggers:
        for owned_handler in [
            handler
            for handler in logger_.handlers
            if getattr(handler, _HANDLER_MARKER, False)
        ]:
            logger_.removeHandler(owned_handler)

    for stale_handler in unique_owned_handlers:
        if stale_handler is not handler:
            stale_handler.close()

    for logger_ in first_party_loggers:
        logger_.addHandler(handler)

    handler.setLevel(level)
    handler.setFormatter(formatter)
    _ensure_first_party_filter(handler)


def _configured_first_party_loggers() -> list[logging.Logger]:
    return [logging.getLogger(logger_name) for logger_name in _FIRST_PARTY_LOGGER_NAMES]


def _existing_first_party_descendant_loggers() -> list[logging.Logger]:
    loggers: list[logging.Logger] = []
    for logger_name, logger_obj in logging.Logger.manager.loggerDict.items():
        if not isinstance(logger_obj, logging.Logger):
            continue
        if logger_name in _FIRST_PARTY_LOGGER_NAMES:
            continue
        if _is_first_party_logger(logger_name):
            loggers.append(logger_obj)
    return loggers


def _normalize_first_party_descendant_loggers(loggers: list[logging.Logger]) -> None:
    for logger_ in loggers:
        logger_.setLevel(logging.NOTSET)
        logger_.propagate = True


def _is_first_party_logger(logger_name: str) -> bool:
    return any(
        logger_name == prefix or logger_name.startswith(f"{prefix}.")
        for prefix in _FIRST_PARTY_LOGGER_NAMES
    )


def _ensure_first_party_filter(handler: logging.Handler) -> None:
    handler.filters[:] = [
        filter_
        for filter_ in handler.filters
        if not getattr(filter_, _FILTER_MARKER, False)
    ]
    filter_ = FirstPartyLoggerFilter()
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
