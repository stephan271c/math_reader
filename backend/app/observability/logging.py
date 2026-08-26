"""Application logging configuration.

This module configures normal Python logging and correlation formatting only.
Focused recorders project diagnostic and normalized LLM-usage intents into
structured logs and aggregate metrics.
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Mapping
from typing import Any

from app.core.config import Settings
from app.observability.contracts import CORRELATION_FIELDS


_HANDLER_MARKER = "_math_reader_observability_handler"
_FILTER_MARKER = "_math_reader_observability_filter"
DEV_RUN_ID_ENV = "MATH_READER_DEV_RUN_ID"
DEV_LOG_COMPONENT_ENV = "MATH_READER_DEV_LOG_COMPONENT"
_FIRST_PARTY_LOGGER_NAMES = ("app", "doc_processing")
_DEV_LOG_COMPONENTS = frozenset(("backend", "celery-worker", "external-source-worker"))
_DEV_RUN_ID_PATTERN = re.compile(r"^\d{8}T\d{6}\.\d{6}Z-[0-9a-f]{32}$")
_CONFIGURED_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


class FirstPartyLoggerFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if _is_first_party_logger(record.name):
            if not hasattr(record, "correlation_context"):
                record.correlation_context = _record_correlation_context(record)
            return True
        return False


class CorrelationFormatter(logging.Formatter):
    def __init__(
        self,
        *args: Any,
        process_context: Mapping[str, str] | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._process_context = dict(process_context or {})

    def format(self, record: logging.LogRecord) -> str:
        message = super().format(record)
        context = _record_correlation_context(record)
        parts = [f"{key}={value}" for key, value in self._process_context.items()]
        parts.extend(
            f"{key}={value}"
            for key, value in context.items()
            if key in CORRELATION_FIELDS and value not in (None, "")
        )
        if not parts:
            return message
        return f"{message} [{' '.join(parts)}]"


def configure_logging(
    settings: Settings,
    *,
    environ: Mapping[str, str] | None = None,
) -> None:
    level = _coerce_log_level(settings.log_level)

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
        process_context=_process_log_context(
            os.environ if environ is None else environ
        ),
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


def _record_correlation_context(record: logging.LogRecord) -> dict[str, Any]:
    context = getattr(record, "correlation_context", None)
    if not isinstance(context, dict):
        context = {}
    merged = dict(context)
    for field in CORRELATION_FIELDS:
        if hasattr(record, field):
            merged[field] = getattr(record, field)
    return merged


def _coerce_log_level(raw_level: str) -> int:
    level_name = raw_level.upper()
    if level_name in _CONFIGURED_LOG_LEVELS:
        return _CONFIGURED_LOG_LEVELS[level_name]
    supported_levels = ", ".join(sorted(_CONFIGURED_LOG_LEVELS))
    raise ValueError(
        f"Unsupported configured log level {raw_level!r}; "
        f"expected one of: {supported_levels}."
    )


def _process_log_context(environment: Mapping[str, str]) -> dict[str, str]:
    run_id = environment.get(DEV_RUN_ID_ENV)
    component = environment.get(DEV_LOG_COMPONENT_ENV)
    if (
        run_id is None
        or component is None
        or _DEV_RUN_ID_PATTERN.fullmatch(run_id) is None
        or component not in _DEV_LOG_COMPONENTS
    ):
        return {}
    return {"run_id": run_id, "component": component}
