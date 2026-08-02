"""Log-first diagnostic recording with optional direct database persistence."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from uuid import UUID

from fastapi import Request
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    DiagnosticEvent,
    JsonScalar,
    JsonValue,
    snapshot_diagnostic_fields,
)
from app.observability.models import ObservabilityEvent


logger = logging.getLogger(__name__)
_LOG_LEVELS = {
    "debug": logging.DEBUG,
    "info": logging.INFO,
    "warning": logging.WARNING,
    "error": logging.ERROR,
}
SessionFactoryContext = Callable[
    [], AbstractAsyncContextManager[async_sessionmaker[AsyncSession]]
]


class DiagnosticRecorder:
    """Emit one diagnostic to Python logging and, when enabled, one ORM row."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None,
        settings: Settings,
        *,
        session_factory_context: SessionFactoryContext | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.session_factory_context = session_factory_context

    async def record(
        self,
        event: DiagnosticEvent,
        *,
        exception: BaseException | None = None,
    ) -> None:
        fields = _event_fields_snapshot(event)
        correlation = _json_correlation(event)
        _log_event(
            event,
            fields=fields,
            correlation=correlation,
            exception=exception,
        )
        if not self.settings.diagnostic_event_persistence_enabled:
            return

        row = _event_row(event, fields=fields, correlation=correlation)
        try:
            session_factory = self.session_factory
            if session_factory is not None:
                await _persist_row(session_factory, row)
                return
            session_factory_context = self.session_factory_context
            if session_factory_context is None:
                raise AssertionError(
                    "diagnostic persistence requires an async session factory"
                )
            async with session_factory_context() as task_session_factory:
                await _persist_row(task_session_factory, row)
        except SQLAlchemyError:
            _log_persistence_failure(event)

    async def record_in_session(
        self,
        *,
        session: AsyncSession,
        event: DiagnosticEvent,
        exception: BaseException | None = None,
    ) -> None:
        fields = _event_fields_snapshot(event)
        correlation = _json_correlation(event)
        _log_event(
            event,
            fields=fields,
            correlation=correlation,
            exception=exception,
        )
        if not self.settings.diagnostic_event_persistence_enabled:
            return

        row = _event_row(event, fields=fields, correlation=correlation)
        # SQLAlchemy flushes pending caller state before opening a nested
        # transaction. Keep that domain flush outside the diagnostic failure
        # boundary so its errors cannot be mistaken for best-effort telemetry.
        await session.flush()
        try:
            async with session.begin_nested():
                session.add(row)
                await session.flush()
        except SQLAlchemyError:
            _log_persistence_failure(event)


def require_diagnostic_recorder(request: Request) -> DiagnosticRecorder:
    recorder = getattr(request.app.state, "diagnostic_recorder", None)
    if not isinstance(recorder, DiagnosticRecorder):
        raise RuntimeError("FastAPI app state is missing diagnostic_recorder.")
    return recorder


async def _persist_row(
    session_factory: async_sessionmaker[AsyncSession],
    row: ObservabilityEvent,
) -> None:
    async with session_factory() as session:
        session.add(row)
        await session.flush()
        await session.commit()


def _log_event(
    event: DiagnosticEvent,
    *,
    fields: dict[str, JsonValue] | None,
    correlation: dict[str, JsonScalar],
    exception: BaseException | None,
) -> None:
    diagnostic: dict[str, JsonValue] = {
        "event": event.event_name,
        "correlation": correlation,
    }
    for key, value in (
        ("status", event.status),
        ("duration_ms", event.duration_ms),
        ("error_type", event.error_type),
        ("error_message", event.error_message),
        ("fields", fields),
    ):
        if value is not None:
            diagnostic[key] = value
    exc_info = (
        None
        if exception is None
        else (type(exception), exception, exception.__traceback__)
    )
    logger.log(
        _LOG_LEVELS[event.level],
        "%s diagnostic=%s",
        event.message,
        json.dumps(diagnostic, sort_keys=True, separators=(",", ":")),
        exc_info=exc_info,
    )


def _json_correlation(event: DiagnosticEvent) -> dict[str, JsonScalar]:
    return {
        key: str(value) if isinstance(value, UUID) else value
        for key, value in event.correlation.to_mapping().items()
    }


def _event_row(
    event: DiagnosticEvent,
    *,
    fields: dict[str, JsonValue] | None,
    correlation: dict[str, JsonScalar],
) -> ObservabilityEvent:
    return ObservabilityEvent(
        level=event.level,
        event_type=event.event_name,
        message=event.message,
        status=event.status,
        duration_ms=event.duration_ms,
        error_type=event.error_type,
        error_message=event.error_message,
        correlation_json=correlation,
        payload_json=fields or {},
    )


def _event_fields_snapshot(
    event: DiagnosticEvent,
) -> dict[str, JsonValue] | None:
    if event.fields is None:
        return None
    return snapshot_diagnostic_fields(event.fields)


def _log_persistence_failure(event: DiagnosticEvent) -> None:
    logger.warning(
        "Failed to persist diagnostic event %s.",
        event.event_name,
        exc_info=True,
    )
