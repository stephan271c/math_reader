"""Persistence boundary for observability rows.

ObservabilityService.record_* methods sanitize and write observability database
rows when database logging is enabled. They do not replace Python logging;
higher-level recorders decide when an event should also be logged.
"""

from __future__ import annotations

import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.contracts import (
    CorrelationSnapshot,
    LlmUsageRecord,
    ObservabilityEventRecord,
)
from app.observability.redaction import (
    sanitize_observability_payload,
    sanitize_observability_text,
)
from app.observability.repository import ObservabilityRepository


logger = logging.getLogger(__name__)


class ObservabilityService:
    """Sanitizing persistence boundary for best-effort observability writes."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings

    async def record_event_record(
        self,
        record: ObservabilityEventRecord,
        *,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        sanitized = _sanitized_event_fields(
            message=record.message,
            error_type=record.error_type,
            error_message=record.error_message,
            payload_json=record.payload_json,
        )
        correlation_db_kwargs = record.correlation.to_event_db_kwargs()
        try:
            async with self.session_factory() as session:
                repository = ObservabilityRepository(session)
                await repository.record_event(
                    level=record.level,
                    event_type=record.event_type,
                    message=sanitized["message"],
                    logger_name=record.logger_name,
                    status=record.status,
                    duration_ms=record.duration_ms,
                    error_type=sanitized["error_type"],
                    error_message=sanitized["error_message"],
                    payload_json=sanitized["payload_json"],
                    **correlation_db_kwargs,
                )
                await session.commit()
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record observability event.", exc_info=True)

    async def record_event_record_in_session(
        self,
        *,
        session: AsyncSession,
        record: ObservabilityEventRecord,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        sanitized = _sanitized_event_fields(
            message=record.message,
            error_type=record.error_type,
            error_message=record.error_message,
            payload_json=record.payload_json,
        )
        correlation_db_kwargs = record.correlation.to_event_db_kwargs()
        try:
            async with session.begin_nested():
                # The caller owns the outer transaction; the savepoint keeps a
                # failed observability insert from poisoning domain persistence.
                repository = ObservabilityRepository(session)
                await repository.record_event(
                    level=record.level,
                    event_type=record.event_type,
                    message=sanitized["message"],
                    logger_name=record.logger_name,
                    status=record.status,
                    duration_ms=record.duration_ms,
                    error_type=sanitized["error_type"],
                    error_message=sanitized["error_message"],
                    payload_json=sanitized["payload_json"],
                    **correlation_db_kwargs,
                )
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record observability event.", exc_info=True)

    async def record_request_timing(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_ms: int,
        failed: bool,
        slow: bool,
        correlation: CorrelationSnapshot,
        client_host: str | None = None,
        route_path: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if not failed and not slow:
            return
        await self.record_event_record(
            ObservabilityEventRecord(
                event_type="http.request",
                message=f"{method} {route_path or path} completed with {status_code}",
                level="error" if failed else "warning",
                logger_name="app.observability.middleware",
                status=str(status_code),
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=error_message,
                correlation=correlation,
                payload_json={
                    "method": method,
                    "path": path,
                    "route_path": route_path,
                    "status_code": status_code,
                    "client_host": client_host,
                    "failed": failed,
                    "slow": slow,
                },
            )
        )

    async def record_llm_usage_record(
        self,
        record: LlmUsageRecord,
        *,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        sanitized = _sanitized_llm_usage_fields(
            operation=record.operation,
            provider=record.provider,
            model=record.model,
            cost_source=record.cost_source,
            error_type=record.error_type,
            error_message=record.error_message,
            raw_usage_json=record.raw_usage_json,
            raw_response_metadata_json=record.raw_response_metadata_json,
            observability_metadata_json=record.observability_metadata_json,
        )
        correlation_db_kwargs = record.correlation.to_llm_usage_db_kwargs()
        try:
            async with self.session_factory() as session:
                repository = ObservabilityRepository(session)
                await repository.record_llm_usage(
                    operation=sanitized["operation"],
                    success=record.success,
                    provider=sanitized["provider"],
                    model=sanitized["model"],
                    metrics=record.metrics,
                    cost_source=sanitized["cost_source"],
                    error_type=sanitized["error_type"],
                    error_message=sanitized["error_message"],
                    raw_usage_json=sanitized["raw_usage_json"],
                    raw_response_metadata_json=sanitized["raw_response_metadata_json"],
                    observability_metadata_json=sanitized[
                        "observability_metadata_json"
                    ],
                    **correlation_db_kwargs,
                )
                await session.commit()
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record LLM usage event.", exc_info=True)


def _sanitized_event_fields(
    *,
    message: str,
    error_type: str | None,
    error_message: str | None,
    payload_json: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "message": sanitize_observability_text(message),
        "error_type": _sanitize_optional_text(error_type),
        "error_message": (
            sanitize_observability_text(error_message)
            if error_message is not None
            else None
        ),
        "payload_json": sanitize_observability_payload(payload_json),
    }


def _sanitized_llm_usage_fields(
    *,
    operation: str,
    provider: str | None,
    model: str | None,
    cost_source: str | None,
    error_type: str | None,
    error_message: str | None,
    raw_usage_json: dict[str, Any] | None,
    raw_response_metadata_json: dict[str, Any] | None,
    observability_metadata_json: dict[str, Any] | None,
) -> dict[str, Any]:
    return {
        "operation": sanitize_observability_text(operation),
        "provider": _sanitize_optional_text(provider),
        "model": _sanitize_optional_text(model),
        "cost_source": _sanitize_optional_text(cost_source),
        "error_type": _sanitize_optional_text(error_type),
        "error_message": (
            sanitize_observability_text(error_message)
            if error_message is not None
            else None
        ),
        "raw_usage_json": sanitize_observability_payload(raw_usage_json),
        "raw_response_metadata_json": sanitize_observability_payload(
            raw_response_metadata_json
        ),
        "observability_metadata_json": sanitize_observability_payload(
            observability_metadata_json
        ),
    }


def _sanitize_optional_text(value: str | None) -> str | None:
    if value is None:
        return None
    return sanitize_observability_text(value)
