from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
import logging
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.context import CORRELATION_FIELDS, get_correlation_context
from app.observability.repository import ObservabilityRepository


logger = logging.getLogger(__name__)

EVENT_CORRELATION_FIELDS = tuple(
    field for field in CORRELATION_FIELDS if field != "llm_call_id"
)


class ObservabilityService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings

    async def record_event(
        self,
        *,
        event_type: str,
        message: str,
        level: str = "info",
        logger_name: str | None = None,
        correlation: Mapping[str, Any] | None = None,
        status: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        context = _merged_context(correlation, allowed_fields=EVENT_CORRELATION_FIELDS)
        try:
            async with self.session_factory() as session:
                repository = ObservabilityRepository(session)
                await repository.record_event(
                    level=level,
                    event_type=event_type,
                    message=message,
                    logger_name=logger_name,
                    status=status,
                    duration_ms=duration_ms,
                    error_type=error_type,
                    error_message=error_message,
                    payload_json=payload_json,
                    **context,
                )
                await session.commit()
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record observability event.", exc_info=True)

    async def record_event_in_session(
        self,
        *,
        session: AsyncSession,
        event_type: str,
        message: str,
        level: str = "info",
        logger_name: str | None = None,
        correlation: Mapping[str, Any] | None = None,
        status: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        context = _merged_context(correlation, allowed_fields=EVENT_CORRELATION_FIELDS)
        try:
            async with session.begin_nested():
                repository = ObservabilityRepository(session)
                await repository.record_event(
                    level=level,
                    event_type=event_type,
                    message=message,
                    logger_name=logger_name,
                    status=status,
                    duration_ms=duration_ms,
                    error_type=error_type,
                    error_message=error_message,
                    payload_json=payload_json,
                    **context,
                )
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record observability event.", exc_info=True)

    async def record_pipeline_event(
        self,
        *,
        pipeline_phase: str,
        event_type: str,
        message: str,
        level: str = "info",
        correlation: Mapping[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        merged_correlation = dict(correlation or {})
        merged_correlation["pipeline_phase"] = pipeline_phase
        await self.record_event(
            event_type=event_type,
            message=message,
            level=level,
            correlation=merged_correlation,
            **kwargs,
        )

    async def record_request_timing(
        self,
        *,
        method: str,
        path: str,
        status_code: int,
        duration_ms: int,
        failed: bool,
        slow: bool,
        client_host: str | None = None,
        route_path: str | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        if not failed and not slow:
            return
        await self.record_event(
            event_type="http.request",
            message=f"{method} {route_path or path} completed with {status_code}",
            level="error" if failed else "warning",
            logger_name="app.observability.middleware",
            status=str(status_code),
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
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

    async def record_llm_usage(
        self,
        *,
        operation: str,
        success: bool,
        correlation: Mapping[str, Any] | None = None,
        provider: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: Decimal | None = None,
        cost_source: str | None = None,
        currency: str = "USD",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        raw_usage_json: dict[str, Any] | None = None,
        raw_response_metadata_json: dict[str, Any] | None = None,
        observability_metadata_json: dict[str, Any] | None = None,
        raise_on_error: bool = False,
    ) -> None:
        if not self.settings.db_logging_enabled:
            return

        context = _merged_context(correlation, allowed_fields=CORRELATION_FIELDS)
        try:
            async with self.session_factory() as session:
                repository = ObservabilityRepository(session)
                await repository.record_llm_usage(
                    operation=operation,
                    success=success,
                    provider=provider,
                    model=model,
                    input_tokens=input_tokens,
                    cached_input_tokens=cached_input_tokens,
                    output_tokens=output_tokens,
                    reasoning_tokens=reasoning_tokens,
                    total_tokens=total_tokens,
                    cost_usd=cost_usd,
                    cost_source=cost_source,
                    currency=currency,
                    duration_ms=duration_ms,
                    error_type=error_type,
                    error_message=error_message,
                    raw_usage_json=raw_usage_json,
                    raw_response_metadata_json=raw_response_metadata_json,
                    observability_metadata_json=observability_metadata_json,
                    **context,
                )
                await session.commit()
        except Exception:
            if raise_on_error:
                raise
            logger.warning("Failed to record LLM usage event.", exc_info=True)


def _merged_context(
    correlation: Mapping[str, Any] | None = None,
    *,
    allowed_fields: tuple[str, ...],
) -> dict[str, Any]:
    context = {
        key: value
        for key, value in get_correlation_context().items()
        if key in allowed_fields
    }
    for key, value in (correlation or {}).items():
        if key not in CORRELATION_FIELDS:
            continue
        if key not in allowed_fields:
            continue
        context[key] = value
    return {key: context.get(key) for key in allowed_fields}
