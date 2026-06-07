from __future__ import annotations

from decimal import Decimal
import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.context import get_correlation_context
from app.observability.service import ObservabilityService


class StatementExtractionStageRecorder:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        settings: Settings,
        *,
        document_id: UUID,
        logger: logging.Logger,
        logger_name: str,
    ) -> None:
        self.session_factory = session_factory
        self.settings = settings
        self.document_id = document_id
        self.logger = logger
        self.logger_name = logger_name

    async def record(
        self,
        *,
        stage: str,
        status: str,
        message: str,
        level: str = "info",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
        session: AsyncSession | None = None,
    ) -> None:
        payload = {"stage": stage, "status": status}
        payload.update(payload_json or {})
        correlation = _statement_correlation(self.document_id)
        self.logger.log(
            _log_level(level),
            message,
            extra={
                **correlation,
                "statement_stage": stage,
                "pipeline_status": status,
                "duration_ms": duration_ms,
                "error_type": error_type,
                "error_message": error_message,
            },
        )

        service = ObservabilityService(self.session_factory, self.settings)
        event_kwargs = {
            "level": level,
            "event_type": _statement_event_type(stage, status),
            "message": message,
            "logger_name": self.logger_name,
            "status": status,
            "duration_ms": duration_ms,
            "error_type": error_type,
            "error_message": error_message,
            "payload_json": payload,
            "correlation": correlation,
        }
        try:
            if session is not None:
                await service.record_event_in_session(session=session, **event_kwargs)
                return
            await service.record_event(**event_kwargs)
        except Exception:
            self.logger.warning(
                "Failed to record statement extraction observability event.",
                exc_info=True,
            )

    async def record_failure(
        self,
        *,
        stage: str,
        message: str,
        exc: BaseException,
        duration_ms: int | None = None,
        payload_json: dict[str, Any] | None = None,
        level: str = "error",
    ) -> None:
        await self.record(
            stage=stage,
            status="failed",
            message=message,
            level=level,
            duration_ms=duration_ms,
            error_type=type(exc).__name__,
            error_message=str(exc),
            payload_json=payload_json,
        )

    async def record_llm_usage(
        self,
        *,
        operation: str,
        success: bool,
        llm_call_id: str,
        provider: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: Decimal | None = None,
        cost_source: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        raw_usage_json: dict[str, Any] | None = None,
        raw_response_metadata_json: dict[str, Any] | None = None,
        observability_metadata_json: dict[str, Any] | None = None,
    ) -> None:
        correlation = _statement_correlation(self.document_id)
        correlation["llm_call_id"] = llm_call_id
        self.logger.info(
            "Statement extraction LiteLLM call recorded.",
            extra={
                **correlation,
                "llm_operation": operation,
                "llm_provider": provider,
                "llm_model": model,
                "llm_success": success,
                "duration_ms": duration_ms,
                "error_type": error_type,
                "error_message": error_message,
            },
        )
        try:
            await ObservabilityService(
                self.session_factory,
                self.settings,
            ).record_llm_usage(
                operation=operation,
                success=success,
                correlation=correlation,
                provider=provider,
                model=model,
                input_tokens=input_tokens,
                cached_input_tokens=cached_input_tokens,
                output_tokens=output_tokens,
                reasoning_tokens=reasoning_tokens,
                total_tokens=total_tokens,
                cost_usd=cost_usd,
                cost_source=cost_source,
                duration_ms=duration_ms,
                error_type=error_type,
                error_message=error_message,
                raw_usage_json=raw_usage_json,
                raw_response_metadata_json=raw_response_metadata_json,
                observability_metadata_json=observability_metadata_json,
            )
        except Exception:
            self.logger.warning(
                "Failed to record statement extraction LLM usage event.",
                exc_info=True,
            )


def _statement_correlation(document_id: UUID) -> dict[str, Any]:
    context = get_correlation_context()
    return {
        "request_id": context.get("request_id"),
        "parent_request_id": context.get("parent_request_id"),
        "celery_task_id": context.get("celery_task_id"),
        "document_id": document_id,
        "project_id": context.get("project_id"),
        "thread_id": context.get("thread_id"),
        "chat_message_id": context.get("chat_message_id"),
        "chat_turn_id": context.get("chat_turn_id"),
        "pipeline_phase": "statement_extraction",
    }


def _statement_event_type(stage: str, status: str) -> str:
    return f"document_pipeline.statement_extraction.{stage}.{status}"


def _log_level(level: str) -> int:
    if level == "error":
        return logging.ERROR
    if level == "warning":
        return logging.WARNING
    if level == "debug":
        return logging.DEBUG
    return logging.INFO
