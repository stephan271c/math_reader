from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.observability.context import get_correlation_context
from app.observability.service import ObservabilityService


class RagStageRecorder:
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
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        if error_type is not None:
            payload["error_type"] = error_type
        if error_message is not None:
            payload["error_message"] = error_message
        payload.update(payload_json or {})

        correlation = _rag_correlation(self.document_id)
        self.logger.log(
            _log_level(level),
            message,
            extra={
                **correlation,
                "rag_stage": stage,
                "pipeline_status": status,
                "duration_ms": duration_ms,
                "error_type": error_type,
                "error_message": error_message,
            },
        )

        service = ObservabilityService(self.session_factory, self.settings)
        event_kwargs = {
            "level": level,
            "event_type": _rag_event_type(stage, status),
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
                "Failed to record RAG observability event.",
                exc_info=True,
            )


def _rag_correlation(document_id: UUID) -> dict[str, Any]:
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
        "pipeline_phase": "rag",
    }


def _rag_event_type(stage: str, status: str) -> str:
    return f"document_pipeline.rag.{stage}.{status}"


def _log_level(level: str) -> int:
    if level == "error":
        return logging.ERROR
    if level == "warning":
        return logging.WARNING
    if level == "debug":
        return logging.DEBUG
    return logging.INFO
