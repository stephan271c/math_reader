from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import delete
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.results import dml_rowcount
from app.observability.models import LlmUsageEvent, ObservabilityEvent


class ObservabilityRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record_event(
        self,
        *,
        level: str,
        event_type: str,
        message: str,
        logger_name: str | None = None,
        request_id: str | None = None,
        parent_request_id: str | None = None,
        celery_task_id: str | None = None,
        document_id: UUID | None = None,
        project_id: UUID | None = None,
        thread_id: UUID | None = None,
        chat_message_id: UUID | None = None,
        chat_turn_id: UUID | None = None,
        pipeline_phase: str | None = None,
        status: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
    ) -> ObservabilityEvent:
        event = ObservabilityEvent(
            level=level,
            event_type=event_type,
            message=message,
            logger_name=logger_name,
            request_id=request_id,
            parent_request_id=parent_request_id,
            celery_task_id=celery_task_id,
            document_id=document_id,
            project_id=project_id,
            thread_id=thread_id,
            chat_message_id=chat_message_id,
            chat_turn_id=chat_turn_id,
            pipeline_phase=pipeline_phase,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=payload_json,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def record_llm_usage(
        self,
        *,
        operation: str,
        success: bool,
        request_id: str | None = None,
        parent_request_id: str | None = None,
        celery_task_id: str | None = None,
        document_id: UUID | None = None,
        project_id: UUID | None = None,
        thread_id: UUID | None = None,
        chat_message_id: UUID | None = None,
        chat_turn_id: UUID | None = None,
        pipeline_phase: str | None = None,
        llm_call_id: str | None = None,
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
    ) -> LlmUsageEvent:
        event = LlmUsageEvent(
            request_id=request_id,
            parent_request_id=parent_request_id,
            celery_task_id=celery_task_id,
            document_id=document_id,
            project_id=project_id,
            thread_id=thread_id,
            chat_message_id=chat_message_id,
            chat_turn_id=chat_turn_id,
            pipeline_phase=pipeline_phase,
            llm_call_id=llm_call_id,
            operation=operation,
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
            success=success,
            error_type=error_type,
            error_message=error_message,
            raw_usage_json=raw_usage_json,
            raw_response_metadata_json=raw_response_metadata_json,
            observability_metadata_json=observability_metadata_json,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def delete_observability_events_before(self, cutoff: datetime) -> int:
        result = await self.session.execute(
            delete(ObservabilityEvent).where(ObservabilityEvent.created_at < cutoff)
        )
        return dml_rowcount(result)

    async def delete_llm_usage_events_before(self, cutoff: datetime) -> int:
        result = await self.session.execute(
            delete(LlmUsageEvent).where(LlmUsageEvent.created_at < cutoff)
        )
        return dml_rowcount(result)
