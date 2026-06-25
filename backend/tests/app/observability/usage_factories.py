from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID, uuid4

from app.observability.models import LlmUsageEvent


def usage_event(
    *,
    created_at: datetime,
    document_id: UUID | None,
    thread_id: UUID | None,
    chat_turn_id: UUID | None,
    provider: str | None,
    model: str | None,
    operation: str,
    pipeline_phase: str | None,
    success: bool,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    total_tokens: int,
    cost_usd: Decimal,
    duration_ms: int,
    request_id: str | None = None,
    parent_request_id: str | None = None,
) -> LlmUsageEvent:
    return LlmUsageEvent(
        id=uuid4(),
        created_at=created_at,
        request_id=request_id,
        parent_request_id=parent_request_id,
        document_id=document_id,
        thread_id=thread_id,
        chat_turn_id=chat_turn_id,
        llm_call_id=f"llm_{uuid4().hex}",
        operation=operation,
        provider=provider,
        model=model,
        pipeline_phase=pipeline_phase,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        cost_source="litellm",
        duration_ms=duration_ms,
        success=success,
    )
