from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.dependencies import get_session
from app.observability.queries import ObservabilityQueryService
from app.observability.read_models import (
    ObservabilityTimelineFilters,
    ObservabilityUsageFilters,
)
from app.observability.schemas import (
    ObservabilityTimelineResponse,
    UsageSummaryResponse,
)

router = APIRouter(prefix="/observability")

TimelineKindParam = Annotated[
    Literal["event", "llm_usage"] | None,
    Query(description="Restrict the timeline to one observability source."),
]
UsageGroupByParam = Annotated[
    Literal[
        "day",
        "model",
        "provider",
        "operation",
        "pipeline_phase",
        "document",
        "thread",
        "chat_turn",
    ],
    Query(description="Select the single usage grouping returned in groups."),
]
LimitParam = Annotated[int, Query(ge=1, le=500)]
GroupLimitParam = Annotated[int, Query(ge=1, le=500)]


@router.get(
    "/events",
    response_model=ObservabilityTimelineResponse,
    operation_id="listObservabilityEvents",
)
async def list_observability_events(
    request_id: str | None = None,
    document_id: UUID | None = None,
    project_id: UUID | None = None,
    thread_id: UUID | None = None,
    chat_message_id: UUID | None = None,
    chat_turn_id: UUID | None = None,
    pipeline_phase: str | None = None,
    level: str | None = None,
    status: str | None = None,
    event_type: str | None = None,
    kind: TimelineKindParam = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: LimitParam = 100,
    session: AsyncSession = Depends(get_session),
) -> ObservabilityTimelineResponse:
    filters = ObservabilityTimelineFilters(
        request_id=request_id,
        document_id=document_id,
        project_id=project_id,
        thread_id=thread_id,
        chat_message_id=chat_message_id,
        chat_turn_id=chat_turn_id,
        pipeline_phase=pipeline_phase,
        level=level,
        status=status,
        event_type=event_type,
        kind=kind,
        since=since,
        until=until,
        limit=limit,
    )
    return ObservabilityTimelineResponse.model_validate(
        await ObservabilityQueryService(session).list_timeline(filters)
    )


@router.get(
    "/usage-summary",
    response_model=UsageSummaryResponse,
    operation_id="getObservabilityUsageSummary",
)
async def get_observability_usage_summary(
    request_id: str | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    document_id: UUID | None = None,
    project_id: UUID | None = None,
    thread_id: UUID | None = None,
    chat_turn_id: UUID | None = None,
    pipeline_phase: str | None = None,
    operation: str | None = None,
    provider: str | None = None,
    model: str | None = None,
    group_by: UsageGroupByParam = "day",
    group_limit: GroupLimitParam = 100,
    session: AsyncSession = Depends(get_session),
) -> UsageSummaryResponse:
    filters = ObservabilityUsageFilters(
        request_id=request_id,
        since=since,
        until=until,
        document_id=document_id,
        project_id=project_id,
        thread_id=thread_id,
        chat_turn_id=chat_turn_id,
        pipeline_phase=pipeline_phase,
        operation=operation,
        provider=provider,
        model=model,
    )
    return UsageSummaryResponse.model_validate(
        await ObservabilityQueryService(session).usage_summary(
            filters,
            group_by=group_by,
            group_limit=group_limit,
        )
    )
