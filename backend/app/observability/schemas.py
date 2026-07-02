"""API response schemas for observability timelines and usage summaries.

Timeline event payloads expose safe projections only, not raw stored JSON.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel


class ObservabilityTimelineEventItem(BaseModel):
    kind: Literal["event"]
    id: UUID
    created_at: datetime
    event_type: str
    level: str
    status: str | None = None
    message: str
    request_id: str | None = None
    parent_request_id: str | None = None
    celery_task_id: str | None = None
    document_id: UUID | None = None
    project_id: UUID | None = None
    thread_id: UUID | None = None
    chat_message_id: UUID | None = None
    chat_turn_id: UUID | None = None
    pipeline_phase: str | None = None
    duration_ms: int | None = None
    error_type: str | None = None
    safe_payload: dict[str, Any] | None = None


class ObservabilityTimelineLlmUsageItem(BaseModel):
    kind: Literal["llm_usage"]
    id: UUID
    created_at: datetime
    operation: str
    success: bool
    provider: str | None = None
    model: str | None = None
    llm_call_id: str | None = None
    request_id: str | None = None
    parent_request_id: str | None = None
    celery_task_id: str | None = None
    document_id: UUID | None = None
    project_id: UUID | None = None
    thread_id: UUID | None = None
    chat_message_id: UUID | None = None
    chat_turn_id: UUID | None = None
    pipeline_phase: str | None = None
    duration_ms: int | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cost: str | None = None
    cost_source: str | None = None
    error_type: str | None = None


class ObservabilityTimelineSummary(BaseModel):
    event_count: int
    llm_usage_count: int
    llm_success_count: int
    llm_failure_count: int
    total_tokens: int
    total_cost: str


class ObservabilityTimelineResponse(BaseModel):
    items: list[ObservabilityTimelineEventItem | ObservabilityTimelineLlmUsageItem]
    summary: ObservabilityTimelineSummary


class UsageSummaryRange(BaseModel):
    since: datetime | None = None
    until: datetime | None = None


class UsageMetrics(BaseModel):
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    total_cost: str
    average_duration_ms: int | None = None


class UsageSummaryTotals(UsageMetrics):
    pass


class UsageDayGroup(UsageMetrics):
    group_by: Literal["day"]
    key: str
    date: str


class UsageModelGroup(UsageMetrics):
    group_by: Literal["model"]
    key: str
    provider: str | None = None
    model: str | None = None


class UsageProviderGroup(UsageMetrics):
    group_by: Literal["provider"]
    key: str | None = None
    provider: str | None = None


class UsageOperationGroup(UsageMetrics):
    group_by: Literal["operation"]
    key: str | None = None
    operation: str | None = None


class UsagePipelinePhaseGroup(UsageMetrics):
    group_by: Literal["pipeline_phase"]
    key: str | None = None
    pipeline_phase: str | None = None


class UsageDocumentGroup(UsageMetrics):
    group_by: Literal["document"]
    key: UUID
    kind: Literal["document"]
    document_id: UUID


class UsageThreadGroup(UsageMetrics):
    group_by: Literal["thread"]
    key: UUID
    kind: Literal["thread"]
    thread_id: UUID


class UsageChatTurnGroup(UsageMetrics):
    group_by: Literal["chat_turn"]
    key: UUID
    kind: Literal["chat_turn"]
    chat_turn_id: UUID


UsageSelectedGroup = (
    UsageDayGroup
    | UsageModelGroup
    | UsageProviderGroup
    | UsageOperationGroup
    | UsagePipelinePhaseGroup
    | UsageDocumentGroup
    | UsageThreadGroup
    | UsageChatTurnGroup
)


class UsageSummaryResponse(BaseModel):
    range: UsageSummaryRange
    totals: UsageSummaryTotals
    groups: list[UsageSelectedGroup]
