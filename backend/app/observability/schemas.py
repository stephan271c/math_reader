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
    cost_usd: str | None = None
    cost_source: str | None = None
    error_type: str | None = None


class ObservabilityTimelineSummary(BaseModel):
    event_count: int
    llm_usage_count: int
    llm_success_count: int
    llm_failure_count: int
    total_tokens: int
    total_cost_usd: str


class ObservabilityTimelineResponse(BaseModel):
    items: list[ObservabilityTimelineEventItem | ObservabilityTimelineLlmUsageItem]
    summary: ObservabilityTimelineSummary


class UsageSummaryRange(BaseModel):
    since: datetime | None = None
    until: datetime | None = None


class UsageSummaryTotals(BaseModel):
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    input_tokens: int
    cached_input_tokens: int
    output_tokens: int
    reasoning_tokens: int
    total_tokens: int
    total_cost_usd: str
    average_duration_ms: int | None = None


class UsageByDay(BaseModel):
    date: str
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageByModel(BaseModel):
    model: str | None = None
    provider: str | None = None
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageByProvider(BaseModel):
    provider: str | None = None
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageByOperation(BaseModel):
    operation: str
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageByPipelinePhase(BaseModel):
    pipeline_phase: str | None = None
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class TopUsageContext(BaseModel):
    kind: Literal["document", "thread", "chat_turn"]
    document_id: UUID | None = None
    thread_id: UUID | None = None
    chat_turn_id: UUID | None = None
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageSelectedGroup(BaseModel):
    group_by: str
    key: str | UUID | None = None
    kind: str | None = None
    date: str | None = None
    model: str | None = None
    provider: str | None = None
    operation: str | None = None
    pipeline_phase: str | None = None
    document_id: UUID | None = None
    thread_id: UUID | None = None
    chat_turn_id: UUID | None = None
    llm_call_count: int
    successful_call_count: int
    failed_call_count: int
    total_tokens: int
    total_cost_usd: str


class UsageSummaryResponse(BaseModel):
    range: UsageSummaryRange
    totals: UsageSummaryTotals
    by_day: list[UsageByDay]
    by_model: list[UsageByModel]
    by_provider: list[UsageByProvider]
    by_operation: list[UsageByOperation]
    by_pipeline_phase: list[UsageByPipelinePhase]
    top_usage_contexts: list[TopUsageContext]
    groups: list[UsageSelectedGroup]
