from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal
from uuid import UUID

TimelineKind = Literal["event", "llm_usage"]


@dataclass(frozen=True, slots=True)
class ObservabilityTimelineFilters:
    request_id: str | None = None
    document_id: UUID | None = None
    project_id: UUID | None = None
    thread_id: UUID | None = None
    chat_message_id: UUID | None = None
    chat_turn_id: UUID | None = None
    pipeline_phase: str | None = None
    level: str | None = None
    status: str | None = None
    event_type: str | None = None
    kind: TimelineKind | None = None
    since: datetime | None = None
    until: datetime | None = None
    limit: int = 100


@dataclass(frozen=True, slots=True)
class ObservabilityUsageFilters:
    request_id: str | None = None
    since: datetime | None = None
    until: datetime | None = None
    document_id: UUID | None = None
    project_id: UUID | None = None
    thread_id: UUID | None = None
    chat_turn_id: UUID | None = None
    pipeline_phase: str | None = None
    operation: str | None = None
    provider: str | None = None
    model: str | None = None
