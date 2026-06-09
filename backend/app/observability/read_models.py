from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Literal
from uuid import UUID

TimelineKind = Literal["event", "llm_usage"]
UsageGroupBy = Literal[
    "day",
    "model",
    "provider",
    "operation",
    "pipeline_phase",
    "document",
    "thread",
    "chat_turn",
]

ZERO_COST = Decimal("0.00000000")
COST_QUANT = Decimal("0.00000001")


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


def optional_cost_string(value: object | None) -> str | None:
    if value is None:
        return None
    return cost_string(value)


def cost_string(value: object | None) -> str:
    if value is None:
        decimal_value = ZERO_COST
    elif isinstance(value, Decimal):
        decimal_value = value
    else:
        decimal_value = Decimal(str(value))
    return format(decimal_value.quantize(COST_QUANT), "f")


def rounded_average(value: object | None) -> int | None:
    if value is None:
        return None
    return round(float(value))
