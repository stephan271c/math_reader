from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any


CORRELATION_FIELDS = (
    "request_id",
    "parent_request_id",
    "celery_task_id",
    "document_id",
    "project_id",
    "thread_id",
    "chat_message_id",
    "chat_turn_id",
    "pipeline_phase",
    "llm_call_id",
)

EVENT_CORRELATION_FIELDS = tuple(
    field for field in CORRELATION_FIELDS if field != "llm_call_id"
)


@dataclass(frozen=True, slots=True)
class CorrelationSnapshot:
    request_id: str | None = None
    parent_request_id: str | None = None
    celery_task_id: str | None = None
    document_id: object | None = None
    project_id: object | None = None
    thread_id: object | None = None
    chat_message_id: object | None = None
    chat_turn_id: object | None = None
    pipeline_phase: str | None = None
    llm_call_id: str | None = None

    @classmethod
    def from_context(cls) -> CorrelationSnapshot:
        from app.observability.context import get_correlation_context

        return cls.from_mapping(get_correlation_context())

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, Any] | CorrelationSnapshot | None,
    ) -> CorrelationSnapshot:
        if values is None:
            return cls()
        if isinstance(values, CorrelationSnapshot):
            return values
        return cls(
            **{
                field: values.get(field)
                for field in CORRELATION_FIELDS
                if field in values
            }
        )

    def merge(
        self,
        values: Mapping[str, Any] | CorrelationSnapshot | None = None,
        **kwargs: Any,
    ) -> CorrelationSnapshot:
        merged = self.to_mapping(include_none=True)
        if values is not None:
            merged.update(_correlation_override_values(values))
        for key, value in kwargs.items():
            if key in CORRELATION_FIELDS:
                merged[key] = value
        return CorrelationSnapshot.from_mapping(merged)

    def to_mapping(
        self,
        *,
        allowed_fields: tuple[str, ...] = CORRELATION_FIELDS,
        include_none: bool = False,
    ) -> dict[str, Any]:
        values = {
            field: getattr(self, field)
            for field in allowed_fields
            if include_none or _has_value(getattr(self, field))
        }
        return values

    def to_event_db_kwargs(self) -> dict[str, Any]:
        return self.to_mapping(
            allowed_fields=EVENT_CORRELATION_FIELDS,
            include_none=True,
        )

    def to_llm_usage_db_kwargs(self) -> dict[str, Any]:
        return self.to_mapping(allowed_fields=CORRELATION_FIELDS, include_none=True)

    def to_logger_extra(
        self,
        *,
        allowed_fields: tuple[str, ...] = CORRELATION_FIELDS,
    ) -> dict[str, Any]:
        return self.to_mapping(allowed_fields=allowed_fields)

    def to_payload_fields(
        self,
        *,
        allowed_fields: tuple[str, ...] = CORRELATION_FIELDS,
    ) -> dict[str, Any]:
        return self.to_mapping(allowed_fields=allowed_fields)


@dataclass(frozen=True, slots=True)
class ObservabilityEventRecord:
    event_type: str
    message: str
    level: str = "info"
    logger_name: str | None = None
    correlation: CorrelationSnapshot = field(
        default_factory=CorrelationSnapshot.from_context
    )
    status: str | None = None
    duration_ms: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    payload_json: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LlmUsageRecord:
    operation: str
    success: bool
    correlation: CorrelationSnapshot = field(
        default_factory=CorrelationSnapshot.from_context
    )
    provider: str | None = None
    model: str | None = None
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: Decimal | None = None
    cost_source: str | None = None
    currency: str = "USD"
    duration_ms: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    raw_usage_json: dict[str, Any] | None = None
    raw_response_metadata_json: dict[str, Any] | None = None
    observability_metadata_json: dict[str, Any] | None = None


def _has_value(value: Any) -> bool:
    return value is not None and value != ""


def _correlation_override_values(
    values: Mapping[str, Any] | CorrelationSnapshot,
) -> dict[str, Any]:
    if isinstance(values, CorrelationSnapshot):
        return values.to_mapping(include_none=True)
    return {field: values[field] for field in CORRELATION_FIELDS if field in values}
