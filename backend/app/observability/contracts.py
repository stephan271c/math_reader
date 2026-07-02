"""Typed observability contracts shared by emitters, storage, and queries.

These records carry correlation and telemetry metadata only. Domain state stays
with the owning domain service or repository and is referenced here by stable IDs.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Protocol, cast
from uuid import UUID


# Correlation fields are the shared vocabulary copied into logs, DB rows, and
# payload metadata. Additions here become cross-boundary observability contract.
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
# Stage payloads own these keys so callers cannot desynchronize event identity
# from the persisted payload shown in timeline views.
STAGE_EVENT_RESERVED_PAYLOAD_KEYS = frozenset(
    ("stage", "status", "duration_ms", "error_type", "error_message")
)

_STAGE_EVENT_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")


@dataclass(frozen=True, slots=True)
class CorrelationSnapshot:
    """Immutable observability correlation context propagated across boundaries."""

    request_id: str | None = None
    parent_request_id: str | None = None
    celery_task_id: str | None = None
    document_id: UUID | None = None
    project_id: UUID | None = None
    thread_id: UUID | None = None
    chat_message_id: UUID | None = None
    chat_turn_id: UUID | None = None
    pipeline_phase: str | None = None
    llm_call_id: str | None = None

    def __post_init__(self) -> None:
        for field_name in _STRING_CORRELATION_FIELDS:
            _validate_optional_str(field_name, getattr(self, field_name))
        for field_name in _UUID_CORRELATION_FIELDS:
            _validate_optional_uuid(field_name, getattr(self, field_name))

    @classmethod
    def from_mapping(
        cls,
        values: dict[str, Any] | CorrelationSnapshot | None,
    ) -> CorrelationSnapshot:
        if values is None:
            return cls()
        if isinstance(values, CorrelationSnapshot):
            return values
        unknown_fields = set(values) - set(CORRELATION_FIELDS)
        if unknown_fields:
            raise KeyError(
                "Unknown correlation field(s): " + ", ".join(sorted(unknown_fields))
            )
        return cls(
            **{
                field: values.get(field)
                for field in CORRELATION_FIELDS
                if field in values
            }
        )

    def merge(
        self,
        values: dict[str, Any] | CorrelationSnapshot | None = None,
        **kwargs: Any,
    ) -> CorrelationSnapshot:
        merged = self.to_mapping(include_none=True)
        if values is not None:
            merged.update(_correlation_override_values(values))
        for key, value in kwargs.items():
            if key not in CORRELATION_FIELDS:
                raise KeyError(f"Unknown correlation field: {key}")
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
            if include_none or getattr(self, field) is not None
        }
        return values

    def to_event_db_kwargs(self) -> dict[str, Any]:
        """Return correlation fields supported by generic event rows."""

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
    """Generic event row intent before service-level redaction and persistence."""

    event_type: str
    message: str
    correlation: CorrelationSnapshot
    level: str = "info"
    logger_name: str | None = None
    status: str | None = None
    duration_ms: int | None = None
    error_type: str | None = None
    error_message: str | None = None
    payload_json: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class ObservedStageEvent:
    """Canonical stage/status pair used in event types, payloads, and logs."""

    stage: str
    status: str

    def __post_init__(self) -> None:
        _validate_stage_event_token("stage", self.stage)
        _validate_stage_event_token("status", self.status)

    @classmethod
    def from_record(cls, record: ObservabilityEventRecord) -> ObservedStageEvent:
        payload = record.payload_json
        if not isinstance(payload, dict):
            raise ValueError("Stage event record payload must be a mapping.")
        stage = payload.get("stage")
        payload_status = payload.get("status")
        if not isinstance(stage, str):
            raise TypeError("Stage event record payload stage must be a string.")
        if not isinstance(payload_status, str):
            raise TypeError("Stage event record payload status must be a string.")
        if record.status is not None and payload_status != record.status:
            raise ValueError("Stage event record status must match payload status.")
        return cls(stage=stage, status=payload_status)

    def event_type(self, prefix: str) -> str:
        if not isinstance(prefix, str):
            raise TypeError("stage event type prefix must be a string.")
        if prefix.strip() == "":
            raise ValueError("stage event type prefix must be a non-empty string.")
        return f"{prefix}.{self.stage}.{self.status}"

    def payload(
        self,
        *,
        include_duration_and_error: bool,
        duration_ms: int | None,
        error_type: str | None,
        error_message: str | None,
        payload_json: dict[str, Any] | None,
    ) -> dict[str, Any]:
        caller_payload = dict(payload_json or {})
        reserved_collisions = STAGE_EVENT_RESERVED_PAYLOAD_KEYS.intersection(
            caller_payload
        )
        if reserved_collisions:
            raise ValueError(
                "Stage event payload cannot override reserved field(s): "
                + ", ".join(sorted(reserved_collisions))
            )

        payload: dict[str, Any] = {"stage": self.stage, "status": self.status}
        if include_duration_and_error:
            if duration_ms is not None:
                payload["duration_ms"] = duration_ms
            if error_type is not None:
                payload["error_type"] = error_type
            if error_message is not None:
                payload["error_message"] = error_message
        payload.update(caller_payload)
        return payload


@dataclass(frozen=True, slots=True)
class LlmUsageMetrics:
    """Validated non-negative LLM accounting values for persistence and summaries."""

    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    total_tokens: int | None = None
    duration_ms: int | None = None
    cost: Decimal | int | float | str | None = None

    def __post_init__(self) -> None:
        input_tokens = _validate_optional_non_negative_int(
            "input_tokens", self.input_tokens
        )
        cached_input_tokens = _validate_optional_non_negative_int(
            "cached_input_tokens", self.cached_input_tokens
        )
        output_tokens = _validate_optional_non_negative_int(
            "output_tokens", self.output_tokens
        )
        reasoning_tokens = _validate_optional_non_negative_int(
            "reasoning_tokens", self.reasoning_tokens
        )
        total_tokens = _validate_optional_non_negative_int(
            "total_tokens", self.total_tokens
        )
        duration_ms = _validate_optional_non_negative_int(
            "duration_ms", self.duration_ms
        )
        cost = _normalize_optional_cost("cost", self.cost)

        derived_total = _validated_total_tokens(
            total_tokens=total_tokens,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

        object.__setattr__(self, "input_tokens", input_tokens)
        object.__setattr__(self, "cached_input_tokens", cached_input_tokens)
        object.__setattr__(self, "output_tokens", output_tokens)
        object.__setattr__(self, "reasoning_tokens", reasoning_tokens)
        object.__setattr__(self, "total_tokens", derived_total)
        object.__setattr__(self, "duration_ms", duration_ms)
        object.__setattr__(self, "cost", cost)

    def to_db_kwargs(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
            "cost": self.cost,
            "duration_ms": self.duration_ms,
        }


class _LlmUsageMetricsView:
    __slots__ = ()

    metrics: LlmUsageMetrics

    @property
    def input_tokens(self) -> int | None:
        return self.metrics.input_tokens

    @property
    def cached_input_tokens(self) -> int | None:
        return self.metrics.cached_input_tokens

    @property
    def output_tokens(self) -> int | None:
        return self.metrics.output_tokens

    @property
    def reasoning_tokens(self) -> int | None:
        return self.metrics.reasoning_tokens

    @property
    def total_tokens(self) -> int | None:
        return self.metrics.total_tokens

    @property
    def duration_ms(self) -> int | None:
        return self.metrics.duration_ms

    @property
    def cost(self) -> Decimal | None:
        return cast(Decimal | None, self.metrics.cost)


@dataclass(frozen=True, slots=True)
class LlmUsageRecord(_LlmUsageMetricsView):
    """Persistence-ready LLM usage event with normalized correlation context."""

    operation: str
    success: bool
    correlation: CorrelationSnapshot
    metrics: LlmUsageMetrics
    provider: str | None = None
    model: str | None = None
    cost_source: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    raw_usage_json: dict[str, Any] | None = None
    raw_response_metadata_json: dict[str, Any] | None = None
    observability_metadata_json: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class LlmUsageTelemetry(_LlmUsageMetricsView):
    """Observer-facing LLM usage payload before correlation is attached."""

    operation: str
    success: bool
    llm_call_id: str
    metrics: LlmUsageMetrics
    provider: str | None = None
    model: str | None = None
    cost_source: str | None = None
    error_type: str | None = None
    error_message: str | None = None
    raw_usage_json: dict[str, Any] | None = None
    raw_response_metadata_json: dict[str, Any] | None = None
    observability_metadata_json: dict[str, Any] | None = None


class LlmUsageObserver(Protocol):
    @property
    def operation(self) -> str: ...

    async def record_llm_usage(self, telemetry: LlmUsageTelemetry) -> None: ...


def _correlation_override_values(
    values: dict[str, Any] | CorrelationSnapshot,
) -> dict[str, Any]:
    if isinstance(values, CorrelationSnapshot):
        return values.to_mapping(include_none=True)
    unknown_fields = set(values) - set(CORRELATION_FIELDS)
    if unknown_fields:
        raise KeyError(
            "Unknown correlation field(s): " + ", ".join(sorted(unknown_fields))
        )
    return {field: values[field] for field in CORRELATION_FIELDS if field in values}


_STRING_CORRELATION_FIELDS = (
    "request_id",
    "parent_request_id",
    "celery_task_id",
    "pipeline_phase",
    "llm_call_id",
)
_UUID_CORRELATION_FIELDS = (
    "document_id",
    "project_id",
    "thread_id",
    "chat_message_id",
    "chat_turn_id",
)


def _validate_optional_non_negative_int(
    field_name: str,
    value: object,
) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field_name} must be int or None.")
    if value < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return value


def _normalize_optional_cost(
    field_name: str,
    value: object,
) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float | str | Decimal):
        raise TypeError(f"{field_name} must be Decimal, int, float, str, or None.")
    try:
        cost = value if isinstance(value, Decimal) else Decimal(str(value))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid decimal value.") from exc
    if not cost.is_finite():
        raise ValueError(f"{field_name} must be finite.")
    if cost < 0:
        raise ValueError(f"{field_name} must be non-negative.")
    return cost


def _validated_total_tokens(
    *,
    total_tokens: int | None,
    input_tokens: int | None,
    output_tokens: int | None,
) -> int | None:
    if total_tokens is None:
        if input_tokens is not None and output_tokens is not None:
            return input_tokens + output_tokens
        return None

    known_total = sum(
        value for value in (input_tokens, output_tokens) if value is not None
    )
    if total_tokens < known_total:
        raise ValueError(
            "total_tokens must be at least input_tokens plus output_tokens."
        )
    return total_tokens


def _validate_optional_str(field_name: str, value: object) -> None:
    if value is None:
        return
    if not isinstance(value, str):
        raise TypeError(f"{field_name} must be str or None.")
    if value.strip() == "":
        raise ValueError(f"{field_name} must be a non-empty string or None.")


def _validate_optional_uuid(field_name: str, value: object) -> None:
    if value is not None and not isinstance(value, UUID):
        raise TypeError(f"{field_name} must be UUID or None.")


def _validate_stage_event_token(field_name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"stage event {field_name} must be a string.")
    if _STAGE_EVENT_TOKEN_PATTERN.fullmatch(value) is None:
        raise ValueError(
            f"stage event {field_name} must be a non-empty safe event-name token."
        )
