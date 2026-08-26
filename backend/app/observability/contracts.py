"""Bounded diagnostic and LLM-accounting contracts shared by emitters."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import re
from typing import Any, Protocol
from uuid import UUID


type JsonScalar = str | int | float | bool | None
# Correlation fields are the bounded shared vocabulary copied into logs.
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

_DIAGNOSTIC_EVENT_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")
_ERROR_CODE_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.]{0,127}$")
_DIAGNOSTIC_LEVELS = frozenset(("debug", "info", "warning", "error"))


@dataclass(frozen=True, slots=True)
class CorrelationSnapshot:
    """Immutable diagnostic correlation context propagated across boundaries."""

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

    def to_logger_extra(
        self,
        *,
        allowed_fields: tuple[str, ...] = CORRELATION_FIELDS,
    ) -> dict[str, Any]:
        return self.to_mapping(allowed_fields=allowed_fields)


@dataclass(frozen=True, slots=True)
class DiagnosticEvent:
    """One bounded diagnostic intent shared by structured logs and metrics."""

    event_name: str
    correlation: CorrelationSnapshot
    level: str = "info"
    status: str | None = None
    duration_ms: int | None = None
    error_type: str | None = None
    failure_stage: str | None = None
    failure_code: str | None = None

    def __post_init__(self) -> None:
        validate_diagnostic_event_token("event_name", self.event_name)
        if self.level not in _DIAGNOSTIC_LEVELS:
            supported = ", ".join(sorted(_DIAGNOSTIC_LEVELS))
            raise ValueError(f"diagnostic event level must be one of: {supported}.")
        if self.status is not None:
            validate_diagnostic_event_token("status", self.status)
        _validate_optional_non_negative_int("duration_ms", self.duration_ms)
        if self.error_type is not None:
            validate_diagnostic_event_token("error_type", self.error_type)
        if self.failure_stage is not None:
            validate_diagnostic_event_token("failure_stage", self.failure_stage)
        if self.failure_code is not None:
            validate_diagnostic_event_token("failure_code", self.failure_code)


@dataclass(frozen=True, slots=True)
class LlmUsageMetrics:
    """Validated non-negative LLM accounting values for aggregate metrics."""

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


@dataclass(frozen=True, slots=True)
class LlmUsageRecord:
    """Normalized LLM usage intent with bounded correlation context."""

    operation: str
    success: bool
    correlation: CorrelationSnapshot
    metrics: LlmUsageMetrics
    error_type: str | None = None
    cancelled: bool = False

    def __post_init__(self) -> None:
        validate_diagnostic_event_token("operation", self.operation)
        if self.error_type is not None:
            validate_diagnostic_event_token("error_type", self.error_type)
        if not isinstance(self.cancelled, bool):
            raise TypeError("cancelled must be bool.")
        if self.success and self.cancelled:
            raise ValueError("A successful LLM usage record cannot be cancelled.")

    @property
    def outcome(self) -> str:
        if self.cancelled:
            return "cancelled"
        return "success" if self.success else "failure"


@dataclass(frozen=True, slots=True)
class LlmUsageTelemetry:
    """Observer-facing LLM usage payload before correlation is attached."""

    operation: str
    success: bool
    llm_call_id: str
    metrics: LlmUsageMetrics
    error_type: str | None = None
    cancelled: bool = False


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
    if len(value) > 255:
        raise ValueError(f"{field_name} must contain at most 255 characters.")


def _validate_optional_uuid(field_name: str, value: object) -> None:
    if value is not None and not isinstance(value, UUID):
        raise TypeError(f"{field_name} must be UUID or None.")


def validate_diagnostic_event_token(field_name: str, value: object) -> None:
    if not isinstance(value, str):
        raise TypeError(f"diagnostic event {field_name} must be a string.")
    pattern = (
        _ERROR_CODE_PATTERN
        if field_name == "error_type"
        else _DIAGNOSTIC_EVENT_TOKEN_PATTERN
    )
    if pattern.fullmatch(value) is None:
        raise ValueError(
            f"diagnostic event {field_name} must be a non-empty safe event-name token."
        )
