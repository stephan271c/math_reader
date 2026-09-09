"""Provider-neutral LLM usage values and async accounting observer contract.

Processing emits these values; application adapters attach correlation and own
logging, aggregate metrics, and persistence.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Protocol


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
