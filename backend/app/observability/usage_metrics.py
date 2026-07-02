"""Shared SQL aggregate and formatting helpers for LLM usage summaries.

Usage APIs serialize costs as fixed 8-decimal strings so clients do not depend
on database Decimal objects or JSON floating-point behavior.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import ColumnElement, case, func

from app.observability.models import LlmUsageEvent

ZERO_COST = Decimal("0.00000000")
COST_QUANT = Decimal("0.00000001")
UsageNumeric = int | float | str | Decimal

USAGE_AGGREGATE_LABELS = (
    "llm_call_count",
    "successful_call_count",
    "failed_call_count",
    "input_tokens",
    "cached_input_tokens",
    "output_tokens",
    "reasoning_tokens",
    "total_tokens",
    "total_cost",
    "average_duration_ms",
)


def usage_aggregate_columns() -> tuple[ColumnElement[Any], ...]:
    return (
        func.count(LlmUsageEvent.id).label("llm_call_count"),
        func.sum(case((LlmUsageEvent.success.is_(True), 1), else_=0)).label(
            "successful_call_count"
        ),
        func.sum(case((LlmUsageEvent.success.is_(False), 1), else_=0)).label(
            "failed_call_count"
        ),
        func.coalesce(func.sum(LlmUsageEvent.input_tokens), 0).label("input_tokens"),
        func.coalesce(func.sum(LlmUsageEvent.cached_input_tokens), 0).label(
            "cached_input_tokens"
        ),
        func.coalesce(func.sum(LlmUsageEvent.output_tokens), 0).label("output_tokens"),
        func.coalesce(func.sum(LlmUsageEvent.reasoning_tokens), 0).label(
            "reasoning_tokens"
        ),
        func.coalesce(func.sum(LlmUsageEvent.total_tokens), 0).label("total_tokens"),
        func.coalesce(func.sum(LlmUsageEvent.cost), 0).label("total_cost"),
        func.avg(LlmUsageEvent.duration_ms).label("average_duration_ms"),
    )


def map_usage_aggregate_row(row: Any) -> dict[str, Any]:
    return {
        "llm_call_count": row.llm_call_count or 0,
        "successful_call_count": row.successful_call_count or 0,
        "failed_call_count": row.failed_call_count or 0,
        "input_tokens": row.input_tokens or 0,
        "cached_input_tokens": row.cached_input_tokens or 0,
        "output_tokens": row.output_tokens or 0,
        "reasoning_tokens": row.reasoning_tokens or 0,
        "total_tokens": row.total_tokens or 0,
        "total_cost": cost_string(row.total_cost),
        "average_duration_ms": rounded_average(row.average_duration_ms),
    }


def optional_cost_string(value: object | None) -> str | None:
    if value is None:
        return None
    return cost_string(value)


def cost_string(value: object) -> str:
    numeric_value = _usage_numeric(value)
    if isinstance(numeric_value, Decimal):
        decimal_value = numeric_value
    else:
        decimal_value = Decimal(str(numeric_value))
    return format(decimal_value.quantize(COST_QUANT), "f")


def rounded_average(value: object | None) -> int | None:
    if value is None:
        return None
    return round(float(_usage_numeric(value)))


def _usage_numeric(value: object) -> UsageNumeric:
    if isinstance(value, bool):
        raise TypeError("Usage aggregate numeric values must not be bool.")
    if isinstance(value, int | float | str | Decimal):
        return value
    raise TypeError(
        "Usage aggregate numeric values must be int, float, str, or Decimal."
    )
