from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import ColumnElement, Date, Select, case, cast, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.models import LlmUsageEvent
from app.observability.read_models import UsageGroupBy, cost_string, rounded_average


@dataclass(frozen=True, slots=True)
class UsageGroupSpec:
    name: UsageGroupBy
    build_query: Callable[[AsyncSession, list[Any], int], Select[Any]]
    response_mapper: Callable[[Any], dict[str, Any]]


async def query_usage_group(
    session: AsyncSession,
    where: list[Any],
    *,
    group_by: UsageGroupBy,
    limit: int,
) -> list[dict[str, Any]]:
    spec = USAGE_GROUPS[group_by]
    rows = await _execute_usage_group_query(session, spec, where, limit)
    return [spec.response_mapper(row) for row in rows]


async def _execute_usage_group_query(
    session: AsyncSession,
    spec: UsageGroupSpec,
    where: list[Any],
    limit: int,
) -> list[Any]:
    rows = (await session.execute(spec.build_query(session, where, limit))).all()
    return list(rows)


def _usage_group_select(
    where: list[Any],
    *select_columns: ColumnElement[Any],
) -> Select[Any]:
    return select(
        *select_columns,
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
        func.coalesce(func.sum(LlmUsageEvent.cost_usd), 0).label("total_cost_usd"),
        func.avg(LlmUsageEvent.duration_ms).label("average_duration_ms"),
    ).where(*where)


def _usage_group_values(row: Any) -> dict[str, Any]:
    return {
        "llm_call_count": row.llm_call_count or 0,
        "successful_call_count": row.successful_call_count or 0,
        "failed_call_count": row.failed_call_count or 0,
        "input_tokens": row.input_tokens or 0,
        "cached_input_tokens": row.cached_input_tokens or 0,
        "output_tokens": row.output_tokens or 0,
        "reasoning_tokens": row.reasoning_tokens or 0,
        "total_tokens": row.total_tokens or 0,
        "total_cost_usd": cost_string(row.total_cost_usd),
        "average_duration_ms": rounded_average(row.average_duration_ms),
    }


def _build_day_query(
    session: AsyncSession,
    where: list[Any],
    limit: int,
) -> Select[Any]:
    day = _utc_day_bucket(session)
    return (
        _usage_group_select(where, day.label("date"))
        .group_by(day)
        .order_by(day)
        .limit(limit)
    )


def _map_day(row: Any) -> dict[str, Any]:
    date_value = str(row.date)
    return {
        "group_by": "day",
        "key": date_value,
        "date": date_value,
        **_usage_group_values(row),
    }


def _build_model_query(
    session: AsyncSession,
    where: list[Any],
    limit: int,
) -> Select[Any]:
    del session
    return (
        _usage_group_select(
            where,
            LlmUsageEvent.provider.label("provider"),
            LlmUsageEvent.model.label("model"),
        )
        .group_by(LlmUsageEvent.provider, LlmUsageEvent.model)
        .order_by(desc("total_tokens"), desc("llm_call_count"))
        .limit(limit)
    )


def _map_model(row: Any) -> dict[str, Any]:
    provider_key = row.provider if row.provider is not None else "unknown_provider"
    model_key = row.model if row.model is not None else "unknown_model"
    return {
        "group_by": "model",
        "key": f"{provider_key}:{model_key}",
        "provider": row.provider,
        "model": row.model,
        **_usage_group_values(row),
    }


def _build_dimension_query(
    field_name: str,
) -> Callable[[AsyncSession, list[Any], int], Select[Any]]:
    def build_query(
        session: AsyncSession,
        where: list[Any],
        limit: int,
    ) -> Select[Any]:
        del session
        column = getattr(LlmUsageEvent, field_name)
        return (
            _usage_group_select(where, column.label(field_name))
            .group_by(column)
            .order_by(desc("total_tokens"), desc("llm_call_count"))
            .limit(limit)
        )

    return build_query


def _map_dimension(field_name: str) -> Callable[[Any], dict[str, Any]]:
    def map_row(row: Any) -> dict[str, Any]:
        value = getattr(row, field_name)
        return {
            "group_by": field_name,
            "key": value,
            field_name: value,
            **_usage_group_values(row),
        }

    return map_row


def _build_context_query(
    field_name: str,
) -> Callable[[AsyncSession, list[Any], int], Select[Any]]:
    def build_query(
        session: AsyncSession,
        where: list[Any],
        limit: int,
    ) -> Select[Any]:
        del session
        column = getattr(LlmUsageEvent, field_name)
        return (
            _usage_group_select([*where, column.is_not(None)], column.label(field_name))
            .group_by(column)
            .order_by(desc("total_tokens"), desc("llm_call_count"))
            .limit(limit)
        )

    return build_query


def _map_context(
    group_by: UsageGroupBy, field_name: str
) -> Callable[[Any], dict[str, Any]]:
    def map_row(row: Any) -> dict[str, Any]:
        value = getattr(row, field_name)
        return {
            "group_by": group_by,
            "key": value,
            "kind": group_by,
            field_name: value,
            **_usage_group_values(row),
        }

    return map_row


def _utc_day_bucket(session: AsyncSession) -> ColumnElement[Any]:
    bind = session.get_bind()
    if bind.dialect.name == "postgresql":
        return cast(func.timezone("UTC", LlmUsageEvent.created_at), Date)
    return func.date(LlmUsageEvent.created_at)


USAGE_GROUPS: dict[UsageGroupBy, UsageGroupSpec] = {
    "day": UsageGroupSpec(
        name="day",
        build_query=_build_day_query,
        response_mapper=_map_day,
    ),
    "model": UsageGroupSpec(
        name="model",
        build_query=_build_model_query,
        response_mapper=_map_model,
    ),
    "provider": UsageGroupSpec(
        name="provider",
        build_query=_build_dimension_query("provider"),
        response_mapper=_map_dimension("provider"),
    ),
    "operation": UsageGroupSpec(
        name="operation",
        build_query=_build_dimension_query("operation"),
        response_mapper=_map_dimension("operation"),
    ),
    "pipeline_phase": UsageGroupSpec(
        name="pipeline_phase",
        build_query=_build_dimension_query("pipeline_phase"),
        response_mapper=_map_dimension("pipeline_phase"),
    ),
    "document": UsageGroupSpec(
        name="document",
        build_query=_build_context_query("document_id"),
        response_mapper=_map_context("document", "document_id"),
    ),
    "thread": UsageGroupSpec(
        name="thread",
        build_query=_build_context_query("thread_id"),
        response_mapper=_map_context("thread", "thread_id"),
    ),
    "chat_turn": UsageGroupSpec(
        name="chat_turn",
        build_query=_build_context_query("chat_turn_id"),
        response_mapper=_map_context("chat_turn", "chat_turn_id"),
    ),
}
