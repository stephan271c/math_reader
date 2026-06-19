from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, cast as type_cast

from sqlalchemy import ColumnElement, Date, Select, cast, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability import usage_metrics
from app.observability.models import LlmUsageEvent


class UsageGroupBy(StrEnum):
    DAY = "day"
    MODEL = "model"
    PROVIDER = "provider"
    OPERATION = "operation"
    PIPELINE_PHASE = "pipeline_phase"
    DOCUMENT = "document"
    THREAD = "thread"
    CHAT_TURN = "chat_turn"


@dataclass(frozen=True, slots=True)
class UsageGroupColumns:
    select_columns: tuple[ColumnElement[Any], ...]
    group_by_columns: tuple[ColumnElement[Any], ...]
    exclude_null_column: ColumnElement[Any] | None = None
    order_by_columns: tuple[ColumnElement[Any], ...] = ()


@dataclass(frozen=True, slots=True)
class UsageGroupSpec:
    name: UsageGroupBy
    columns: Callable[[AsyncSession], UsageGroupColumns]
    response_mapper: Callable[[Any], dict[str, Any]]
    selected_extra_columns: tuple[str, ...] = ()
    excludes_null_identity_values: bool = False
    key_disambiguation: str | None = None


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
    rows = (
        await session.execute(build_usage_group_query(session, spec, where, limit))
    ).all()
    return list(rows)


def build_usage_group_query(
    session: AsyncSession,
    spec: UsageGroupSpec,
    where: list[Any],
    limit: int,
) -> Select[Any]:
    columns = spec.columns(session)
    group_where = list(where)
    if columns.exclude_null_column is not None:
        group_where.append(columns.exclude_null_column.is_not(None))

    order_by_columns = columns.order_by_columns or (
        desc("total_tokens"),
        desc("llm_call_count"),
    )
    return (
        select(*columns.select_columns, *usage_metrics.usage_aggregate_columns())
        .where(*group_where)
        .group_by(*columns.group_by_columns)
        .order_by(*order_by_columns)
        .limit(limit)
    )


def supported_usage_group_values() -> tuple[str, ...]:
    return tuple(group.value for group in USAGE_GROUPS)


def utc_day_bucket_expression(dialect_name: str) -> ColumnElement[Any]:
    if dialect_name == "postgresql":
        return cast(func.timezone("UTC", LlmUsageEvent.created_at), Date)
    return func.date(LlmUsageEvent.created_at)


def _day_columns(session: AsyncSession) -> UsageGroupColumns:
    day = _utc_day_bucket(session)
    return UsageGroupColumns(
        select_columns=(day.label("date"),),
        group_by_columns=(day,),
        order_by_columns=(day,),
    )


def _model_columns(session: AsyncSession) -> UsageGroupColumns:
    del session
    provider = _column_expression(LlmUsageEvent.provider)
    model = _column_expression(LlmUsageEvent.model)
    return UsageGroupColumns(
        select_columns=(
            provider.label("provider"),
            model.label("model"),
        ),
        group_by_columns=(provider, model),
    )


def _dimension_columns(field_name: str) -> Callable[[AsyncSession], UsageGroupColumns]:
    def build_columns(session: AsyncSession) -> UsageGroupColumns:
        del session
        column = _column_expression(getattr(LlmUsageEvent, field_name))
        return UsageGroupColumns(
            select_columns=(column.label(field_name),),
            group_by_columns=(column,),
        )

    return build_columns


def _context_columns(field_name: str) -> Callable[[AsyncSession], UsageGroupColumns]:
    def build_columns(session: AsyncSession) -> UsageGroupColumns:
        del session
        column = _column_expression(getattr(LlmUsageEvent, field_name))
        return UsageGroupColumns(
            select_columns=(column.label(field_name),),
            group_by_columns=(column,),
            exclude_null_column=column,
        )

    return build_columns


def _column_expression(column: Any) -> ColumnElement[Any]:
    return type_cast(ColumnElement[Any], column)


def _map_day(row: Any) -> dict[str, Any]:
    date_value = str(row.date)
    return {
        "group_by": UsageGroupBy.DAY.value,
        "key": date_value,
        "date": date_value,
        **usage_metrics.map_usage_aggregate_row(row),
    }


def _map_model(row: Any) -> dict[str, Any]:
    provider_key = row.provider if row.provider is not None else "unknown_provider"
    model_key = row.model if row.model is not None else "unknown_model"
    return {
        "group_by": UsageGroupBy.MODEL.value,
        "key": f"{provider_key}:{model_key}",
        "provider": row.provider,
        "model": row.model,
        **usage_metrics.map_usage_aggregate_row(row),
    }


def _map_dimension(
    group_by: UsageGroupBy, field_name: str
) -> Callable[[Any], dict[str, Any]]:
    def map_row(row: Any) -> dict[str, Any]:
        value = getattr(row, field_name)
        return {
            "group_by": group_by.value,
            "key": value,
            field_name: value,
            **usage_metrics.map_usage_aggregate_row(row),
        }

    return map_row


def _map_context(
    group_by: UsageGroupBy, field_name: str
) -> Callable[[Any], dict[str, Any]]:
    def map_row(row: Any) -> dict[str, Any]:
        value = getattr(row, field_name)
        return {
            "group_by": group_by.value,
            "key": value,
            "kind": group_by.value,
            field_name: value,
            **usage_metrics.map_usage_aggregate_row(row),
        }

    return map_row


def _utc_day_bucket(session: AsyncSession) -> ColumnElement[Any]:
    bind = session.get_bind()
    return utc_day_bucket_expression(bind.dialect.name)


USAGE_GROUPS: dict[UsageGroupBy, UsageGroupSpec] = {
    UsageGroupBy.DAY: UsageGroupSpec(
        name=UsageGroupBy.DAY,
        columns=_day_columns,
        response_mapper=_map_day,
        selected_extra_columns=("date",),
    ),
    UsageGroupBy.MODEL: UsageGroupSpec(
        name=UsageGroupBy.MODEL,
        columns=_model_columns,
        response_mapper=_map_model,
        selected_extra_columns=("provider", "model"),
        key_disambiguation="provider:model",
    ),
    UsageGroupBy.PROVIDER: UsageGroupSpec(
        name=UsageGroupBy.PROVIDER,
        columns=_dimension_columns("provider"),
        response_mapper=_map_dimension(UsageGroupBy.PROVIDER, "provider"),
        selected_extra_columns=("provider",),
    ),
    UsageGroupBy.OPERATION: UsageGroupSpec(
        name=UsageGroupBy.OPERATION,
        columns=_dimension_columns("operation"),
        response_mapper=_map_dimension(UsageGroupBy.OPERATION, "operation"),
        selected_extra_columns=("operation",),
    ),
    UsageGroupBy.PIPELINE_PHASE: UsageGroupSpec(
        name=UsageGroupBy.PIPELINE_PHASE,
        columns=_dimension_columns("pipeline_phase"),
        response_mapper=_map_dimension(UsageGroupBy.PIPELINE_PHASE, "pipeline_phase"),
        selected_extra_columns=("pipeline_phase",),
    ),
    UsageGroupBy.DOCUMENT: UsageGroupSpec(
        name=UsageGroupBy.DOCUMENT,
        columns=_context_columns("document_id"),
        response_mapper=_map_context(UsageGroupBy.DOCUMENT, "document_id"),
        selected_extra_columns=("kind", "document_id"),
        excludes_null_identity_values=True,
    ),
    UsageGroupBy.THREAD: UsageGroupSpec(
        name=UsageGroupBy.THREAD,
        columns=_context_columns("thread_id"),
        response_mapper=_map_context(UsageGroupBy.THREAD, "thread_id"),
        selected_extra_columns=("kind", "thread_id"),
        excludes_null_identity_values=True,
    ),
    UsageGroupBy.CHAT_TURN: UsageGroupSpec(
        name=UsageGroupBy.CHAT_TURN,
        columns=_context_columns("chat_turn_id"),
        response_mapper=_map_context(UsageGroupBy.CHAT_TURN, "chat_turn_id"),
        selected_extra_columns=("kind", "chat_turn_id"),
        excludes_null_identity_values=True,
    ),
}
