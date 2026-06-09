from __future__ import annotations

from decimal import Decimal
from typing import Any

from sqlalchemy import case, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.models import LlmUsageEvent, ObservabilityEvent
from app.observability.read_models import (
    ObservabilityTimelineFilters,
    ObservabilityUsageFilters,
    UsageGroupBy,
    ZERO_COST,
    cost_string,
    optional_cost_string,
    rounded_average,
)
from app.observability.safe_payload import project_safe_payload
from app.observability import usage_groups


class ObservabilityQueryService:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def list_timeline(
        self,
        filters: ObservabilityTimelineFilters,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        if filters.kind in (None, "event"):
            events = await self._list_observability_events(filters)
            items.extend(_timeline_event_item(event) for event in events)
        if filters.kind in (None, "llm_usage"):
            usage_events = await self._list_llm_usage_timeline(filters)
            items.extend(_timeline_llm_usage_item(event) for event in usage_events)

        items.sort(key=lambda item: (item["created_at"], item["kind"], str(item["id"])))
        items = items[: filters.limit]
        return {
            "items": items,
            "summary": _timeline_summary(items),
        }

    async def usage_summary(
        self,
        filters: ObservabilityUsageFilters,
        *,
        group_by: UsageGroupBy = "day",
        group_limit: int = 100,
    ) -> dict[str, Any]:
        where = _usage_filters(filters)
        totals = await self._usage_totals(where)
        groups = await usage_groups.query_usage_group(
            self.session,
            where,
            group_by=group_by,
            limit=group_limit,
        )
        return {
            "range": {
                "since": filters.since,
                "until": filters.until,
            },
            "totals": totals,
            "groups": groups,
        }

    async def _list_observability_events(
        self,
        filters: ObservabilityTimelineFilters,
    ) -> list[ObservabilityEvent]:
        stmt = (
            select(ObservabilityEvent)
            .where(*_event_timeline_filters(filters))
            .order_by(ObservabilityEvent.created_at, ObservabilityEvent.id)
            .limit(filters.limit)
        )
        return list((await self.session.scalars(stmt)).all())

    async def _list_llm_usage_timeline(
        self,
        filters: ObservabilityTimelineFilters,
    ) -> list[LlmUsageEvent]:
        where = _llm_timeline_filters(filters)
        if where is None:
            return []
        stmt = (
            select(LlmUsageEvent)
            .where(*where)
            .order_by(LlmUsageEvent.created_at, LlmUsageEvent.id)
            .limit(filters.limit)
        )
        return list((await self.session.scalars(stmt)).all())

    async def _usage_totals(self, where: list[Any]) -> dict[str, Any]:
        stmt = select(
            func.count(LlmUsageEvent.id).label("llm_call_count"),
            func.sum(case((LlmUsageEvent.success.is_(True), 1), else_=0)).label(
                "successful_call_count"
            ),
            func.sum(case((LlmUsageEvent.success.is_(False), 1), else_=0)).label(
                "failed_call_count"
            ),
            func.coalesce(func.sum(LlmUsageEvent.input_tokens), 0).label(
                "input_tokens"
            ),
            func.coalesce(func.sum(LlmUsageEvent.cached_input_tokens), 0).label(
                "cached_input_tokens"
            ),
            func.coalesce(func.sum(LlmUsageEvent.output_tokens), 0).label(
                "output_tokens"
            ),
            func.coalesce(func.sum(LlmUsageEvent.reasoning_tokens), 0).label(
                "reasoning_tokens"
            ),
            func.coalesce(func.sum(LlmUsageEvent.total_tokens), 0).label(
                "total_tokens"
            ),
            func.coalesce(func.sum(LlmUsageEvent.cost_usd), 0).label("total_cost_usd"),
            func.avg(LlmUsageEvent.duration_ms).label("average_duration_ms"),
        ).where(*where)
        row = (await self.session.execute(stmt)).one()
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


def _event_timeline_filters(filters: ObservabilityTimelineFilters) -> list[Any]:
    where = _shared_filters(ObservabilityEvent, filters)
    if filters.level is not None:
        where.append(ObservabilityEvent.level == filters.level)
    if filters.status is not None:
        where.append(ObservabilityEvent.status == filters.status)
    if filters.event_type is not None:
        where.append(ObservabilityEvent.event_type == filters.event_type)
    return where


def _llm_timeline_filters(
    filters: ObservabilityTimelineFilters,
) -> list[Any] | None:
    if (
        filters.level is not None
        or filters.status is not None
        or filters.event_type is not None
    ):
        return None
    return _shared_filters(LlmUsageEvent, filters)


def _shared_filters(
    model: type[ObservabilityEvent] | type[LlmUsageEvent],
    filters: ObservabilityTimelineFilters,
) -> list[Any]:
    where: list[Any] = []
    if filters.request_id is not None:
        where.append(
            or_(
                model.request_id == filters.request_id,
                model.parent_request_id == filters.request_id,
            )
        )
    for field_name in (
        "document_id",
        "project_id",
        "thread_id",
        "chat_message_id",
        "chat_turn_id",
        "pipeline_phase",
    ):
        value = getattr(filters, field_name)
        if value is not None:
            where.append(getattr(model, field_name) == value)
    if filters.since is not None:
        where.append(model.created_at >= filters.since)
    if filters.until is not None:
        where.append(model.created_at < filters.until)
    return where


def _usage_filters(filters: ObservabilityUsageFilters) -> list[Any]:
    where: list[Any] = []
    if filters.request_id is not None:
        where.append(
            or_(
                LlmUsageEvent.request_id == filters.request_id,
                LlmUsageEvent.parent_request_id == filters.request_id,
            )
        )
    for field_name in (
        "document_id",
        "project_id",
        "thread_id",
        "chat_turn_id",
        "pipeline_phase",
        "operation",
        "provider",
        "model",
    ):
        value = getattr(filters, field_name)
        if value is not None:
            where.append(getattr(LlmUsageEvent, field_name) == value)
    if filters.since is not None:
        where.append(LlmUsageEvent.created_at >= filters.since)
    if filters.until is not None:
        where.append(LlmUsageEvent.created_at < filters.until)
    return where


def _timeline_event_item(event: ObservabilityEvent) -> dict[str, Any]:
    return {
        "kind": "event",
        "id": event.id,
        "created_at": event.created_at,
        "event_type": event.event_type,
        "level": event.level,
        "status": event.status,
        "message": event.message,
        "request_id": event.request_id,
        "parent_request_id": event.parent_request_id,
        "celery_task_id": event.celery_task_id,
        "document_id": event.document_id,
        "project_id": event.project_id,
        "thread_id": event.thread_id,
        "chat_message_id": event.chat_message_id,
        "chat_turn_id": event.chat_turn_id,
        "pipeline_phase": event.pipeline_phase,
        "duration_ms": event.duration_ms,
        "error_type": event.error_type,
        "safe_payload": project_safe_payload(event.payload_json),
    }


def _timeline_llm_usage_item(event: LlmUsageEvent) -> dict[str, Any]:
    return {
        "kind": "llm_usage",
        "id": event.id,
        "created_at": event.created_at,
        "operation": event.operation,
        "success": event.success,
        "provider": event.provider,
        "model": event.model,
        "llm_call_id": event.llm_call_id,
        "request_id": event.request_id,
        "parent_request_id": event.parent_request_id,
        "celery_task_id": event.celery_task_id,
        "document_id": event.document_id,
        "project_id": event.project_id,
        "thread_id": event.thread_id,
        "chat_message_id": event.chat_message_id,
        "chat_turn_id": event.chat_turn_id,
        "pipeline_phase": event.pipeline_phase,
        "duration_ms": event.duration_ms,
        "input_tokens": event.input_tokens,
        "cached_input_tokens": event.cached_input_tokens,
        "output_tokens": event.output_tokens,
        "reasoning_tokens": event.reasoning_tokens,
        "total_tokens": event.total_tokens,
        "cost_usd": optional_cost_string(event.cost_usd),
        "cost_source": event.cost_source,
        "error_type": event.error_type,
    }


def _timeline_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    event_count = sum(1 for item in items if item["kind"] == "event")
    usage_items = [item for item in items if item["kind"] == "llm_usage"]
    return {
        "event_count": event_count,
        "llm_usage_count": len(usage_items),
        "llm_success_count": sum(1 for item in usage_items if item["success"]),
        "llm_failure_count": sum(1 for item in usage_items if not item["success"]),
        "total_tokens": sum(item.get("total_tokens") or 0 for item in usage_items),
        "total_cost_usd": cost_string(
            sum(
                (
                    Decimal(item["cost_usd"])
                    for item in usage_items
                    if item.get("cost_usd") is not None
                ),
                ZERO_COST,
            )
        ),
    }
