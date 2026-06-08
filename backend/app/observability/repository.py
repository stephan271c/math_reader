from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
import math
import re
from typing import Any
from typing import Literal
from uuid import UUID

from sqlalchemy import Select, case, delete, desc, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.observability.models import LlmUsageEvent, ObservabilityEvent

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

_ZERO_COST = Decimal("0.00000000")
_COST_QUANT = Decimal("0.00000001")
_SAFE_PAYLOAD_KEYS = frozenset(
    (
        "alignment_rebuilt",
        "block_count",
        "cached_chunk_count",
        "cached_chunk_ids",
        "chunk_count",
        "chunk_id",
        "chunk_index",
        "chunk_total",
        "client_host",
        "completed",
        "duration_ms",
        "embedding_count",
        "embedding_model",
        "error_type",
        "failed",
        "llm_call_id",
        "method",
        "missing_document",
        "oversized_chunk_count",
        "page_count",
        "parent_request_id",
        "path",
        "provider",
        "retry_attempt",
        "route_path",
        "slow",
        "stage",
        "status",
        "status_code",
        "statement_count",
        "total",
        "upsert_count",
        "vector_write_count",
        "verify_generation",
    )
)
_UNSAFE_STRING_MARKERS = (
    "bearer ",
    "api_key",
    "apikey",
    "authorization:",
    "completion",
    "markdown",
    "password",
    "prompt",
    "secret",
    "source_pdf",
    "token",
)
_SAFE_TOKEN_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:/@+-]{0,127}$")
_SAFE_PATH_PATTERN = re.compile(r"^/[A-Za-z0-9._~!$&'()*+,;=:@%/{}/-]{0,511}$")
_BOOLEAN_PAYLOAD_KEYS = frozenset(
    (
        "alignment_rebuilt",
        "failed",
        "missing_document",
        "slow",
        "verify_generation",
    )
)
_NUMERIC_PAYLOAD_KEYS = frozenset(
    (
        "block_count",
        "cached_chunk_count",
        "chunk_count",
        "chunk_index",
        "chunk_total",
        "completed",
        "duration_ms",
        "embedding_count",
        "oversized_chunk_count",
        "page_count",
        "retry_attempt",
        "status_code",
        "statement_count",
        "total",
        "upsert_count",
        "vector_write_count",
    )
)
_STRING_PAYLOAD_KEYS = frozenset(
    (
        "chunk_id",
        "client_host",
        "embedding_model",
        "error_type",
        "llm_call_id",
        "method",
        "parent_request_id",
        "path",
        "provider",
        "route_path",
        "stage",
        "status",
    )
)
_STRING_LIST_PAYLOAD_KEYS = frozenset(("cached_chunk_ids",))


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


class ObservabilityRepository:
    def __init__(self, session: AsyncSession) -> None:
        self.session = session

    async def record_event(
        self,
        *,
        level: str,
        event_type: str,
        message: str,
        logger_name: str | None = None,
        request_id: str | None = None,
        parent_request_id: str | None = None,
        celery_task_id: str | None = None,
        document_id: object | None = None,
        project_id: object | None = None,
        thread_id: object | None = None,
        chat_message_id: object | None = None,
        chat_turn_id: object | None = None,
        pipeline_phase: str | None = None,
        status: str | None = None,
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        payload_json: dict[str, Any] | None = None,
    ) -> ObservabilityEvent:
        event = ObservabilityEvent(
            level=level,
            event_type=event_type,
            message=message,
            logger_name=logger_name,
            request_id=request_id,
            parent_request_id=parent_request_id,
            celery_task_id=celery_task_id,
            document_id=document_id,
            project_id=project_id,
            thread_id=thread_id,
            chat_message_id=chat_message_id,
            chat_turn_id=chat_turn_id,
            pipeline_phase=pipeline_phase,
            status=status,
            duration_ms=duration_ms,
            error_type=error_type,
            error_message=error_message,
            payload_json=payload_json,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def record_llm_usage(
        self,
        *,
        operation: str,
        success: bool,
        request_id: str | None = None,
        parent_request_id: str | None = None,
        celery_task_id: str | None = None,
        document_id: object | None = None,
        project_id: object | None = None,
        thread_id: object | None = None,
        chat_message_id: object | None = None,
        chat_turn_id: object | None = None,
        pipeline_phase: str | None = None,
        llm_call_id: str | None = None,
        provider: str | None = None,
        model: str | None = None,
        input_tokens: int | None = None,
        cached_input_tokens: int | None = None,
        output_tokens: int | None = None,
        reasoning_tokens: int | None = None,
        total_tokens: int | None = None,
        cost_usd: Decimal | None = None,
        cost_source: str | None = None,
        currency: str = "USD",
        duration_ms: int | None = None,
        error_type: str | None = None,
        error_message: str | None = None,
        raw_usage_json: dict[str, Any] | None = None,
        raw_response_metadata_json: dict[str, Any] | None = None,
        observability_metadata_json: dict[str, Any] | None = None,
    ) -> LlmUsageEvent:
        event = LlmUsageEvent(
            request_id=request_id,
            parent_request_id=parent_request_id,
            celery_task_id=celery_task_id,
            document_id=document_id,
            project_id=project_id,
            thread_id=thread_id,
            chat_message_id=chat_message_id,
            chat_turn_id=chat_turn_id,
            pipeline_phase=pipeline_phase,
            llm_call_id=llm_call_id,
            operation=operation,
            provider=provider,
            model=model,
            input_tokens=input_tokens,
            cached_input_tokens=cached_input_tokens,
            output_tokens=output_tokens,
            reasoning_tokens=reasoning_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            cost_source=cost_source,
            currency=currency,
            duration_ms=duration_ms,
            success=success,
            error_type=error_type,
            error_message=error_message,
            raw_usage_json=raw_usage_json,
            raw_response_metadata_json=raw_response_metadata_json,
            observability_metadata_json=observability_metadata_json,
        )
        self.session.add(event)
        await self.session.flush()
        return event

    async def delete_observability_events_before(self, cutoff: datetime) -> int:
        result = await self.session.execute(
            delete(ObservabilityEvent).where(ObservabilityEvent.created_at < cutoff)
        )
        return result.rowcount or 0

    async def delete_llm_usage_events_before(self, cutoff: datetime) -> int:
        result = await self.session.execute(
            delete(LlmUsageEvent).where(LlmUsageEvent.created_at < cutoff)
        )
        return result.rowcount or 0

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
        group_by: UsageGroupBy | None = None,
    ) -> dict[str, Any]:
        where = _usage_filters(filters)
        totals = await self._usage_totals(where)
        by_day = await self._usage_group_by_day(where)
        by_model = await self._usage_group_by_model(where)
        by_provider = await self._usage_group_by_field("provider", where)
        by_operation = await self._usage_group_by_field("operation", where)
        by_pipeline_phase = await self._usage_group_by_field("pipeline_phase", where)
        top_usage_contexts = await self._top_usage_contexts(where)
        selected_context_groups = (
            await self._usage_group_by_context(group_by, where)
            if group_by in ("document", "thread", "chat_turn")
            else []
        )
        return {
            "range": {
                "since": filters.since,
                "until": filters.until,
            },
            "totals": totals,
            "by_day": by_day,
            "by_model": by_model,
            "by_provider": by_provider,
            "by_operation": by_operation,
            "by_pipeline_phase": by_pipeline_phase,
            "top_usage_contexts": top_usage_contexts,
            "groups": _selected_groups(
                group_by=group_by,
                by_day=by_day,
                by_model=by_model,
                by_provider=by_provider,
                by_operation=by_operation,
                by_pipeline_phase=by_pipeline_phase,
                selected_context_groups=selected_context_groups,
            ),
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
            "total_cost_usd": _cost_string(row.total_cost_usd),
            "average_duration_ms": _rounded_average(row.average_duration_ms),
        }

    async def _usage_group_by_day(self, where: list[Any]) -> list[dict[str, Any]]:
        day = func.date(LlmUsageEvent.created_at)
        stmt = _usage_group_select(day.label("date"), where).group_by(day).order_by(day)
        rows = (await self.session.execute(stmt)).all()
        return [
            {
                "date": str(row.date),
                **_usage_group_values(row),
            }
            for row in rows
        ]

    async def _usage_group_by_model(self, where: list[Any]) -> list[dict[str, Any]]:
        stmt = (
            _usage_group_select(
                LlmUsageEvent.model.label("model"),
                where,
                LlmUsageEvent.provider.label("provider"),
            )
            .group_by(LlmUsageEvent.model, LlmUsageEvent.provider)
            .order_by(desc("total_tokens"), desc("llm_call_count"))
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            {
                "model": row.model,
                "provider": row.provider,
                **_usage_group_values(row),
            }
            for row in rows
        ]

    async def _usage_group_by_field(
        self,
        field_name: Literal["provider", "operation", "pipeline_phase"],
        where: list[Any],
    ) -> list[dict[str, Any]]:
        column = getattr(LlmUsageEvent, field_name)
        stmt = (
            _usage_group_select(column.label(field_name), where)
            .group_by(column)
            .order_by(desc("total_tokens"), desc("llm_call_count"))
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            {
                field_name: getattr(row, field_name),
                **_usage_group_values(row),
            }
            for row in rows
        ]

    async def _top_usage_contexts(self, where: list[Any]) -> list[dict[str, Any]]:
        contexts: list[dict[str, Any]] = []
        for kind, field_name in (
            ("document", "document_id"),
            ("thread", "thread_id"),
            ("chat_turn", "chat_turn_id"),
        ):
            column = getattr(LlmUsageEvent, field_name)
            stmt = (
                _usage_group_select(
                    column.label(field_name),
                    [*where, column.is_not(None)],
                )
                .group_by(column)
                .order_by(desc("total_tokens"), desc("llm_call_count"))
                .limit(10)
            )
            rows = (await self.session.execute(stmt)).all()
            contexts.extend(
                {
                    "kind": kind,
                    field_name: getattr(row, field_name),
                    **_usage_group_values(row),
                }
                for row in rows
            )
        contexts.sort(
            key=lambda item: (
                item["total_tokens"],
                Decimal(item["total_cost_usd"]),
                item["llm_call_count"],
            ),
            reverse=True,
        )
        return contexts[:10]

    async def _usage_group_by_context(
        self,
        group_by: UsageGroupBy,
        where: list[Any],
    ) -> list[dict[str, Any]]:
        field_name = {
            "document": "document_id",
            "thread": "thread_id",
            "chat_turn": "chat_turn_id",
        }[group_by]
        column = getattr(LlmUsageEvent, field_name)
        stmt = (
            _usage_group_select(
                column.label(field_name),
                [*where, column.is_not(None)],
            )
            .group_by(column)
            .order_by(desc("total_tokens"), desc("llm_call_count"))
        )
        rows = (await self.session.execute(stmt)).all()
        return [
            {
                "group_by": group_by,
                "kind": group_by,
                "key": getattr(row, field_name),
                field_name: getattr(row, field_name),
                **_usage_group_values(row),
            }
            for row in rows
        ]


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
        "safe_payload": _safe_payload(event.payload_json),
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
        "cost_usd": _optional_cost_string(event.cost_usd),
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
        "total_cost_usd": _cost_string(
            sum(
                (
                    Decimal(item["cost_usd"])
                    for item in usage_items
                    if item.get("cost_usd") is not None
                ),
                _ZERO_COST,
            )
        ),
    }


def _usage_group_select(
    key_column: Any,
    where: list[Any],
    *extra_columns: Any,
) -> Select[Any]:
    return select(
        key_column,
        *extra_columns,
        func.count(LlmUsageEvent.id).label("llm_call_count"),
        func.sum(case((LlmUsageEvent.success.is_(True), 1), else_=0)).label(
            "successful_call_count"
        ),
        func.sum(case((LlmUsageEvent.success.is_(False), 1), else_=0)).label(
            "failed_call_count"
        ),
        func.coalesce(func.sum(LlmUsageEvent.total_tokens), 0).label("total_tokens"),
        func.coalesce(func.sum(LlmUsageEvent.cost_usd), 0).label("total_cost_usd"),
    ).where(*where)


def _usage_group_values(row: Any) -> dict[str, Any]:
    return {
        "llm_call_count": row.llm_call_count or 0,
        "successful_call_count": row.successful_call_count or 0,
        "failed_call_count": row.failed_call_count or 0,
        "total_tokens": row.total_tokens or 0,
        "total_cost_usd": _cost_string(row.total_cost_usd),
    }


def _selected_groups(
    *,
    group_by: UsageGroupBy | None,
    by_day: list[dict[str, Any]],
    by_model: list[dict[str, Any]],
    by_provider: list[dict[str, Any]],
    by_operation: list[dict[str, Any]],
    by_pipeline_phase: list[dict[str, Any]],
    selected_context_groups: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if group_by is None:
        return []
    if group_by == "day":
        return [{"group_by": "day", "key": row["date"], **row} for row in by_day]
    if group_by == "model":
        return [{"group_by": "model", "key": row["model"], **row} for row in by_model]
    if group_by == "provider":
        return [
            {"group_by": "provider", "key": row["provider"], **row}
            for row in by_provider
        ]
    if group_by == "operation":
        return [
            {"group_by": "operation", "key": row["operation"], **row}
            for row in by_operation
        ]
    if group_by == "pipeline_phase":
        return [
            {"group_by": "pipeline_phase", "key": row["pipeline_phase"], **row}
            for row in by_pipeline_phase
        ]
    return selected_context_groups


def _safe_payload(payload: dict[str, Any] | None) -> dict[str, Any] | None:
    if payload is None:
        return None
    sanitized: dict[str, Any] = {}
    for key, value in payload.items():
        safe_key = str(key)
        if safe_key not in _SAFE_PAYLOAD_KEYS:
            continue
        safe_value = _safe_payload_value(safe_key, value)
        if safe_value is _UNSAFE_PAYLOAD_VALUE:
            continue
        sanitized[safe_key] = safe_value
    return sanitized or None


_UNSAFE_PAYLOAD_VALUE = object()


def _safe_payload_value(key: str, value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, bool):
        return value if key in _BOOLEAN_PAYLOAD_KEYS else _UNSAFE_PAYLOAD_VALUE
    if isinstance(value, int):
        return value if key in _NUMERIC_PAYLOAD_KEYS else _UNSAFE_PAYLOAD_VALUE
    if isinstance(value, float):
        if key in _NUMERIC_PAYLOAD_KEYS and math.isfinite(value):
            return value
        return _UNSAFE_PAYLOAD_VALUE
    if isinstance(value, str):
        if key not in _STRING_PAYLOAD_KEYS or not _is_safe_string(key, value):
            return _UNSAFE_PAYLOAD_VALUE
        return value
    if isinstance(value, Decimal | UUID):
        return str(value) if key in _STRING_PAYLOAD_KEYS else _UNSAFE_PAYLOAD_VALUE
    if isinstance(value, list | tuple):
        if key not in _STRING_LIST_PAYLOAD_KEYS:
            return _UNSAFE_PAYLOAD_VALUE
        sanitized = [_safe_payload_list_item(item) for item in value]
        if any(item is _UNSAFE_PAYLOAD_VALUE for item in sanitized):
            return _UNSAFE_PAYLOAD_VALUE
        return sanitized
    return _UNSAFE_PAYLOAD_VALUE


def _safe_payload_list_item(value: Any) -> str | object:
    if isinstance(value, UUID):
        value = str(value)
    if not isinstance(value, str):
        return _UNSAFE_PAYLOAD_VALUE
    return value if _is_safe_token_string(value) else _UNSAFE_PAYLOAD_VALUE


def _is_safe_string(key: str, value: str) -> bool:
    normalized = value.lower()
    if any(marker in normalized for marker in _UNSAFE_STRING_MARKERS):
        return False
    if key in ("path", "route_path"):
        return _SAFE_PATH_PATTERN.fullmatch(value) is not None
    return _is_safe_token_string(value)


def _is_safe_token_string(value: str) -> bool:
    return _SAFE_TOKEN_PATTERN.fullmatch(value) is not None


def _optional_cost_string(value: Any) -> str | None:
    if value is None:
        return None
    return _cost_string(value)


def _cost_string(value: Any) -> str:
    if value is None:
        decimal_value = _ZERO_COST
    elif isinstance(value, Decimal):
        decimal_value = value
    else:
        decimal_value = Decimal(str(value))
    return format(decimal_value.quantize(_COST_QUANT), "f")


def _rounded_average(value: Any) -> int | None:
    if value is None:
        return None
    return round(float(value))
