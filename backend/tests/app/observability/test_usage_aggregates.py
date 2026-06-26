from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from app.observability import usage_groups, usage_metrics
from app.observability.queries import ObservabilityQueryService
from app.observability.read_models import ObservabilityUsageFilters
from tests.app.observability.usage_factories import usage_event


async def test_usage_summary_group_metrics_match_totals_for_same_bucket(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 2, 10, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=10,
                    cached_input_tokens=1,
                    output_tokens=5,
                    reasoning_tokens=2,
                    total_tokens=18,
                    cost=Decimal("0.01000001"),
                    duration_ms=100,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 2, 11, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=False,
                    input_tokens=20,
                    cached_input_tokens=2,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=22,
                    cost=Decimal("0.02000002"),
                    duration_ms=200,
                ),
            ]
        )
        await session.commit()

        payload = await ObservabilityQueryService(session).usage_summary(
            ObservabilityUsageFilters(),
            group_by=usage_groups.UsageGroupBy.DAY,
        )

    assert len(payload["groups"]) == 1
    assert {
        label: payload["groups"][0][label]
        for label in usage_metrics.USAGE_AGGREGATE_LABELS
    } == {
        label: payload["totals"][label]
        for label in usage_metrics.USAGE_AGGREGATE_LABELS
    }


async def test_usage_summary_group_limit_caps_groups_without_changing_totals(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 2, 10, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="alpha",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=40,
                    cached_input_tokens=0,
                    output_tokens=60,
                    reasoning_tokens=0,
                    total_tokens=100,
                    cost=Decimal("0.10000000"),
                    duration_ms=100,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 2, 11, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="beta",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=20,
                    cached_input_tokens=0,
                    output_tokens=30,
                    reasoning_tokens=0,
                    total_tokens=50,
                    cost=Decimal("0.05000000"),
                    duration_ms=50,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 2, 12, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="gamma",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=4,
                    cached_input_tokens=0,
                    output_tokens=6,
                    reasoning_tokens=0,
                    total_tokens=10,
                    cost=Decimal("0.01000000"),
                    duration_ms=10,
                ),
            ]
        )
        await session.commit()

        payload = await ObservabilityQueryService(session).usage_summary(
            ObservabilityUsageFilters(),
            group_by=usage_groups.UsageGroupBy.PROVIDER,
            group_limit=2,
        )

    assert payload["totals"]["llm_call_count"] == 3
    assert payload["totals"]["total_tokens"] == 160
    assert [row["provider"] for row in payload["groups"]] == ["alpha", "beta"]
    assert [row["total_tokens"] for row in payload["groups"]] == [100, 50]


async def test_usage_summary_query_applies_filters_and_parent_request_id(
    session_factory,
) -> None:
    document_id = uuid4()
    thread_id = uuid4()
    chat_turn_id = uuid4()
    other_document_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                    document_id=document_id,
                    thread_id=thread_id,
                    chat_turn_id=chat_turn_id,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=10,
                    cached_input_tokens=1,
                    output_tokens=5,
                    reasoning_tokens=2,
                    total_tokens=18,
                    cost=Decimal("0.01000001"),
                    duration_ms=100,
                    request_id="req_usage",
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 11, 0, tzinfo=UTC),
                    document_id=document_id,
                    thread_id=thread_id,
                    chat_turn_id=chat_turn_id,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=False,
                    input_tokens=20,
                    cached_input_tokens=2,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=22,
                    cost=Decimal("0.02000002"),
                    duration_ms=200,
                    parent_request_id="req_usage",
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 12, 0, tzinfo=UTC),
                    document_id=document_id,
                    thread_id=thread_id,
                    chat_turn_id=chat_turn_id,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=100,
                    cached_input_tokens=0,
                    output_tokens=100,
                    reasoning_tokens=0,
                    total_tokens=200,
                    cost=Decimal("1.00000000"),
                    duration_ms=1000,
                    request_id="req_other",
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 13, 0, tzinfo=UTC),
                    document_id=other_document_id,
                    thread_id=thread_id,
                    chat_turn_id=chat_turn_id,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=100,
                    cached_input_tokens=0,
                    output_tokens=100,
                    reasoning_tokens=0,
                    total_tokens=200,
                    cost=Decimal("1.00000000"),
                    duration_ms=1000,
                    request_id="req_usage",
                ),
            ]
        )
        await session.commit()

        summary = await ObservabilityQueryService(session).usage_summary(
            ObservabilityUsageFilters(
                request_id="req_usage",
                since=datetime(2026, 6, 1, 0, 0, tzinfo=UTC),
                until=datetime(2026, 6, 2, 0, 0, tzinfo=UTC),
                document_id=document_id,
                thread_id=thread_id,
                chat_turn_id=chat_turn_id,
                provider="openrouter",
                model="glm-4.5",
                operation="statement_extraction",
                pipeline_phase="statement_extraction",
            ),
            group_by=usage_groups.UsageGroupBy.DAY,
        )

    assert summary["totals"]["llm_call_count"] == 2
    assert summary["totals"]["failed_call_count"] == 1
    assert summary["totals"]["total_tokens"] == 40
    assert {row["date"]: row["total_tokens"] for row in summary["groups"]} == {
        "2026-06-01": 40
    }


async def test_usage_summary_query_emits_group_identity_fields_for_each_group(
    session_factory,
) -> None:
    document_id = uuid4()
    thread_id = uuid4()
    chat_turn_id = uuid4()

    async with session_factory() as session:
        session.add(
            usage_event(
                created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                document_id=document_id,
                thread_id=thread_id,
                chat_turn_id=chat_turn_id,
                provider="openrouter",
                model="glm-4.5",
                operation="statement_extraction",
                pipeline_phase="statement_extraction",
                success=True,
                input_tokens=10,
                cached_input_tokens=1,
                output_tokens=5,
                reasoning_tokens=2,
                total_tokens=18,
                cost=Decimal("0.01000001"),
                duration_ms=100,
            )
        )
        await session.commit()

        expected_fields_by_group = {
            usage_groups.UsageGroupBy.DAY: {
                "group_by": "day",
                "key": "2026-06-01",
                "date": "2026-06-01",
            },
            usage_groups.UsageGroupBy.MODEL: {
                "group_by": "model",
                "key": "openrouter:glm-4.5",
                "provider": "openrouter",
                "model": "glm-4.5",
            },
            usage_groups.UsageGroupBy.PROVIDER: {
                "group_by": "provider",
                "key": "openrouter",
                "provider": "openrouter",
            },
            usage_groups.UsageGroupBy.OPERATION: {
                "group_by": "operation",
                "key": "statement_extraction",
                "operation": "statement_extraction",
            },
            usage_groups.UsageGroupBy.PIPELINE_PHASE: {
                "group_by": "pipeline_phase",
                "key": "statement_extraction",
                "pipeline_phase": "statement_extraction",
            },
            usage_groups.UsageGroupBy.DOCUMENT: {
                "group_by": "document",
                "key": document_id,
                "kind": "document",
                "document_id": document_id,
            },
            usage_groups.UsageGroupBy.THREAD: {
                "group_by": "thread",
                "key": thread_id,
                "kind": "thread",
                "thread_id": thread_id,
            },
            usage_groups.UsageGroupBy.CHAT_TURN: {
                "group_by": "chat_turn",
                "key": chat_turn_id,
                "kind": "chat_turn",
                "chat_turn_id": chat_turn_id,
            },
        }

        for group_by, expected_fields in expected_fields_by_group.items():
            summary = await ObservabilityQueryService(session).usage_summary(
                ObservabilityUsageFilters(),
                group_by=group_by,
            )

            assert len(summary["groups"]) == 1
            row = summary["groups"][0]
            assert {
                field_name: row[field_name] for field_name in expected_fields
            } == expected_fields
            assert all(label in row for label in usage_metrics.USAGE_AGGREGATE_LABELS)
            assert row["llm_call_count"] == 1
            assert row["total_tokens"] == 18


async def test_usage_summary_query_model_group_key_disambiguates_provider(
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                    document_id=None,
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="shared",
                    operation="chat",
                    pipeline_phase=None,
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=10,
                    cost=Decimal("0.00000010"),
                    duration_ms=10,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 1, tzinfo=UTC),
                    document_id=None,
                    thread_id=None,
                    chat_turn_id=None,
                    provider="zai",
                    model="shared",
                    operation="chat",
                    pipeline_phase=None,
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=20,
                    cost=Decimal("0.00000020"),
                    duration_ms=20,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 2, tzinfo=UTC),
                    document_id=None,
                    thread_id=None,
                    chat_turn_id=None,
                    provider=None,
                    model=None,
                    operation="chat",
                    pipeline_phase=None,
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=30,
                    cost=Decimal("0.00000030"),
                    duration_ms=30,
                ),
            ]
        )
        await session.commit()

        summary = await ObservabilityQueryService(session).usage_summary(
            ObservabilityUsageFilters(),
            group_by=usage_groups.UsageGroupBy.MODEL,
        )

    rows_by_key = {row["key"]: row for row in summary["groups"]}
    assert set(rows_by_key) == {
        "openrouter:shared",
        "unknown_provider:unknown_model",
        "zai:shared",
    }
    assert rows_by_key["unknown_provider:unknown_model"]["provider"] is None
    assert rows_by_key["unknown_provider:unknown_model"]["model"] is None


@pytest.mark.parametrize(
    ("group_by", "field_name"),
    (
        (usage_groups.UsageGroupBy.DOCUMENT, "document_id"),
        (usage_groups.UsageGroupBy.THREAD, "thread_id"),
        (usage_groups.UsageGroupBy.CHAT_TURN, "chat_turn_id"),
    ),
)
async def test_usage_summary_query_context_groups_exclude_null_identity_values(
    session_factory,
    group_by: usage_groups.UsageGroupBy,
    field_name: str,
) -> None:
    document_id = uuid4()
    thread_id = uuid4()
    chat_turn_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                    document_id=document_id,
                    thread_id=thread_id,
                    chat_turn_id=chat_turn_id,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=10,
                    cost=Decimal("0.00000001"),
                    duration_ms=10,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 11, 0, tzinfo=UTC),
                    document_id=None,
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="pdf_chat",
                    pipeline_phase=None,
                    success=True,
                    input_tokens=100,
                    cached_input_tokens=0,
                    output_tokens=100,
                    reasoning_tokens=0,
                    total_tokens=1000,
                    cost=Decimal("0.00000010"),
                    duration_ms=10,
                ),
            ]
        )
        await session.commit()

        summary = await ObservabilityQueryService(session).usage_summary(
            ObservabilityUsageFilters(),
            group_by=group_by,
        )

    assert len(summary["groups"]) == 1
    assert summary["groups"][0]["group_by"] == group_by.value
    assert summary["groups"][0]["kind"] == group_by.value
    expected_value = {
        "document_id": document_id,
        "thread_id": thread_id,
        "chat_turn_id": chat_turn_id,
    }[field_name]
    assert summary["groups"][0]["key"] == expected_value
    assert summary["groups"][0][field_name] == expected_value
