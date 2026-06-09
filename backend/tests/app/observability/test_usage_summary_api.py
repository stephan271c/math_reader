from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from app.observability import usage_groups
from tests.app.observability.usage_factories import usage_event


_GROUP_DIMENSION_FIELDS = {
    usage_groups.UsageGroupBy.DAY: "date",
    usage_groups.UsageGroupBy.MODEL: "model",
    usage_groups.UsageGroupBy.PROVIDER: "provider",
    usage_groups.UsageGroupBy.OPERATION: "operation",
    usage_groups.UsageGroupBy.PIPELINE_PHASE: "pipeline_phase",
    usage_groups.UsageGroupBy.DOCUMENT: "document_id",
    usage_groups.UsageGroupBy.THREAD: "thread_id",
    usage_groups.UsageGroupBy.CHAT_TURN: "chat_turn_id",
}


async def test_usage_summary_aggregates_filters_and_groups(
    client,
    session_factory,
) -> None:
    document_id = uuid4()
    other_document_id = uuid4()
    thread_id = uuid4()
    other_thread_id = uuid4()
    chat_turn_id = uuid4()
    other_chat_turn_id = uuid4()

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
                    input_tokens=100,
                    cached_input_tokens=10,
                    output_tokens=40,
                    reasoning_tokens=5,
                    total_tokens=145,
                    cost_usd=Decimal("0.01000001"),
                    duration_ms=1000,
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
                    cached_input_tokens=0,
                    output_tokens=0,
                    reasoning_tokens=0,
                    total_tokens=20,
                    cost_usd=Decimal("0.00000002"),
                    duration_ms=500,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 2, 10, 0, tzinfo=UTC),
                    document_id=other_document_id,
                    thread_id=other_thread_id,
                    chat_turn_id=other_chat_turn_id,
                    provider="zai",
                    model="glm-4.6",
                    operation="pdf_chat",
                    pipeline_phase=None,
                    success=True,
                    input_tokens=50,
                    cached_input_tokens=5,
                    output_tokens=25,
                    reasoning_tokens=0,
                    total_tokens=80,
                    cost_usd=Decimal("0.02000003"),
                    duration_ms=2000,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 3, 10, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=uuid4(),
                    chat_turn_id=uuid4(),
                    provider="outside",
                    model="outside-model",
                    operation="outside",
                    pipeline_phase="outside",
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=1,
                    output_tokens=1,
                    reasoning_tokens=1,
                    total_tokens=4,
                    cost_usd=Decimal("1.00000000"),
                    duration_ms=1,
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={
            "since": "2026-06-01T00:00:00Z",
            "until": "2026-06-03T00:00:00Z",
            "group_by": "model",
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["totals"] == {
        "llm_call_count": 3,
        "successful_call_count": 2,
        "failed_call_count": 1,
        "input_tokens": 170,
        "cached_input_tokens": 15,
        "output_tokens": 65,
        "reasoning_tokens": 5,
        "total_tokens": 245,
        "total_cost_usd": "0.03000006",
        "average_duration_ms": 1167,
    }
    assert set(payload) == {"range", "totals", "groups"}
    assert {
        (row["key"], row["model"], row["provider"]): row["total_cost_usd"]
        for row in payload["groups"]
    } == {
        ("openrouter:glm-4.5", "glm-4.5", "openrouter"): "0.01000003",
        ("zai:glm-4.6", "glm-4.6", "zai"): "0.02000003",
    }
    assert {row["group_by"] for row in payload["groups"]} == {"model"}

    filtered = await client.get(
        "/api/v1/observability/usage-summary",
        params={
            "document_id": str(document_id),
            "thread_id": str(thread_id),
            "chat_turn_id": str(chat_turn_id),
            "provider": "openrouter",
            "model": "glm-4.5",
            "operation": "statement_extraction",
            "pipeline_phase": "statement_extraction",
        },
    )
    assert filtered.status_code == 200
    assert filtered.json()["totals"]["llm_call_count"] == 2
    assert filtered.json()["totals"]["failed_call_count"] == 1
    assert {row["date"]: row["total_tokens"] for row in filtered.json()["groups"]} == {
        "2026-06-01": 165,
    }


async def test_usage_summary_group_by_document_uses_dedicated_grouping(
    client,
    session_factory,
) -> None:
    document_ids = [uuid4() for _ in range(11)]

    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, index, tzinfo=UTC),
                    document_id=document_id,
                    thread_id=None,
                    chat_turn_id=None,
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
                    cost_usd=Decimal("0.00000001"),
                    duration_ms=10,
                )
                for index, document_id in enumerate(document_ids)
            ]
            + [
                usage_event(
                    created_at=datetime(2026, 6, 1, 11, index, tzinfo=UTC),
                    document_id=None,
                    thread_id=uuid4(),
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
                    cost_usd=Decimal("0.00000010"),
                    duration_ms=10,
                )
                for index in range(10)
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "document"},
    )

    assert response.status_code == 200
    payload = response.json()
    grouped_document_ids = {row["document_id"] for row in payload["groups"]}
    assert grouped_document_ids == {str(document_id) for document_id in document_ids}
    assert all(row["group_by"] == "document" for row in payload["groups"])
    assert all(row["kind"] == "document" for row in payload["groups"])
    assert "top_usage_contexts" not in payload


@pytest.mark.parametrize("group_by", usage_groups.supported_usage_group_values())
async def test_usage_summary_supports_each_grouping(
    client,
    session_factory,
    group_by: str,
) -> None:
    group = usage_groups.UsageGroupBy(group_by)
    dimension_field = _GROUP_DIMENSION_FIELDS[group]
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
                    model="shared-model",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=10,
                    cached_input_tokens=1,
                    output_tokens=4,
                    reasoning_tokens=0,
                    total_tokens=14,
                    cost_usd=Decimal("0.00000014"),
                    duration_ms=100,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 11, 0, tzinfo=UTC),
                    document_id=None,
                    thread_id=None,
                    chat_turn_id=None,
                    provider="zai",
                    model="shared-model",
                    operation="pdf_chat",
                    pipeline_phase=None,
                    success=False,
                    input_tokens=20,
                    cached_input_tokens=2,
                    output_tokens=8,
                    reasoning_tokens=1,
                    total_tokens=29,
                    cost_usd=Decimal("0.00000029"),
                    duration_ms=200,
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": group_by},
    )

    assert response.status_code == 200
    groups = response.json()["groups"]
    assert groups
    assert {row["group_by"] for row in groups} == {group_by}
    assert all(dimension_field in row for row in groups)
    if group in {
        usage_groups.UsageGroupBy.DOCUMENT,
        usage_groups.UsageGroupBy.THREAD,
        usage_groups.UsageGroupBy.CHAT_TURN,
    }:
        assert len(groups) == 1
        assert groups[0][dimension_field] is not None


async def test_usage_summary_defaults_to_day_and_uses_utc_day_buckets(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 2, 3, 30, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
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
                    cost_usd=Decimal("0.00000010"),
                    duration_ms=10,
                ),
                usage_event(
                    created_at=datetime(2026, 6, 2, 4, 30, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=20,
                    cost_usd=Decimal("0.00000020"),
                    duration_ms=20,
                ),
            ]
        )
        await session.commit()

    response = await client.get("/api/v1/observability/usage-summary")

    assert response.status_code == 200
    payload = response.json()
    assert {row["group_by"] for row in payload["groups"]} == {"day"}
    assert {row["date"]: row["total_tokens"] for row in payload["groups"]} == {
        "2026-06-02": 30,
    }


async def test_usage_summary_request_id_matches_parent_and_child(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add_all(
            [
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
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
                    cost_usd=Decimal("0.00000010"),
                    duration_ms=10,
                    request_id="req_usage",
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 1, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=False,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=20,
                    cost_usd=Decimal("0.00000020"),
                    duration_ms=20,
                    parent_request_id="req_usage",
                ),
                usage_event(
                    created_at=datetime(2026, 6, 1, 10, 2, tzinfo=UTC),
                    document_id=uuid4(),
                    thread_id=None,
                    chat_turn_id=None,
                    provider="openrouter",
                    model="glm-4.5",
                    operation="statement_extraction",
                    pipeline_phase="statement_extraction",
                    success=True,
                    input_tokens=1,
                    cached_input_tokens=0,
                    output_tokens=1,
                    reasoning_tokens=0,
                    total_tokens=100,
                    cost_usd=Decimal("0.00000100"),
                    duration_ms=100,
                    request_id="req_other",
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"request_id": "req_usage"},
    )

    assert response.status_code == 200
    assert response.json()["totals"]["llm_call_count"] == 2
    assert response.json()["totals"]["total_tokens"] == 30


async def test_usage_summary_model_group_key_disambiguates_provider(
    client,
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
                    cost_usd=Decimal("0.00000010"),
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
                    cost_usd=Decimal("0.00000020"),
                    duration_ms=20,
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "model"},
    )

    assert response.status_code == 200
    assert {row["key"] for row in response.json()["groups"]} == {
        "openrouter:shared",
        "zai:shared",
    }


async def test_usage_summary_only_computes_selected_group(
    client,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        session.add(
            usage_event(
                created_at=datetime(2026, 6, 1, 10, 0, tzinfo=UTC),
                document_id=None,
                thread_id=None,
                chat_turn_id=None,
                provider="openrouter",
                model="glm-4.5",
                operation="chat",
                pipeline_phase=None,
                success=True,
                input_tokens=1,
                cached_input_tokens=0,
                output_tokens=1,
                reasoning_tokens=0,
                total_tokens=10,
                cost_usd=Decimal("0.00000010"),
                duration_ms=10,
            )
        )
        await session.commit()

    executed_specs: list[str] = []
    original_execute = usage_groups._execute_usage_group_query

    async def spy_execute(session, spec, where, limit):
        executed_specs.append(spec.name)
        return await original_execute(session, spec, where, limit)

    monkeypatch.setattr(usage_groups, "_execute_usage_group_query", spy_execute)

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "provider"},
    )

    assert response.status_code == 200
    assert executed_specs == ["provider"]


async def test_usage_summary_rejects_invalid_group_by(client) -> None:
    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "all_the_things"},
    )

    assert response.status_code == 422
