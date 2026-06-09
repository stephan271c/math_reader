from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

import pytest

from app.observability import usage_metrics
from tests.app.observability.usage_factories import usage_event


async def test_usage_summary_group_metrics_match_totals_for_same_bucket(
    client,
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
                    cost_usd=Decimal("0.01000001"),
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
                    cost_usd=Decimal("0.02000002"),
                    duration_ms=200,
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "day"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload["groups"]) == 1
    assert {
        label: payload["groups"][0][label]
        for label in usage_metrics.USAGE_AGGREGATE_LABELS
    } == {
        label: payload["totals"][label]
        for label in usage_metrics.USAGE_AGGREGATE_LABELS
    }


async def test_usage_summary_totals_and_groups_use_shared_aggregate_definitions(
    client,
    session_factory,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async with session_factory() as session:
        session.add(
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
                cost_usd=Decimal("0.01000001"),
                duration_ms=100,
            )
        )
        await session.commit()

    calls = 0
    original_columns = usage_metrics.usage_aggregate_columns

    def spy_usage_aggregate_columns():
        nonlocal calls
        calls += 1
        return original_columns()

    monkeypatch.setattr(
        usage_metrics,
        "usage_aggregate_columns",
        spy_usage_aggregate_columns,
    )

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "provider"},
    )

    assert response.status_code == 200
    assert calls == 2
