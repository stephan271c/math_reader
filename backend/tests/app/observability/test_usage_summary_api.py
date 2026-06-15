from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
from uuid import uuid4

from tests.app.observability.usage_factories import usage_event


async def test_usage_summary_returns_http_contract(
    client,
    session_factory,
) -> None:
    async with session_factory() as session:
        session.add(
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
                input_tokens=100,
                cached_input_tokens=10,
                output_tokens=40,
                reasoning_tokens=5,
                total_tokens=145,
                cost_usd=Decimal("0.01000001"),
                duration_ms=1000,
            )
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "day"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert set(payload) == {"range", "totals", "groups"}
    assert payload["totals"]["llm_call_count"] == 1
    assert payload["groups"] == [
        {
            "group_by": "day",
            "key": "2026-06-01",
            "date": "2026-06-01",
            "llm_call_count": 1,
            "successful_call_count": 1,
            "failed_call_count": 0,
            "input_tokens": 100,
            "cached_input_tokens": 10,
            "output_tokens": 40,
            "reasoning_tokens": 5,
            "total_tokens": 145,
            "total_cost_usd": "0.01000001",
            "average_duration_ms": 1000,
        }
    ]


async def test_usage_summary_rejects_invalid_group_by(client) -> None:
    response = await client.get(
        "/api/v1/observability/usage-summary",
        params={"group_by": "all_the_things"},
    )

    assert response.status_code == 422
