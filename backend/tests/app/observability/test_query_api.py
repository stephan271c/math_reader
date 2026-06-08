from __future__ import annotations

from datetime import UTC, datetime
from decimal import Decimal
import json
from uuid import UUID, uuid4

from app.observability.models import LlmUsageEvent, ObservabilityEvent


async def test_observability_events_trace_request_id_across_parent_and_child(
    client,
    session_factory,
) -> None:
    document_id = uuid4()
    project_id = uuid4()
    thread_id = uuid4()
    chat_message_id = uuid4()
    chat_turn_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
                    level="info",
                    event_type="http.request",
                    message="HTTP request completed.",
                    request_id="req_trace",
                    status="200",
                    payload_json={
                        "status": "started",
                        "api_key": "secret",
                        "prompt": "raw prompt",
                        "messages": [{"text": "raw prompt in innocuous list"}],
                        "value": "Bearer raw-token",
                        "stage": "completion text leaked via allowed key",
                        "nested": {"safe": 1, "bearer_token": "secret"},
                    },
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 1, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.ocr.started",
                    message="OCR started.",
                    parent_request_id="req_trace",
                    celery_task_id="celery-1",
                    document_id=document_id,
                    project_id=project_id,
                    pipeline_phase="ocr",
                    status="started",
                    duration_ms=10,
                    payload_json={"status": "started"},
                ),
                LlmUsageEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 2, tzinfo=UTC),
                    parent_request_id="req_trace",
                    celery_task_id="celery-2",
                    document_id=document_id,
                    project_id=project_id,
                    thread_id=thread_id,
                    chat_message_id=chat_message_id,
                    chat_turn_id=chat_turn_id,
                    pipeline_phase="statement_extraction",
                    llm_call_id="llm_1",
                    operation="statement_extraction",
                    provider="openrouter",
                    model="glm-4.5",
                    input_tokens=100,
                    cached_input_tokens=10,
                    output_tokens=40,
                    reasoning_tokens=5,
                    total_tokens=145,
                    cost_usd=Decimal("0.00012345"),
                    cost_source="litellm",
                    duration_ms=1200,
                    success=True,
                    raw_usage_json={"total_tokens": 145},
                    raw_response_metadata_json={"completion": "raw"},
                    observability_metadata_json={"prompt": "raw"},
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 3, tzinfo=UTC),
                    level="info",
                    event_type="unrelated",
                    message="Unrelated.",
                    request_id="req_other",
                ),
            ]
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/events",
        params={"request_id": "req_trace"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert [item["kind"] for item in payload["items"]] == [
        "event",
        "event",
        "llm_usage",
    ]
    assert payload["summary"] == {
        "event_count": 2,
        "llm_usage_count": 1,
        "llm_success_count": 1,
        "llm_failure_count": 0,
        "total_tokens": 145,
        "total_cost_usd": "0.00012345",
    }

    request_item = payload["items"][0]
    assert request_item["request_id"] == "req_trace"
    assert request_item["safe_payload"] == {"status": "started"}
    serialized_payload = json.dumps(payload)
    assert "raw prompt" not in serialized_payload
    assert "Bearer raw-token" not in serialized_payload
    assert "completion text leaked" not in serialized_payload

    child_item = payload["items"][1]
    assert child_item["parent_request_id"] == "req_trace"
    assert child_item["document_id"] == str(document_id)
    assert child_item["pipeline_phase"] == "ocr"

    usage_item = payload["items"][2]
    assert usage_item["parent_request_id"] == "req_trace"
    assert usage_item["llm_call_id"] == "llm_1"
    assert usage_item["cost_usd"] == "0.00012345"
    assert "raw_usage_json" not in usage_item
    assert "raw_response_metadata_json" not in usage_item
    assert "observability_metadata_json" not in usage_item


async def test_observability_events_redacts_natural_language_allowlisted_payload_value(
    client,
    session_factory,
) -> None:
    unsafe_status = "Solve x^2 + 2x + 1 = 0 and explain each step."

    async with session_factory() as session:
        session.add(
            ObservabilityEvent(
                id=uuid4(),
                created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
                level="info",
                event_type="document_pipeline.ocr.started",
                message="OCR started.",
                request_id="req_natural_language_payload",
                payload_json={
                    "status": unsafe_status,
                    "stage": "ocr",
                    "duration_ms": 25,
                },
            )
        )
        await session.commit()

    response = await client.get(
        "/api/v1/observability/events",
        params={"request_id": "req_natural_language_payload"},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["items"][0]["safe_payload"] == {
        "stage": "ocr",
        "duration_ms": 25,
    }
    assert unsafe_status not in json.dumps(payload)


async def test_observability_events_filters_kind_and_limit(
    client,
    session_factory,
) -> None:
    document_id = uuid4()
    other_document_id = uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 0, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.ocr.started",
                    message="OCR started.",
                    document_id=document_id,
                    pipeline_phase="ocr",
                    status="started",
                ),
                ObservabilityEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 1, tzinfo=UTC),
                    level="info",
                    event_type="document_pipeline.rag.started",
                    message="RAG started.",
                    document_id=other_document_id,
                    pipeline_phase="rag",
                    status="started",
                ),
                LlmUsageEvent(
                    id=uuid4(),
                    created_at=datetime(2026, 1, 1, 12, 2, tzinfo=UTC),
                    document_id=document_id,
                    pipeline_phase="ocr",
                    llm_call_id="llm_filter",
                    operation="statement_extraction",
                    provider="openrouter",
                    model="glm-4.5",
                    total_tokens=20,
                    cost_usd=Decimal("0.01000000"),
                    cost_source="litellm",
                    success=False,
                ),
            ]
        )
        await session.commit()

    filtered = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
        },
    )
    assert filtered.status_code == 200
    assert [item["kind"] for item in filtered.json()["items"]] == [
        "event",
        "llm_usage",
    ]

    event_only = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "kind": "event",
        },
    )
    assert event_only.status_code == 200
    assert [item["kind"] for item in event_only.json()["items"]] == ["event"]

    llm_only = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "kind": "llm_usage",
        },
    )
    assert llm_only.status_code == 200
    assert [item["kind"] for item in llm_only.json()["items"]] == ["llm_usage"]

    limited = await client.get(
        "/api/v1/observability/events",
        params={
            "document_id": str(document_id),
            "pipeline_phase": "ocr",
            "limit": 1,
        },
    )
    assert limited.status_code == 200
    assert len(limited.json()["items"]) == 1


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
                _usage_event(
                    created_at=datetime(2026, 1, 1, 10, 0, tzinfo=UTC),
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
                _usage_event(
                    created_at=datetime(2026, 1, 1, 11, 0, tzinfo=UTC),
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
                _usage_event(
                    created_at=datetime(2026, 1, 2, 10, 0, tzinfo=UTC),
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
                _usage_event(
                    created_at=datetime(2026, 1, 3, 10, 0, tzinfo=UTC),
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
            "since": "2026-01-01T00:00:00Z",
            "until": "2026-01-03T00:00:00Z",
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
    assert {row["date"]: row["total_tokens"] for row in payload["by_day"]} == {
        "2026-01-01": 165,
        "2026-01-02": 80,
    }
    assert {
        (row["model"], row["provider"]): row["total_cost_usd"]
        for row in payload["by_model"]
    } == {
        ("glm-4.5", "openrouter"): "0.01000003",
        ("glm-4.6", "zai"): "0.02000003",
    }
    assert {row["operation"]: row["llm_call_count"] for row in payload["by_operation"]}[
        "statement_extraction"
    ] == 2
    assert payload["groups"]
    assert {row["group_by"] for row in payload["groups"]} == {"model"}
    assert any(
        row["kind"] == "document"
        and row["document_id"] == str(document_id)
        and row["total_tokens"] == 165
        for row in payload["top_usage_contexts"]
    )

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


async def test_usage_summary_group_by_document_uses_dedicated_grouping(
    client,
    session_factory,
) -> None:
    document_ids = [uuid4() for _ in range(11)]

    async with session_factory() as session:
        session.add_all(
            [
                _usage_event(
                    created_at=datetime(2026, 1, 1, 10, index, tzinfo=UTC),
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
                _usage_event(
                    created_at=datetime(2026, 1, 1, 11, index, tzinfo=UTC),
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
    top_document_ids = {
        row["document_id"]
        for row in payload["top_usage_contexts"]
        if row["kind"] == "document"
    }
    assert top_document_ids != grouped_document_ids


def _usage_event(
    *,
    created_at: datetime,
    document_id: UUID | None,
    thread_id: UUID | None,
    chat_turn_id: UUID | None,
    provider: str,
    model: str,
    operation: str,
    pipeline_phase: str | None,
    success: bool,
    input_tokens: int,
    cached_input_tokens: int,
    output_tokens: int,
    reasoning_tokens: int,
    total_tokens: int,
    cost_usd: Decimal,
    duration_ms: int,
) -> LlmUsageEvent:
    return LlmUsageEvent(
        id=uuid4(),
        created_at=created_at,
        document_id=document_id,
        thread_id=thread_id,
        chat_turn_id=chat_turn_id,
        llm_call_id=f"llm_{uuid4().hex}",
        operation=operation,
        provider=provider,
        model=model,
        pipeline_phase=pipeline_phase,
        input_tokens=input_tokens,
        cached_input_tokens=cached_input_tokens,
        output_tokens=output_tokens,
        reasoning_tokens=reasoning_tokens,
        total_tokens=total_tokens,
        cost_usd=cost_usd,
        cost_source="litellm",
        duration_ms=duration_ms,
        success=success,
    )
